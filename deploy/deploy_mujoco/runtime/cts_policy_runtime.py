"""Student-only Nezha WF-CTS inference, with the training observation schema."""

import json
from typing import Sequence, Tuple

import torch

from rsl_rl.utils.cts_observations import (
    CTSObservationHistory, UNIFIED_PROFILE, build_proprioception, normalize_height_command,
)
from rsl_rl.utils.cts_checkpoint import normalize_policy_config, validate_checkpoint_policy
from rsl_rl.utils.recovery_observations import (
    LEG_INDICES, RECOVERY_PROFILE, WHEEL_INDICES, expand_leg_actions, recovery_proprioceptive_signals, recovery_target,
)

NUM_DOFS = 16


class NezhaCTSPolicyRuntime:
    """Keep history outside TorchScript and reuse Nezha's hybrid torque law.

    Observation preprocessing is read from the exported model. Unified
    policies mask wheel angles and retain measured wheel velocities in
    both control modes. Legacy recovery policies omit wheel angles.
    """

    def __init__(
        self,
        policy_path: str,
        default_dof_pos: Sequence[float],
        p_gains: Sequence[float],
        d_gains: Sequence[float],
        action_scale: float = 0.25,
        wheel_velocity_scale: float = None,
        torque_limits: Sequence[float] = None,
        device: str = "cpu",
        history_steps: int = None,
        control_dt: float = 0.02,
        joint_names: Sequence[str] = None,
        policy=None,
        expected_policy=None,
    ):
        self.device = torch.device(device)
        self.policy = (
            torch.jit.load(policy_path, map_location=self.device)
            if policy is None else policy.to(self.device)
        ).eval()
        if not hasattr(self.policy, "get_architecture") or self.policy.get_architecture() != "nezha_moe_cts":
            raise ValueError("Expected a nezha_moe_cts student export")
        if hasattr(self.policy, "get_recovery_conditioned") and self.policy.get_recovery_conditioned():
            raise ValueError("This runtime does not select recovery_active or switch G13 action decoders. "
                             "Use experiments/g13_v1/play.py for motion or --recovery in Isaac Gym.")
        self.architecture = "nezha_moe_cts"
        self.observation_config = json.loads(self.policy.get_observation_config_json())
        self.control_config = json.loads(self.policy.get_control_config_json())
        self.recovery = self.control_config.get("recovery")
        profile = self.observation_config.get("observation_profile")
        self.unified = profile == UNIFIED_PROFILE
        if not self.unified and (self.recovery is not None) != (profile == RECOVERY_PROFILE):
            raise ValueError("Recovery requires matching observation and control metadata")
        self.num_actions = 12 if self.recovery is not None else NUM_DOFS
        if hasattr(self.policy, "get_num_actions") and self.policy.get_num_actions() != self.num_actions:
            raise ValueError(f"Exported policy must output {self.num_actions} actions for its control profile")
        self.num_experts = int(self.policy.get_num_experts())
        self.student_encoder_type = (
            self.policy.get_student_encoder_type()
            if hasattr(self.policy, "get_student_encoder_type") else "moe"
        )
        self.student_frozen_terrain = (
            self.policy.get_student_frozen_terrain() if hasattr(self.policy, "get_student_frozen_terrain") else False
        )
        self.policy_config = {
            "student_encoder_type": self.student_encoder_type,
            "student_frozen_terrain": self.student_frozen_terrain,
            "expert_num": self.num_experts,
            "actor_type": self.policy.get_actor_type() if hasattr(self.policy, "get_actor_type") else "mlp",
            "actor_expert_num": self.policy.get_num_actor_experts() if hasattr(self.policy, "get_num_actor_experts") else 0,
            "critic_type": self.policy.get_critic_type() if hasattr(self.policy, "get_critic_type") else "mlp",
            "critic_expert_num": self.policy.get_num_critic_experts() if hasattr(self.policy, "get_num_critic_experts") else 0,
            "critic_task_count": self.policy.get_critic_task_count() if hasattr(self.policy, "get_critic_task_count") else 1,
            "critic_label_input": (self.policy.get_critic_label_input()
                                   if hasattr(self.policy, "get_critic_label_input") else False),
            "critic_random_routing": (self.policy.get_critic_random_routing()
                                      if hasattr(self.policy, "get_critic_random_routing") else False),
            "teacher_map_attention": (self.policy.get_teacher_map_attention()
                                      if hasattr(self.policy, "get_teacher_map_attention") else False),
            "teacher_frozen_terrain": (self.policy.get_teacher_frozen_terrain()
                                       if hasattr(self.policy, "get_teacher_frozen_terrain") else False),
            "num_actions": self.num_actions,
        }
        if hasattr(self.policy, "get_residual_config_json"):
            residual_config = json.loads(self.policy.get_residual_config_json())
            for name in ("residual_enabled", "residual_hidden_dims", "residual_action_scales"):
                if name not in residual_config:
                    raise ValueError("Export is missing residual metadata: " + name)
                self.policy_config[name] = residual_config[name]
        # Legacy exports have neither residual parameters nor metadata.
        self.policy_config = normalize_policy_config(self.policy_config)
        exported_residual = (self.policy.get_residual_enabled()
                             if hasattr(self.policy, "get_residual_enabled") else False)
        if exported_residual != self.policy_config["residual_enabled"]:
            raise ValueError("Export residual flag disagrees with metadata")
        if exported_residual:
            if not hasattr(self.policy, "get_residual_action_scales"):
                raise ValueError("Residual export is missing its action scale interface")
            actual_scales = self.policy.get_residual_action_scales().detach().cpu()
            saved_scales = torch.tensor(self.policy_config["residual_action_scales"],
                                        dtype=actual_scales.dtype)
            if actual_scales.shape != saved_scales.shape or not torch.allclose(
                    actual_scales, saved_scales, rtol=1e-6, atol=1e-8):
                raise ValueError("Export residual scales disagree with metadata")
        terms = self.observation_config["proprioceptive_terms"]
        self.policy_config["observation_dims"] = [term["dim"] for term in terms]
        if expected_policy and not hasattr(self.policy, "get_critic_task_count"):
            # Older student exports omit the training-only critic's head count.
            expected_policy = {k: v for k, v in expected_policy.items() if k != "critic_task_count"}
        validate_checkpoint_policy(
            {"policy_config": self.policy_config, "observation_config": self.observation_config},
            expected_policy, inference=True,
        )
        for term in terms:
            if term["name"] in ("skill_id", "terrain_id"):
                raise ValueError("Legacy student export requires an oracle {} input".format(term["name"]))
        if self.student_frozen_terrain:
            from rsl_rl.modules.frozen_terrain_encoder import pretrained_scan_slice
            privileged = self.observation_config["privileged_terms"]
            pretrained_scan_slice(self.observation_config, sum(term["dim"] for term in privileged))
            self.height_term = next(term for term in privileged if term["name"] == "height_scan")
        if wheel_velocity_scale is None:
            wheel_velocity_scale = self.control_config.get("wheel_velocity_scale", 10.0)
        self.clip_actions = float(self.control_config.get("clip_actions", 1.0 if self.recovery is not None else 100.0))
        if self.clip_actions <= 0:
            raise ValueError("clip_actions must be positive")
        if "wheel_indices" in self.control_config:
            if self.control_config["wheel_indices"] != self.observation_config["wheel_indices"]:
                raise ValueError("Control and observation metadata use different wheel indices")
        supplied_control = {
            "default_dof_pos": default_dof_pos,
            "p_gains": p_gains,
            "d_gains": d_gains,
            "control_dt": control_dt,
        }
        if self.recovery is None:
            supplied_control.update(action_scale=action_scale, wheel_velocity_scale=wheel_velocity_scale)
        if torque_limits is not None:
            supplied_control["torque_limits"] = torque_limits
        for name, supplied in supplied_control.items():
            if name in self.control_config:
                saved = torch.as_tensor(self.control_config[name], dtype=torch.float32)
                actual = torch.as_tensor(supplied, dtype=torch.float32)
                if saved.shape != actual.shape or not torch.allclose(saved, actual, atol=1e-6, rtol=1e-5):
                    raise ValueError("Deployment {} differs from training metadata; update the deployment YAML".format(name))
        if joint_names is not None and "joint_names" in self.control_config:
            if list(joint_names) != self.control_config["joint_names"]:
                raise ValueError("Deployment joint order differs from training metadata")
        model_history_steps = int(self.observation_config["history_length"])
        if history_steps is not None and int(history_steps) != model_history_steps:
            raise ValueError("history_steps conflicts with the exported observation schema")
        self.observations = CTSObservationHistory(
            1, config=self.observation_config, device=device
        )
        observation_width = sum(term["dim"] for term in self.observation_config["proprioceptive_terms"])
        if model_history_steps * observation_width != int(self.policy.get_num_actor_obs()):
            raise ValueError("Exported history schema does not match policy input dimensions")
        for name, values in (
            ("default_dof_pos", default_dof_pos),
            ("p_gains", p_gains),
            ("d_gains", d_gains),
        ):
            if len(values) != NUM_DOFS:
                raise ValueError("{} must contain 16 values".format(name))
        if torque_limits is not None and len(torque_limits) != NUM_DOFS:
            raise ValueError("torque_limits must contain 16 values")
        self.default_dof_pos = torch.tensor(default_dof_pos, dtype=torch.float32, device=self.device)
        self.p_gains = torch.tensor(p_gains, dtype=torch.float32, device=self.device)
        self.d_gains = torch.tensor(d_gains, dtype=torch.float32, device=self.device)
        limits = torque_limits if torque_limits is not None else self.control_config.get("torque_limits", [float("inf")] * NUM_DOFS)
        self.torque_limits = torch.tensor(limits, dtype=torch.float32, device=self.device)
        self.action_scale = float(action_scale)
        self.wheel_velocity_scale = float(wheel_velocity_scale)
        self.wheel_ids = torch.tensor(self.observation_config["wheel_indices"], dtype=torch.long, device=self.device)
        if self.recovery is not None:
            self._init_recovery(control_dt)
        self.previous_actions = torch.zeros(self.num_actions, device=self.device)
        self.expert_names = tuple("expert_{}".format(i) for i in range(self.num_experts))
        self.last_expert_probabilities = torch.zeros(self.num_experts, device=self.device)

    def _init_recovery(self, control_dt):
        required = {"leg_limits", "torque_limits", "settle_steps", "target_speed"}
        if not required <= self.recovery.keys() or self.clip_actions != 1.:
            raise ValueError("Recovery requires exported limits, settling time, target speed and unit action clip")
        if self.observation_config["wheel_indices"] != list(WHEEL_INDICES):
            raise ValueError("Recovery requires Nezha hip/thigh/calf/wheel joint order")
        if not 0. < self.recovery["target_speed"] < float("inf") or self.recovery["settle_steps"] < 0:
            raise ValueError("Recovery requires positive target speed and nonnegative settling time")
        self._leg_ids = torch.tensor(LEG_INDICES, device=self.device)
        self._leg_default = self.default_dof_pos[self._leg_ids]
        self._leg_limits = self.default_dof_pos.new_tensor(self.recovery["leg_limits"])
        if (self._leg_limits.shape != (12, 2) or not torch.isfinite(self._leg_limits).all()
                or not (self._leg_limits[:, 0] < self._leg_default).all()
                or not (self._leg_default < self._leg_limits[:, 1]).all()):
            raise ValueError("Recovery leg_limits must bracket the 12 default leg angles")
        # The deployment YAML carries URDF ratings. Recovery uses lower simulated caps.
        caps = self.default_dof_pos.new_tensor(self.recovery["torque_limits"])
        if (caps.shape != (NUM_DOFS,) or not torch.isfinite(caps).all()
                or not ((caps > 0.) & (caps <= self.torque_limits)).all()):
            raise ValueError("Recovery torque_limits must be positive and within the physical limits")
        self.torque_limits = caps
        self._control_dt = float(control_dt)
        self._age = torch.zeros(1, device=self.device, dtype=torch.long)
        self.safe_target = self._leg_default.clone()

    def reset(self):
        self.previous_actions.zero_()
        if self.recovery is not None:
            self.safe_target.copy_(self._leg_default)
            self._age.zero_()
        self.last_expert_probabilities.zero_()
        self.observations.reset()

    def expert_probabilities(self) -> torch.Tensor:
        return self.last_expert_probabilities.clone()

    def compute_torques(self, actions, dof_pos, dof_vel):
        """Recompute leg-position PD and wheel-velocity control each physics step."""
        position = torch.as_tensor(dof_pos, dtype=torch.float32, device=self.device)
        velocity = torch.as_tensor(dof_vel, dtype=torch.float32, device=self.device)
        velocity_target = torch.zeros_like(velocity)
        if self.recovery is not None:
            # step() advances the bounded target once per policy step. Physics
            # substeps reuse it and apply pure velocity damping on all wheels.
            position_target = self.default_dof_pos.clone()
            position_target[self._leg_ids] = self.safe_target
        else:
            position_target = self.default_dof_pos + actions * self.action_scale
            velocity_target[self.wheel_ids] = actions[self.wheel_ids] * self.wheel_velocity_scale
        position_target[self.wheel_ids] = position[self.wheel_ids]
        torques = self.p_gains * (position_target - position) + self.d_gains * (velocity_target - velocity)
        return torch.clamp(torques, -self.torque_limits, self.torque_limits)

    def build_one_step(self, base_ang_vel, projected_gravity, commands, dof_pos, dof_vel, height_command=None):
        values = (base_ang_vel, projected_gravity, commands, dof_pos, dof_vel)
        tensors = [torch.as_tensor(v, dtype=torch.float32, device=self.device) for v in values]
        for tensor, width in zip(tensors, (3, 3, 3, 16, 16)):
            if tensor.shape != (width,):
                raise ValueError("Runtime input has shape {}; expected [{}]".format(tuple(tensor.shape), width))
        angular, gravity, command, position, velocity = tensors
        if self.recovery is not None and not self.unified:
            raw = recovery_proprioceptive_signals(
                angular, gravity, position, velocity, self.default_dof_pos, self.safe_target,
            )
            return build_proprioception(raw, self.observation_config).unsqueeze(0)
        raw = {
            "base_ang_vel": angular.unsqueeze(0),
            "projected_gravity": gravity.unsqueeze(0),
            "velocity_commands": command.unsqueeze(0),
            "joint_pos": (position - self.default_dof_pos).unsqueeze(0),
            "joint_vel": velocity.unsqueeze(0),
            "actions": self.previous_actions.unsqueeze(0),
        }
        if self.unified:
            if self.recovery is not None:
                raw["velocity_commands"] = torch.zeros_like(raw["velocity_commands"])
                height_command = None  # Always use the fixed training clearance during recovery.
                raw["actions"] = expand_leg_actions(raw["actions"])
                target = self.safe_target - self._leg_default
            else:
                target = self.previous_actions[..., LEG_INDICES] * self.action_scale
            raw["applied_target"] = target.unsqueeze(0)
        if "height_command" in self.observation_config:
            spec = self.observation_config["height_command"]
            height = spec["default_m"] if height_command is None else float(height_command)
            if not spec["range_m"][0] <= height <= spec["range_m"][1]:
                raise ValueError("height_command is outside the training range (metres)")
            raw["height_command"] = command.new_tensor([[normalize_height_command(height, self.observation_config)]])
        return build_proprioception(raw, config=self.observation_config, add_noise=False)

    @torch.inference_mode()
    def step(self, base_ang_vel, projected_gravity, commands, dof_pos, dof_vel,
             height_scan=None, height_command=None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Use one current scan (base z minus offset minus surface z, in metres) for a terrain student."""
        if self.student_frozen_terrain:
            if height_scan is None:
                raise ValueError("The geometry-conditioned student requires a current height_scan")
            scan = torch.as_tensor(height_scan, dtype=torch.float32, device=self.device)
            if scan.shape != (self.height_term["dim"],) or not torch.isfinite(scan).all():
                raise ValueError("height_scan must contain 187 finite heights in metres")
            scan = (scan.clamp(*self.height_term["clip"]) * self.height_term["scale"]).unsqueeze(0)
        frame = self.build_one_step(base_ang_vel, projected_gravity, commands, dof_pos, dof_vel, height_command)
        history = self.observations.update(frame)
        if self.student_frozen_terrain:
            actions, probabilities, _, _, _ = self.policy.forward_with_diagnostics(history, scan)
        else:
            actions = self.policy(history)
            probabilities = self.policy.get_expert_probabilities(history)
        actions = actions.squeeze(0)
        if actions.shape != (self.num_actions,) or not torch.isfinite(actions).all():
            raise RuntimeError(f"CTS policy must return {self.num_actions} finite actions")
        actions = actions.clamp(-self.clip_actions, self.clip_actions)
        probabilities = probabilities.squeeze(0)
        if probabilities.shape != (self.num_experts,) or not torch.isfinite(probabilities).all():
            raise RuntimeError("CTS policy returned invalid expert weights")
        self.last_expert_probabilities.copy_(probabilities)
        if self.recovery is not None:
            position = torch.as_tensor(dof_pos, dtype=torch.float32, device=self.device)
            target, _ = recovery_target(
                actions[None], position[self._leg_ids][None], self.safe_target[None],
                self._leg_default[None], self._leg_limits, self._age, self._control_dt,
                settle_steps=self.recovery["settle_steps"], target_speed=self.recovery["target_speed"],
            )
            self.safe_target.copy_(target[0])
            self._age.add_(1)
        torques = self.compute_torques(actions, dof_pos, dof_vel)
        self.previous_actions.copy_(actions)
        return actions, torques
