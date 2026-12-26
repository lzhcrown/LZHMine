"""Isaac Gym Nezha task using the WF concurrent teacher-student interface."""

from copy import deepcopy

import torch
from isaacgym import gymtorch
from isaacgym.torch_utils import quat_rotate_inverse

from legged_gym.envs.nezha.nezha_robot import NezhaRobot
from rsl_rl.modules.teacher_map_attention import height_grid_xy, validate_height_grid
from rsl_rl.utils.cts_observations import (
    CTSObservationHistory,
    UNIFIED_PROFILE,
    build_privileged_observations,
    build_proprioception,
    contact_history_features,
    default_observation_config,
    normalize_height_command,
    observation_dimensions,
    observation_term_slice,
    validate_observation_config,
)


class NezhaMoECTSEnv(NezhaRobot):
    refresh_kinematics_after_callback = True
    _privileged_wheel_air_time = None

    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        provided = getattr(cfg.env, "observation_config", None)
        self.observation_config = deepcopy(
            default_observation_config(history_length=cfg.env.frame_stack)
            if provided is None else provided
        )
        validate_observation_config(self.observation_config)
        student_has_skill_id = any(
            term["name"] == "skill_id" for term in self.observation_config["proprioceptive_terms"]
        )
        self.uses_skill_id = student_has_skill_id or any(
            term["name"] == "skill_id" for term in self.observation_config["privileged_terms"]
        )
        current, history, privileged = observation_dimensions(self.observation_config)
        cfg.env.num_one_step_observations = current
        cfg.env.num_observations = history
        cfg.env.num_one_step_privileged_obs = privileged
        cfg.env.num_privileged_obs = privileged
        cfg.env.frame_stack = self.observation_config["history_length"]
        cfg.env.critic_frame_stack = 1
        cfg.env.history_order = self.observation_config["history_order"]
        cfg.env.history_layout = self.observation_config["history_layout"]
        cfg.env.observation_config = deepcopy(self.observation_config)
        if not cfg.terrain.measure_heights:
            raise ValueError("The WF teacher observation requires terrain height measurements")
        if self.observation_config.get("contact_history_length") != 3:
            raise ValueError("The WF contact observation requires three physics-step samples")
        if self.observation_config.get("height_grid_order") != "xy":
            raise ValueError("The WF height scan requires xy grid ordering")
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)

    def _init_buffers(self):
        super()._init_buffers()
        if sorted(self.wheel_indices.tolist()) != sorted(self.observation_config["wheel_indices"]):
            raise ValueError("Observation wheel indices do not match Nezha's DOF mapping")
        self.observation_history = CTSObservationHistory(
            self.num_envs, self.observation_config, device=self.device
        )
        self.physics_dof_vel = self.dof_vel.clone()
        self.wheel_contact_history = torch.zeros(
            self.num_envs, 3, self.num_wheels, 3, device=self.device
        )
        privileged_names = {term["name"] for term in self.observation_config["privileged_terms"]}
        # WF with extra wheel features. Recovery maintains its own contact state.
        if {"contact_force", "wheel_air_time"} <= privileged_names:
            self._privileged_wheel_air_time = self.wheel_contact_history.new_zeros(self.num_envs, self.num_wheels)
        self.current_obs = torch.zeros(self.num_envs, self.num_one_step_obs, device=self.device)
        self._student_scan_columns = None

    def reset(self):
        if self.wf_curriculum is None:
            return super().reset()
        # Isaac Lab reset computes the first observation without a physics
        # step. Preserve the restored curriculum clock and full command timer.
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        self.compute_observations()
        return self.obs_buf, self.privileged_obs_buf

    def _get_noise_scale_vec(self, cfg):
        # The base allocator calls this; actual noise is applied per raw term
        # by the shared observation builder, before clipping and scaling.
        self.add_noise = cfg.noise.add_noise
        return torch.zeros(cfg.env.num_one_step_observations, device=self.device)

    def _init_height_points(self):
        # Isaac Lab GridPatternCfg's xy order varies x fastest. Gym's default
        # meshgrid(x,y) varies y fastest, so transpose its conceptual layout.
        x = torch.tensor(self.cfg.terrain.measured_points_x, device=self.device)
        y = torch.tensor(self.cfg.terrain.measured_points_y, device=self.device)
        self.num_height_points = x.numel() * y.numel()
        if self.num_height_points != self.cfg.env.num_height_observations:
            raise ValueError("Terrain grid size differs from num_height_observations")
        points = torch.zeros(self.num_envs, self.num_height_points, 3, device=self.device)
        points[:, :, 0] = x.repeat(y.numel())
        points[:, :, 1] = y.repeat_interleave(x.numel())
        return points

    def _store_actions(self, actions):
        clip = self.cfg.normalization.clip_actions
        # Keep persistent buffers allocated outside inference_mode. Replacing
        # them during rollout would make a later external reset/load fail.
        self.actions.copy_(actions.to(self.device).clamp(-clip, clip))

    def _prepare_substep_actions(self):
        self.delayed_actions = self.actions.unsqueeze(1).repeat(1, self.cfg.control.decimation, 1)
        if self.cfg.domain_rand.delay:
            delays = torch.randint(0, self.cfg.control.decimation, (self.num_envs, 1), device=self.device)
            for substep in range(self.cfg.control.decimation):
                self.delayed_actions[:, substep] = self.last_actions + (
                    self.actions - self.last_actions
                ) * (substep >= delays)

    def step(self, actions):
        self.envs_steps_buf += self.cfg.control.decimation
        self._store_actions(actions)
        self._prepare_substep_actions()
        self.render()
        for substep in range(self.cfg.control.decimation):
            self.torques.copy_(self._compute_torques(self.delayed_actions[:, substep]).view(self.torques.shape))
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            self._before_physics_substep()
            self.gym.simulate(self.sim)
            if self.device == "cpu":
                self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)
            self.gym.refresh_net_contact_force_tensor(self.sim)
            self._after_physics_substep()
            self.dof_acc[:] = (self.dof_vel - self.physics_dof_vel) / self.sim_params.dt
            self.physics_dof_vel.copy_(self.dof_vel)
            self._record_wheel_contacts()
        termination_ids, termination_privileged = self.post_physics_step()
        return (self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf,
                self.extras, termination_ids, termination_privileged)

    def _record_wheel_contacts(self):
        """Sample every physics step, including contacts between two policy updates."""
        self.wheel_contact_history[:, 1:] = self.wheel_contact_history[:, :-1].clone()
        force = self.contact_forces[:, self.wheel_body_indices]
        self.wheel_contact_history[:, 0] = force
        if self._privileged_wheel_air_time is not None:
            # Keep the observation clock independent of air-time reward resets.
            self._privileged_wheel_air_time.add_(self.sim_params.dt).masked_fill_(force.norm(dim=-1) > 0., 0.)

    def _before_physics_substep(self):
        """Evaluation hook after torque application, before integration."""

    def _after_physics_substep(self):
        """Evaluation hook after simulator DOF state refresh, before reset."""

    def _refresh_base_kinematics(self, ids=slice(None)):
        quat = self.root_states[ids, 3:7]
        self.base_quat[ids] = quat
        self.base_lin_vel[ids] = quat_rotate_inverse(quat, self.root_states[ids, 7:10])
        self.base_ang_vel[ids] = quat_rotate_inverse(quat, self.root_states[ids, 10:13])
        self.projected_gravity[ids] = quat_rotate_inverse(quat, self.gravity_vec[ids])

    def post_physics_step(self):
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.episode_length_buf += 1
        self.common_step_counter += 1
        self._refresh_base_kinematics()
        bodies = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)
        self.feet_pos = bodies[:, self.feet_indices, 0:3]
        self.feet_vel = bodies[:, self.feet_indices, 7:10]
        self._post_physics_step_callback()
        if self.refresh_kinematics_after_callback:
            self._refresh_base_kinematics()
        self.check_termination()
        self.compute_reward()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        termination_privileged = self.compute_termination_observations(env_ids)
        self.reset_idx(env_ids)
        self._update_wf_commands_after_reset()
        self.compute_observations()
        self.disturbance.zero_()
        self.last_last_actions.copy_(self.last_actions)
        self.last_actions.copy_(self.actions)
        self.last_last_joint_pos_target.copy_(self.last_joint_pos_target)
        self.last_joint_pos_target.copy_(self.joint_pos_target)
        self.last_dof_vel.copy_(self.dof_vel)
        self.last_root_vel.copy_(self.root_states[:, 7:13])
        if self.viewer and self.enable_viewer_sync and self.debug_viz:
            self._draw_debug_vis()
        return env_ids, termination_privileged

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        super().reset_idx(env_ids)
        self.observation_history.reset(env_ids)
        self.physics_dof_vel[env_ids] = self.dof_vel[env_ids]
        self.dof_acc[env_ids] = 0.0
        self.torques[env_ids] = 0.0
        self.wheel_contact_history[env_ids] = 0.0
        if self._privileged_wheel_air_time is not None:
            self._privileged_wheel_air_time[env_ids] = 0.0
        self.contact_forces[env_ids] = 0.0
        self.last_contacts[env_ids] = False
        self.joint_pos_target[env_ids] = 0.0
        # Indexed setters already update root/dof tensors. Recompute derived
        # state from those reset values, without re-reading stale Gym tensors.
        self._refresh_base_kinematics(env_ids)
        self.measured_heights = self._get_heights()
        self.base_height = (self.root_states[:, 2:3] - self.measured_heights).mean(dim=-1)

    def _applied_leg_target(self):
        """Issued leg target relative to the default pose, before transport delay."""
        # _store_actions already clips requests and reset_idx clears them.
        return self.actions[:, self.LEG_JOINT_IDS] * self.cfg.control.action_scale

    def _raw_observations(self):
        raw = {
            "base_lin_vel": self.base_lin_vel,
            "base_ang_vel": self.base_ang_vel,
            "projected_gravity": self.projected_gravity,
            "velocity_commands": self.commands[:, :3],
            "joint_pos": self.dof_pos - self.default_dof_pos,
            "joint_vel": self.dof_vel,
            "actions": self.actions,
            "joint_acc": self.dof_acc,
            "joint_torque": self.torques,
            "contact_force": contact_history_features(self.wheel_contact_history),
            "height_scan": self.root_states[:, 2:3] - self.observation_config["height_offset"] - self.measured_heights,
        }
        if self._privileged_wheel_air_time is not None:
            force = self.wheel_contact_history[:, 0]
            raw.update(
                wheel_air_time=self._privileged_wheel_air_time,
                wheel_contact=(force.norm(dim=-1) > 0.).float(),
                wheel_contact_forces=(force.sign() * force.abs().log1p()).flatten(1).nan_to_num(posinf=0., neginf=0.),
            )
        if "height_command" in self.observation_config:
            raw["height_command"] = normalize_height_command(self.commands[:, 4:5], self.observation_config)
        if self.observation_config.get("observation_profile") == UNIFIED_PROFILE:
            raw["applied_target"] = self._applied_leg_target()
        if self.uses_skill_id:
            raw["skill_id"] = self.high_platform_mask[:, None].to(dtype=self.dof_pos.dtype)
        return raw

    def compute_observations(self):
        # WF may reset the pose or resample commands after the reward was scored.
        self._update_platform_heading_command()
        raw = self._raw_observations()
        self.current_obs.copy_(build_proprioception(
            raw, self.observation_config, add_noise=self.add_noise,
            noise_level=self.cfg.noise.noise_level,
        ))
        self.obs_buf.copy_(self.observation_history.update(self.current_obs))
        self.privileged_obs_buf.copy_(build_privileged_observations(raw, self.observation_config))

    def get_current_obs(self):
        return self.current_obs

    def get_student_height_scan(self):
        """Current clipped and scaled sensor scan, aligned with the last returned history."""
        if self._student_scan_columns is None:
            validate_height_grid(self.height_points, height_grid_xy())
            self._student_scan_columns = observation_term_slice(
                self.observation_config["privileged_terms"], "height_scan")
        return self.privileged_obs_buf[:, self._student_scan_columns]

    def compute_termination_observations(self, env_ids):
        if env_ids.numel() == 0:
            return self.privileged_obs_buf.new_zeros((0, self.num_privileged_obs))
        return build_privileged_observations(self._raw_observations(), self.observation_config)[env_ids]
