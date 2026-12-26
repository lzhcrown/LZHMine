"""Dog27-style self-righting with Nezha dynamics and a concurrent teacher and student."""

import math

import torch
from isaacgym import gymtorch

from legged_gym.envs.nezha.nezha_moe_cts_env import NezhaMoECTSEnv
from legged_gym.envs.nezha.recovery_rewards import RecoveryRewardsMixin
from legged_gym.terrains.recovery_terrain import RecoverySpawn
from rsl_rl.utils.cts_observations import UNIFIED_PROFILE, build_privileged_observations, build_proprioception
from rsl_rl.utils.recovery_observations import expand_leg_actions, recovery_proprioceptive_signals, recovery_target


class NezhaRecoveryEnv(RecoveryRewardsMixin, NezhaMoECTSEnv):
    def _parse_cfg(self, cfg):
        super()._parse_cfg(cfg)
        if cfg.terrain.generator_profile != "dog27_recovery" or cfg.terrain.mesh_type != "trimesh":
            raise ValueError("Recovery requires the flat/stairs/slope recovery mesh")
        self.dt = cfg.control.decimation * cfg.sim.dt
        self.max_episode_length = round(self.max_episode_length_s / self.dt)
        if not 0 <= cfg.domain_rand.max_delay_substeps <= cfg.control.decimation:
            raise ValueError("Recovery delay cannot exceed one policy period")

    def _get_env_origins(self):
        super()._get_env_origins()
        kind = self.cfg.recovery.terrain_kind
        if kind != "mixed":
            self.terrain_types.fill_(list(self.terrain.column_types).index(kind))
            self.env_origins.copy_(self.terrain_origins[self.terrain_levels, self.terrain_types])

    def _process_rigid_body_props(self, props, env_id):
        dr = self.cfg.domain_rand
        if dr.randomize_recovery_mass:
            # Gym recomputes inertia from the new link masses at asset creation.
            for prop, scale in zip(props, torch.empty(len(props)).uniform_(*dr.recovery_mass_scale_range).tolist()):
                prop.mass *= scale
        return super()._process_rigid_body_props(props, env_id)

    def _init_buffers(self):
        super()._init_buffers()
        self._unified_observations = self.observation_config.get("observation_profile") == UNIFIED_PROFILE
        expected = [f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR")
                    for joint in ("hip", "thigh", "calf", "foot")]
        if list(self.dof_names) != expected or self.num_actions != 12:
            raise ValueError("Recovery needs 12 leg actions and Nezha's native 16-DOF order")
        self.release = RecoverySpawn(self.cfg, self.device)
        self.leg_limits = self.dof_pos_limits[self.LEG_JOINT_IDS]
        self.leg_reference = self.default_dof_pos[:, self.LEG_JOINT_IDS]
        self.cfg.recovery.leg_limits = self.leg_limits.tolist()
        self.safe_target = self.leg_reference.expand(self.num_envs, -1).clone()
        self.target_velocity = torch.zeros_like(self.actions)
        self.recovery_caps = self.torque_limits.new_tensor(self.cfg.recovery.torque_limits)
        if (self.recovery_caps <= 0).any() or (self.recovery_caps > self.torque_limits).any():
            raise ValueError("Recovery torque caps must be positive and within the loaded URDF limits")
        self.encoder_bias = torch.zeros_like(self.actions)
        if self.cfg.domain_rand.randomize_encoder_bias:
            self.encoder_bias.uniform_(*self.cfg.domain_rand.encoder_bias_range)
        self.wheel_contact = torch.zeros_like(self.last_contacts)
        self.substeps = torch.arange(self.cfg.control.decimation, device=self.device)
        self.recovery_body_indices = self.penalised_contact_indices
        self.recovery_group = torch.full_like(self.episode_length_buf, -1)
        self.recovery_stable_steps = torch.zeros_like(self.episode_length_buf)

    def reset(self):
        # The first observation is the release state, before any dynamics.
        self.extras.pop("recovery_outcomes", None)
        self.time_out_buf.zero_()
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        self.compute_observations()
        return self.obs_buf, self.privileged_obs_buf

    def reset_idx(self, env_ids):
        if not len(env_ids):
            return
        finished = self.extras.get("recovery_outcomes")
        # Small mixed replays have fewer slots than terrain columns. Cycle
        # each slot after an attempt, preserving the finished episode's label.
        if finished is not None and self.num_envs < 3 and self.cfg.recovery.terrain_kind == "mixed":
            self.terrain_types[env_ids] = (self.terrain_types[env_ids] + 1) % 3
            self.env_origins[env_ids] = self.terrain_origins[self.terrain_levels[env_ids], self.terrain_types[env_ids]]
        super().reset_idx(env_ids)
        if self.viewer and (env_ids == 0).any():
            x, y, z = self.env_origins[0].tolist()
            self.set_camera([x + 2., y - 2., z + 1.6], [x, y, z + .35])
        self.safe_target[env_ids] = self.leg_reference
        self.joint_pos_target[env_ids] = self.default_dof_pos
        self.target_velocity[env_ids] = 0.
        self.wheel_contact[env_ids] = False
        self.recovery_group[env_ids] = -1
        self.recovery_stable_steps[env_ids] = 0

    def _resample_commands(self, env_ids):
        self.commands[env_ids] = 0.
        if self._unified_observations:
            self.commands[env_ids, 4] = self.observation_config["height_command"]["default_m"]

    def _reset_root_states(self, env_ids):
        self.root_states[env_ids, :7] = self.release.sample(
            self.env_origins[env_ids], self.terrain_levels[env_ids], self.terrain_types[env_ids],
            pose=self.cfg.recovery.initial_pose)
        self.root_states[env_ids, 7:] = 0.
        indices = env_ids.to(torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.root_states), gymtorch.unwrap_tensor(indices), len(indices))

    def _prepare_substep_actions(self):
        # Delay the issued position, never the raw policy action. At lag 4 all
        # four physics steps use the preceding target, including at handover.
        cfg = self.cfg.recovery
        previous = self.safe_target
        target, rate = recovery_target(
            self.actions, self.dof_pos[:, self.LEG_JOINT_IDS], previous, self.leg_reference,
            self.leg_limits, self.episode_length_buf, self.dt, cfg.settle_steps, cfg.target_speed)
        dr = self.cfg.domain_rand
        if dr.delay:
            lag = torch.randint(dr.max_delay_substeps + 1, (self.num_envs, 1), device=self.device)
            self.delayed_actions = torch.where((self.substeps < lag).unsqueeze(-1),
                                               previous[:, None], target[:, None])
        else:
            self.delayed_actions = target[:, None].expand(-1, self.cfg.control.decimation, -1)
        self.safe_target.copy_(target)
        self.target_velocity.copy_(rate)

    def _compute_torques(self, target):
        self.joint_pos_target[:, self.LEG_JOINT_IDS] = target
        # The wheel position gain is zero, leaving only passive velocity damping.
        pd = self.Kp_factors * self.p_gains * (self.joint_pos_target - self.dof_pos)
        pd -= self.Kd_factors * self.d_gains * self.dof_vel
        return (pd * self.motor_strength_factors).clamp(-self.recovery_caps, self.recovery_caps)

    def _after_physics_substep(self):
        force = self.contact_forces[:, self.wheel_body_indices]
        self.wheel_contact.copy_(force.norm(dim=-1) > 0.)
        self.feet_air_time.add_(self.cfg.sim.dt).masked_fill_(self.wheel_contact, 0.)

    def _applied_leg_target(self):
        # The issued, rate-limited target, before the randomized actuator delay.
        return self.safe_target - self.leg_reference

    def _raw_observations(self):
        if self._unified_observations:
            raw = super()._raw_observations()
            # Passive wheels have no policy command, but their measured speeds remain observable.
            raw["actions"] = expand_leg_actions(self.actions)
            return raw
        raw = recovery_proprioceptive_signals(
            self.base_ang_vel, self.projected_gravity, self.dof_pos, self.dof_vel,
            self.default_dof_pos, self.safe_target)
        force = self.contact_forces[:, self.wheel_body_indices].flatten(1)
        scan = (self.root_states[:, 2:3] - self.measured_heights) / self.cfg.recovery.scan_distance
        raw.update(
            height_scan=scan.nan_to_num(nan=1., posinf=1., neginf=0.).clamp(0., 1.),
            base_lin_vel=self.base_lin_vel.nan_to_num(posinf=0., neginf=0.),
            wheel_air_time=self.feet_air_time,
            wheel_contact=self.wheel_contact.float(),
            wheel_contact_forces=(force.sign() * force.abs().log1p()).nan_to_num(posinf=0., neginf=0.),
        )
        return raw

    def compute_observations(self):
        raw = self._raw_observations()
        self.privileged_obs_buf.copy_(build_privileged_observations(raw, self.observation_config))
        # Training-time leg encoder bias belongs only to the student's position measurements.
        if self._unified_observations:
            raw["joint_pos"][:, self.LEG_JOINT_IDS] += self.encoder_bias
        else:
            raw["leg_pos_rel"] = raw["leg_pos_rel"] + self.encoder_bias
        self.current_obs.copy_(build_proprioception(
            raw, self.observation_config, add_noise=self.add_noise, noise_level=self.cfg.noise.noise_level))
        self.obs_buf.copy_(self.observation_history.update(self.current_obs))

    def _settled_groups(self, env_ids):
        """-1 unqualified, 0 left, 1 right, 2 back, 3 belly/fore-aft collapse."""
        cfg = self.cfg.recovery
        gravity = self.projected_gravity[env_ids]
        gx, gy, gz = gravity.unbind(dim=1)
        vertical_force = self.contact_forces[env_ids, :, 2]
        supported = vertical_force.sum(dim=1) > cfg.contact_force
        body_supported = (vertical_force[:, self.recovery_body_indices] > cfg.contact_force).any(dim=1)
        tilted = -gz <= math.cos(math.radians(cfg.fallen_tilt_deg))
        collapsed = (self.base_height[env_ids] <= cfg.prone_height) & body_supported
        fallen = supported & (tilted | collapsed)
        back = gz >= torch.maximum(gx.abs(), gy.abs())
        side = (gy.abs() >= gx.abs()) & (gy.abs() > gz.abs())
        group = torch.full_like(env_ids, 3)
        group[side] = (gy[side] < 0).long()
        group[back] = 2
        return group.masked_fill_(~fallen, -1)

    def check_termination(self):
        cfg = self.cfg.recovery
        starts = (self.episode_length_buf == cfg.settle_steps).nonzero(as_tuple=False).flatten()
        if starts.numel():
            self.recovery_group[starts] = self._settled_groups(starts)
        eligible = (self.episode_length_buf > cfg.settle_steps) & (self.recovery_group >= 0)
        self.recovery_stable_steps.add_(1).masked_fill_(~(eligible & self.recovery_stable()), 0)

        relative = self.root_states[:, :3] - self.env_origins
        outside = (relative[:, :2].abs().amax(dim=1) > cfg.max_xy) | (relative[:, 2] < cfg.min_z)
        self.time_out_buf.copy_((self.episode_length_buf >= self.max_episode_length) & ~outside)
        self.reset_buf.copy_(self.time_out_buf | outside)
        self.extras.pop("episode", None)
        self.extras.pop("recovery_outcomes", None)
        finished = self.reset_buf.nonzero(as_tuple=False).flatten()
        if finished.numel():
            # Dog27 evaluates recovered on the last step. Keep the stricter
            # sustained Nezha metric separate and count early exits as failures.
            stable_steps = self.recovery_stable_steps[finished]
            success = (stable_steps >= cfg.hold_steps) & self.time_out_buf[finished]
            times = (self.episode_length_buf[finished] - cfg.settle_steps - stable_steps + cfg.hold_steps) * self.dt
            self.extras["recovery_outcomes"] = {
                "env_ids": finished, "group": self.recovery_group[finished],
                "recovered": self.recovered()[finished], "terrain": self.terrain_types[finished],
                "success": success, "time_s": times.masked_fill(~success, math.nan),
            }
