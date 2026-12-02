"""Method 1 recovery observations and events on the Nezha Isaac Gym asset."""

import torch
from isaacgym import gymapi, gymtorch

from legged_gym.envs.nezha.nezha_moe_cts_env import NezhaMoECTSEnv
from legged_gym.envs.nezha.recovery_env import NezhaRecoveryEnv
from legged_gym.envs.nezha.recovery_v4_rewards import RecoveryV4RewardsMixin
from rsl_rl.utils.recovery_observations import recovery_proprioceptive_signals


class NezhaRecoveryV4Env(RecoveryV4RewardsMixin, NezhaRecoveryEnv):
    def _init_buffers(self):
        super()._init_buffers()
        # The policy export and the robot controller use the native Nezha order.
        expected = [f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR")
                    for joint in ("hip", "thigh", "calf", "foot")]
        if list(self.dof_names) != expected:
            raise ValueError(f"G7 v4 requires the Nezha joint order {expected}, got {self.dof_names}")
        self.recovery_prev_pos = self.dof_pos.clone()
        self.recovery_prev_vel = self.dof_vel.clone()
        self.recovery_action_multiplier = self.dof_pos.new_ones(self.num_dof)
        self.recovery_action_multiplier[::4] = self.cfg.control.hip_action_scale / self.cfg.control.action_scale
        # JointAction clips the *target* after scaling and adding the default
        # pose. Express those bounds in raw action coordinates once; wheel
        # velocity targets have a zero offset and a different scale.
        target_offset = self.default_dof_pos.clone()
        target_offset[..., self.wheel_indices] = 0.
        target_scale = self.recovery_action_multiplier * self.cfg.control.action_scale
        target_scale[self.wheel_indices] = self.cfg.control.vel_scale
        limit = self.cfg.control.target_clip
        self.recovery_action_lower = (-limit - target_offset) / target_scale
        self.recovery_action_upper = (limit - target_offset) / target_scale
        self.recovery_push_time = self.dof_pos.new_zeros(self.num_envs)

    def _store_actions(self, actions):
        # The action manager exposes raw requests to last_action and action-rate costs.
        self.actions.copy_(actions)

    def step(self, actions):
        # Snapshot once per control decision, before any of the physics substeps.
        # Terminal, teacher and student observations can then be read in any order.
        self.recovery_prev_pos.copy_(self.dof_pos)
        self.recovery_prev_vel.copy_(self.dof_vel)
        # Method 1 observes the action request even during the passive release.
        # NezhaRecoveryEnv._compute_torques masks the resulting effort.
        return NezhaMoECTSEnv.step(self, actions)

    def _compute_torques(self, actions):
        control_action = actions.clamp(min=self.recovery_action_lower, max=self.recovery_action_upper)
        return super()._compute_torques(control_action * self.recovery_action_multiplier)

    def _raw_observations(self):
        raw = recovery_proprioceptive_signals(
            self.actions, self.projected_gravity, self.base_ang_vel, self.dof_pos, self.dof_vel,
            self.recovery_prev_pos, self.recovery_prev_vel, self.LEG_JOINT_IDS, self.wheel_indices,
        )
        wheel_forces = self.contact_forces[:, self.wheel_body_indices].norm(dim=-1)
        raw.update(
            base_lin_vel=self.base_lin_vel,
            priv_base_ang_vel=self.base_ang_vel,
            base_height=self.root_states[:, 2:3],
            wheel_contact=(wheel_forces > self.cfg.recovery.contact_force).to(self.dof_pos.dtype),
            body_contact_force=self.contact_forces[:, self.recovery_body_indices].norm(dim=-1),
            # Isaac Lab 2.3.0 reports the parent position for RayCasterData.pos_w.
            # The +20 m offset on Method 1 starts the vertical rays above the plane.
            height_scan=self.root_states[:, 2:3] - self.measured_heights - self.observation_config["height_offset"],
        )
        return raw

    def _process_rigid_shape_props(self, props, env_id):
        dr = self.cfg.domain_rand
        if not (dr.randomize_friction or dr.randomize_restitution):
            return props
        if env_id == 0:
            # Gym has one friction coefficient per shape; use the dynamic
            # friction range of the upstream 64-material startup randomizer.
            self.recovery_materials = torch.empty(64, 2)
            self.recovery_materials[:, 0].uniform_(*dr.friction_range)
            self.recovery_materials[:, 1].uniform_(*dr.restitution_range)
        materials = self.recovery_materials[torch.randint(64, (len(props),))].tolist()
        for prop, (friction, restitution) in zip(props, materials):
            if dr.randomize_friction:
                prop.friction = friction
            if dr.randomize_restitution:
                prop.restitution = restitution
        return props

    def _process_rigid_body_props(self, props, env_id):
        # In the GPU Gym pipeline mass randomization is a setup-only operation.
        dr = self.cfg.domain_rand
        if dr.randomize_recovery_mass:
            props[0].mass *= torch.empty(()).uniform_(*dr.recovery_mass_scale_range).item()
        return super()._process_rigid_body_props(props, env_id)

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        super().reset_idx(env_ids)
        self.recovery_prev_pos[env_ids] = self.dof_pos[env_ids]
        self.recovery_prev_vel[env_ids] = self.dof_vel[env_ids]
        dr = self.cfg.domain_rand
        if dr.randomize_reset_wrench:
            trunk = self.recovery_body_indices[0]
            shape = (len(env_ids), 3)
            force = self.dof_pos.new_empty(shape).uniform_(*dr.reset_force_range)
            torque = self.dof_pos.new_empty(shape).uniform_(*dr.reset_torque_range)
            self.rigid_body_external_forces[env_ids, trunk] = force
            self.rigid_body_external_torques[env_ids, trunk] = torque
        if dr.push_robots:
            self.recovery_push_time[env_ids] = self.dof_pos.new_empty(len(env_ids)).uniform_(*dr.push_interval_range_s)

    def _before_physics_substep(self):
        # Isaac Lab writes the sampled local wrench before every physics step
        # until the next reset. Gym's force tensor API lasts one substep.
        if self.cfg.domain_rand.randomize_reset_wrench:
            self.gym.apply_rigid_body_force_tensors(
                self.sim, gymtorch.unwrap_tensor(self.rigid_body_external_forces),
                gymtorch.unwrap_tensor(self.rigid_body_external_torques), gymapi.LOCAL_SPACE,
            )

    def _push_robots(self):
        # Method 1's 10–15 s per-episode interval never expires in its 5 s rounds.
        dr = self.cfg.domain_rand
        if self.max_episode_length_s < dr.push_interval_range_s[0]:
            return
        self.recovery_push_time.sub_(self.dt)
        ids = (self.recovery_push_time <= 1e-6).nonzero(as_tuple=False).flatten()
        if ids.numel():
            amount = dr.max_push_vel_xy
            self.root_states[ids, 7:9] += self.dof_pos.new_empty((len(ids), 2)).uniform_(-amount, amount)
            indices = ids.to(torch.int32)
            self.gym.set_actor_root_state_tensor_indexed(
                self.sim, gymtorch.unwrap_tensor(self.root_states), gymtorch.unwrap_tensor(indices), len(indices),
            )
            self.recovery_push_time[ids] = self.dof_pos.new_empty(len(ids)).uniform_(*dr.push_interval_range_s)
