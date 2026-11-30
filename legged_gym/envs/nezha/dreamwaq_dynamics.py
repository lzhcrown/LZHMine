"""Training dynamics of the Dreamwaq highplatform task, using Nezha's actuators."""

import torch
from isaacgym import gymtorch

from legged_gym.envs.base.legged_robot import LeggedRobot


class DreamwaqDynamicsMixin:
    def _init_buffers(self):
        super()._init_buffers()
        self.Kp_factors = torch.ones_like(self.dof_vel)
        self.Kd_factors = torch.ones_like(self.dof_vel)
        self.motor_strength_factors = torch.ones_like(self.dof_vel)

    def _randomize_dof_props(self, env_ids):
        # M20 draws an independent gain and torque multiplier for every actuator
        # at reset, and holds the draw for the entire episode.
        rand = self.cfg.domain_rand
        for factors, enabled, bounds in (
            (self.Kp_factors, rand.randomize_kp, rand.kp_range),
            (self.Kd_factors, rand.randomize_kd, rand.kd_range),
            (self.motor_strength_factors, rand.randomize_motor_strength, rand.motor_strength_range),
        ):
            if enabled:
                factors[env_ids] = factors.new_empty((len(env_ids), self.num_dof)).uniform_(*bounds)

    def _compute_torques(self, actions):
        self.joint_pos_target.copy_(self.default_dof_pos + actions * self.cfg.control.action_scale)
        self.joint_pos_target[:, self.wheel_indices] = self.default_dof_pos[:, self.wheel_indices]
        # The base wheel/leg PD implementation uses per-env Kp/Kd/torque
        # multipliers before clipping to the URDF effort limit.
        return LeggedRobot._compute_torques(self, actions)

    def _process_rigid_body_props(self, props, env_id):
        props = super()._process_rigid_body_props(props, env_id)
        if self.cfg.domain_rand.randomize_link_mass:
            scales = torch.empty(len(props) - 1).uniform_(*self.cfg.domain_rand.link_mass_range)
            for body, scale in zip(props[1:], scales.tolist()):
                body.mass *= scale
        return props

    def _reset_dofs(self, env_ids):
        self.dof_pos[env_ids] = self.default_dof_pos
        if self.cfg.domain_rand.randomize_initial_joint_pos:
            scales = self.dof_pos.new_empty((len(env_ids), self.num_dof))
            self.dof_pos[env_ids] *= scales.uniform_(*self.cfg.domain_rand.initial_joint_pos_range)
        self.dof_vel[env_ids] = 0.0
        ids = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.dof_state), gymtorch.unwrap_tensor(ids), ids.numel())

    def _reset_root_states(self, env_ids):
        self.root_states[env_ids] = self.base_init_state
        self.root_states[env_ids, :3] += self.env_origins[env_ids]
        if self.custom_origins:
            spread = self.cfg.terrain.spawn_xy_range
            self.root_states[env_ids, :2] += self.root_states.new_empty((len(env_ids), 2)).uniform_(-spread, spread)
        self.root_states[env_ids, 7:13] = self.root_states.new_empty((len(env_ids), 6)).uniform_(-0.5, 0.5)
        ids = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.root_states), gymtorch.unwrap_tensor(ids), ids.numel())

    def _push_robots(self):
        mask = self.high_platform_mask
        ids = (~mask).nonzero(as_tuple=False).flatten()
        if not len(ids):
            return
        rand = self.cfg.domain_rand
        self.root_states[ids, 7:9] = self.root_states.new_empty((len(ids), 2)).uniform_(
            -rand.max_push_vel_xy, rand.max_push_vel_xy)
        self.root_states[ids, 10:13] = self.root_states.new_empty((len(ids), 3)).uniform_(
            -rand.max_push_ang_vel, rand.max_push_ang_vel)
        # Commit only the selected actors; a platform actor's simulated state is untouched.
        ids = ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.root_states), gymtorch.unwrap_tensor(ids), ids.numel())
