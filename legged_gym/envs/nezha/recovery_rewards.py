"""Nezha adaptation of the Method 1 shaping objectives in Kitjesen/recovery.

The reference Thunder task is by Qiongpei Technology (upstream revision 5b57477).
Nezha has interleaved leg/wheel DOFs, a different stance and different support loads.
"""
import math

import torch


class RecoveryRewardsMixin:
    def compute_reward(self):
        """Score controllable steps; the base class already scaled each rate by dt."""
        rewards = self.cfg.rewards
        active = self.episode_length_buf > self.cfg.recovery.passive_steps
        progress = (self.episode_length_buf.float() / self.max_episode_length).clamp(0.0, 1.0)
        ed = progress.pow(3)
        iteration = self.common_step_counter / self.cfg.recovery.steps_per_iteration
        cw = rewards.cw_initial * rewards.cw_decay ** iteration
        factors = {
            "recovery_stand_joint_pos": ed,
            "recovery_base_height": ed,
            "recovery_base_orientation": ed,
            "recovery_wheel_velocity": ed,
            "recovery_wheel_leg_coord": 1.0 - ed,
            "recovery_body_collision": cw,
            "recovery_action_rate_legs": cw,
        }
        self.rew_buf.zero_()
        for name, reward_function in zip(self.reward_names, self.reward_functions):
            value = reward_function() * self.reward_scales[name] * factors.get(name, 1.0)
            contribution = torch.where(active, value, 0.0)
            self.episode_sums[name].add_(contribution)
            self.rew_buf.add_(contribution)

    def _reward_recovery_joint_deviation(self):
        legs = self.LEG_JOINT_IDS
        return (self.dof_pos[:, legs] - self.default_dof_pos[:, legs]).square().sum(dim=1)

    def _reward_recovery_stand_joint_pos(self):
        return torch.exp(-self._reward_recovery_joint_deviation() / self.cfg.rewards.leg_posture_sigma ** 2)

    def _reward_recovery_base_height(self):
        rewards = self.cfg.rewards
        shortfall = (rewards.base_height_target - self.base_height).clamp_min(0.0)
        return torch.exp(-(shortfall / rewards.height_sigma).square())

    def _reward_recovery_base_orientation(self):
        gravity = self.projected_gravity
        error = gravity[:, :2].square().sum(dim=1) + (gravity[:, 2] + 1.0).square()
        return torch.exp(-error)

    def _reward_recovery_body_collision(self):
        force = self.contact_forces[:, self.recovery_body_indices].norm(dim=-1)
        return force.clamp_max(self.cfg.rewards.collision_force_clip).square().sum(dim=1)

    def _reward_recovery_action_rate_legs(self):
        legs = self.LEG_JOINT_IDS
        return (self.actions[:, legs] - self.last_actions[:, legs]).square().sum(dim=1)

    def _reward_recovery_support_state(self):
        supported = (self.contact_forces[:, self.wheel_body_indices, 2] > self.cfg.rewards.support_load_min).all(dim=1)
        return (supported & (self.base_height >= self.cfg.rewards.support_height_min)).float()

    def _reward_recovery_wheel_leg_coord(self):
        spin = self.dof_vel[:, self.wheel_indices].abs().sum(dim=1) / self.cfg.rewards.coordination_speed_sum
        tilt = self.projected_gravity[:, :2].norm(dim=1).clamp_max(1.0)
        return spin.clamp_max(1.0) * tilt

    def _reward_recovery_joint_velocity(self):
        return self.dof_vel[:, self.LEG_JOINT_IDS].square().sum(dim=1)

    def _reward_recovery_torques(self):
        return self.torques[:, self.LEG_JOINT_IDS].square().sum(dim=1)

    def _reward_recovery_joint_acceleration(self):
        return self.dof_acc[:, self.LEG_JOINT_IDS].square().sum(dim=1)

    def _reward_recovery_wheel_velocity(self):
        return self.dof_vel[:, self.wheel_indices].square().sum(dim=1)

    def recovery_stable(self):
        """Per-step standing quality, measured from the completed physics step."""
        cfg = self.cfg.rewards
        min_height, max_height = cfg.success_height_range
        min_gravity_alignment = math.cos(math.radians(cfg.success_tilt_deg))
        leg_mse = self._reward_recovery_joint_deviation() / len(self.LEG_JOINT_IDS)
        wheel_loads = self.contact_forces[:, self.wheel_body_indices, 2]
        other_forces = self.contact_forces[:, self.recovery_body_indices].norm(dim=-1)
        return (
            (self.episode_length_buf > self.cfg.recovery.passive_steps)
            & (self.base_height >= min_height)
            & (self.base_height <= max_height)
            & (-self.projected_gravity[:, 2] >= min_gravity_alignment)
            & (leg_mse <= cfg.success_leg_rmse ** 2)
            & (self.base_lin_vel.norm(dim=1) <= cfg.success_base_lin_speed)
            & (self.base_ang_vel.norm(dim=1) <= cfg.success_base_ang_speed)
            & (self.dof_vel[:, self.LEG_JOINT_IDS].abs() <= cfg.success_leg_speed).all(dim=1)
            & (self.dof_vel[:, self.wheel_indices].abs() <= cfg.success_wheel_speed).all(dim=1)
            & (wheel_loads > cfg.success_wheel_load_min).all(dim=1)
            & (other_forces <= cfg.success_body_force_max).all(dim=1)
        )
