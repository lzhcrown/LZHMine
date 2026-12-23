"""Dog27 Recovery objectives evaluated on Nezha's completed control step.

Reference: uwvwko-zzz/uw_rl_mjlab, dog27/recovery/recovery_env_cfg.py.
The four passive wheel actuators contribute to effort, while pose, soft
limits, target rates and actions use just the twelve controlled leg joints.
"""

import math

import torch


class RecoveryRewardsMixin:
    clip_ordinary_reward_terms = False
    _step_quality = None

    def compute_reward(self):
        # Five terms share the same standing quality. Keep it only for this
        # dispatch so terminal metrics never observe the previous step.
        self._step_quality = self._reward_stand()
        try:
            super().compute_reward()  # The base class has already scaled rates by dt.
        finally:
            self._step_quality = None

    def _reward_upright(self):
        return 0.5 * (1.0 - self.projected_gravity[:, 2])

    def _leg_pose_mse(self):
        legs = self.LEG_JOINT_IDS
        error = self.dof_pos[:, legs] - self.default_dof_pos[:, legs]
        return error.square().mean(dim=1)

    def _reward_stand(self):
        if self._step_quality is not None:
            return self._step_quality
        alignment = (-self.projected_gravity[:, 2] - 0.82).clamp(0.0, 0.18) / 0.18
        support = self.wheel_contact.float().mean(dim=1)
        return alignment * support * torch.exp(-4.0 * self._leg_pose_mse())

    def recovered(self):
        """Dog27's instantaneous criterion, also sampled at the end of each episode."""
        return (
            (self._reward_stand() > 0.50)
            & (self.base_lin_vel.norm(dim=1) < 0.25)
            & (self.base_ang_vel.norm(dim=1) < 0.70)
        )

    def _reward_stable(self):
        return self.recovered().float()

    def _standing_gate(self):
        return ((self._reward_stand() - 0.50) / 0.25).clamp(0.0, 1.0)

    def _reward_standing_spin(self):
        speed_sq = self._reward_body_spin() / 0.50 ** 2
        return self._standing_gate() * (speed_sq / (1.0 + speed_sq))

    def _reward_standing_drift(self):
        # Drift uses the world vertical even while the trunk is tilted.
        velocity = self.root_states[:, 7:10]
        speed_sq = (velocity[:, :2] / 0.20).square().sum(dim=1) + (velocity[:, 2] / 0.14).square()
        return self._standing_gate() * (speed_sq / (1.0 + speed_sq))

    def _reward_standing_target_rate(self):
        rate = self.target_velocity / self.cfg.recovery.target_speed
        return self._standing_gate() * rate.square().mean(dim=1).clamp(0.0, 1.0)

    def _reward_effort(self):
        return self.torques.square().mean(dim=1) / self.cfg.rewards.effort_reference ** 2

    def _reward_action_rate(self):
        # Policy actions precede conversion to angles, settling and slew limiting.
        return (self.actions - self.last_actions).square().sum(dim=1)

    def _reward_joint_limits(self):
        legs = self.LEG_JOINT_IDS
        angles = self.dof_pos[:, legs]
        lo, hi = self.dof_pos_limits[legs].unbind(dim=1)
        return (angles - angles.clamp(lo, hi)).abs().sum(dim=1)

    def _reward_body_spin(self):
        return self.base_ang_vel.square().sum(dim=1)

    def recovery_stable(self):
        """Additional Nezha hold test for evaluation only, independent of the reward."""
        cfg = self.cfg.rewards
        min_height, max_height = cfg.success_height_range
        min_gravity_alignment = math.cos(math.radians(cfg.success_tilt_deg))
        wheel_loads = self.contact_forces[:, self.wheel_body_indices, 2]
        other_forces = self.contact_forces[:, self.recovery_body_indices].norm(dim=-1)
        return (
            (self.base_height >= min_height)
            & (self.base_height <= max_height)
            & (-self.projected_gravity[:, 2] >= min_gravity_alignment)
            & (self._leg_pose_mse() <= cfg.success_leg_rmse ** 2)
            & (self.base_lin_vel.norm(dim=1) <= cfg.success_base_lin_speed)
            & (self.base_ang_vel.norm(dim=1) <= cfg.success_base_ang_speed)
            & (self.dof_vel[:, self.LEG_JOINT_IDS].abs() <= cfg.success_leg_speed).all(dim=1)
            & (self.dof_vel[:, self.wheel_indices].abs() <= cfg.success_wheel_speed).all(dim=1)
            & (wheel_loads > cfg.success_wheel_load_min).all(dim=1)
            & (other_forces <= cfg.success_body_force_max).all(dim=1)
        )
