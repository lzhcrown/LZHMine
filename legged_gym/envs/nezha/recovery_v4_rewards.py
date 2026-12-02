"""Thunder recovery Method 1 reward timing and geometry on the Nezha plane."""

import torch


class RecoveryV4RewardsMixin:
    def recovery_v4_step_index(self):
        # Gym increments episode_length_buf before computing rewards; the first
        # completed physics interval is step 0 in the reference reward manager.
        return (self.episode_length_buf - 1).clamp(0, self.max_episode_length - 1)

    def compute_reward(self):
        cfg = self.cfg.rewards
        step = self.recovery_v4_step_index()
        active = step >= self.cfg.recovery.passive_steps
        ed = (step / self.max_episode_length).pow(3)
        iteration = self.common_step_counter / self.cfg.recovery.steps_per_iteration
        cw = cfg.cw_initial * cfg.cw_decay ** iteration
        factors = {
            "recovery_stand_joint_pos": ed,
            "recovery_base_height": ed,
            "recovery_base_orientation": ed,
            "recovery_wheel_velocity": ed,
            "recovery_wheel_leg_coord": 1.0 - ed,
            # Method 1 skips collision cost if the *whole batch* is in free fall.
            "recovery_body_collision": cw * active.any(),
            "recovery_action_rate_legs": cw,
            "recovery_support_state": active,
            "recovery_joint_deviation": active,
            "recovery_success_rate": step >= self.max_episode_length - int(1.0 / self.dt),
        }
        self.rew_buf.zero_()
        for name, reward_fn in zip(self.reward_names, self.reward_functions):
            contribution = reward_fn() * self.reward_scales[name] * factors.get(name, 1.0)
            self.episode_sums[name].add_(contribution)
            self.rew_buf.add_(contribution)

    def _reward_recovery_step_counter(self):
        # The Gym episode clock already advances once per policy decision.
        return torch.zeros_like(self.rew_buf)

    def _reward_recovery_stand_joint_pos(self):
        error = (self.dof_pos - self.default_dof_pos).square().sum(dim=1)
        return torch.exp(-error / self.cfg.rewards.leg_posture_sigma ** 2)

    def _reward_recovery_support_state(self):
        cfg = self.cfg.rewards
        wheel_forces = self.contact_forces[:, self.wheel_body_indices].norm(dim=-1)
        return ((wheel_forces > cfg.support_load_min).all(dim=1)
                & (self.base_height > cfg.support_height_min)).float()

    def _reward_recovery_success_rate(self):
        cfg = self.cfg.rewards
        joint_error = (self.dof_pos - self.default_dof_pos).norm(dim=1)
        ideal = self.projected_gravity.new_tensor([0.0, 0.0, -1.0])
        gravity_error = (self.projected_gravity - ideal).norm(dim=1)
        return ((self.base_height > cfg.source_success_height)
                & (joint_error < cfg.source_success_joint_error)
                & (self.dof_vel.abs().amax(dim=1) < cfg.source_success_joint_speed)
                & (gravity_error < cfg.source_success_gravity_error)).float()

    def reset_idx(self, env_ids):
        # Log the upstream per-frame criterion on a readable 0–1 scale, in
        # addition to its original tiny weighted contribution to the return.
        fraction = None
        if len(env_ids) and "recovery_outcomes" in self.extras:
            name = "recovery_success_rate"
            window = int(1.0 / self.dt)
            fraction = self.episode_sums[name][env_ids].mean() / (self.reward_scales[name] * window)
        super().reset_idx(env_ids)
        if fraction is not None:
            self.extras["episode"]["recovery_source_last_second_fraction"] = fraction
