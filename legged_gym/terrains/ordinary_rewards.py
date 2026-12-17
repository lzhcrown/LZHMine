"""Signed returns and ordinary-terrain diagnostics shared by G12 v9 and v11."""

import math

import torch


class OrdinaryTerrainRewards:
    """Accumulate only the active tiles. The experiment owns the task assignment."""

    def __init__(self, env, label, scales, lateral_threshold=0.10):
        self.label = label
        self.prefix = label.lower() + "_"
        self.scales = scales
        self.lateral_threshold = lateral_threshold
        self.active = torch.zeros_like(env.high_platform_mask)
        self.tracking_sum = torch.zeros_like(env.rew_buf)
        self.rollout_sums = env.rew_buf.new_zeros(8)
        for name in scales:
            env.episode_sums[self.prefix + name] = torch.zeros_like(env.rew_buf)

    def reset(self, ids):
        self.active[ids] = False
        self.tracking_sum[ids] = 0.

    def weights(self, common_step_counter):
        return self.scales

    def _accumulate(self, env, terms, cmd):
        total = torch.zeros_like(env.rew_buf)
        for name, weight in self.weights(env.common_step_counter).items():
            value = torch.where(self.active, terms[name] * (weight * env.dt), 0.)
            env.episode_sums[self.prefix + name].add_(value)
            total.add_(value)
        env.rew_buf.copy_(torch.where(self.active, total, env.rew_buf))
        self._record_motion(env, cmd)

    def _record_motion(self, env, cmd):
        # Diagnostic subsets only. Do not change task labels, rewards or sampling.
        x, y, yaw = cmd.unbind(1)
        wobble = env.base_ang_vel[:, :2].square().sum(1)
        turn = self.active & (x == 0.) & (y == 0.) & (yaw != 0.)
        lateral = self.active & (y.abs() >= self.lateral_threshold) & (y.abs() >= x.abs())
        yaw_error = (yaw - env.base_ang_vel[:, 2]).abs()
        lateral_error = (y - env.base_lin_vel[:, 1]).abs()
        self.rollout_sums.add_(torch.stack((
            self.active, turn, lateral, wobble * turn, wobble * lateral,
            yaw_error * turn, lateral_error * lateral, env.base_lin_vel[:, :2].norm(dim=1) * turn,
        )).sum(1))

    def pop_rollout_metrics(self):
        total, turns, lateral, turn_sq, lateral_sq, yaw_err, y_err, drift = self.rollout_sums.tolist()
        self.rollout_sums.zero_()
        if not total:
            return {}
        metrics = {f"{self.label}/turn_fraction": turns / total, f"{self.label}/lateral_fraction": lateral / total}
        if turns:
            metrics[f"{self.label}/turn_ang_vel_xy_rms"] = math.sqrt(turn_sq / turns)
            metrics[f"{self.label}/turn_yaw_mae"] = yaw_err / turns
            metrics[f"{self.label}/turn_xy_speed"] = drift / turns
        if lateral:
            metrics[f"{self.label}/lateral_ang_vel_xy_rms"] = math.sqrt(lateral_sq / lateral)
            metrics[f"{self.label}/lateral_mae"] = y_err / lateral
        return metrics
