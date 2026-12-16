"""Nezha adapter for Robot-Nav/Legbot_lab WF-CTS-MOE at 0318aee.

Adapted from tasks/legbot/env_cfg.py, tasks/legbot/env/rewards.py and
tasks/go2/mdp/{rewards,curriculums}.py. See licenses/dependencies/legbot_lab-Apache-2.0.txt.
"""

import math

import torch


def _wheel_alignment(env, deadzone, std):
    """Local +Y axle and base +X, both in world coordinates. Gym uses xyzw."""
    bodies = env.rigid_body_states.view(env.num_envs, env.num_bodies, 13)
    x, y, z, w = bodies[:, env.wheel_body_indices, 3:7].unbind(-1)
    axle = torch.stack((2 * (x*y - w*z), 1 - 2 * (x*x + z*z), 2 * (y*z + w*x)), -1)
    x, y, z, w = env.base_quat.unbind(-1)
    forward = torch.stack((1 - 2 * (y*y + z*z), 2 * (x*y + w*z), 2 * (x*z - w*y)), -1)
    toe = (axle * forward[:, None]).sum(-1)
    camber = axle[..., 2]
    error = (toe.abs() - deadzone).relu().square() + (camber.abs() - deadzone).relu().square()
    return error.mean(1) / std**2


def _local_ground(env, flatness_std):
    # Nezha's yaw-aligned 17 x 11 scan has x varying fastest. The Legbot
    # 0.4 x 0.3 m scanner samples y at +/-0.05, +/-0.15 m, between grid rows.
    center = env.measured_heights.view(-1, 11, 17)[:, 3:8, 6:11]
    valid = (center.abs() < 1.e6).all(-1).all(-1)
    samples = (center[:, 1:] + center[:, :-1]) * 0.5
    mean = samples.mean((1, 2))
    variance = (samples - mean[:, None, None]).square().mean((1, 2))
    offset = env.root_states[:, 2] - mean - env.cfg.rewards.base_height_target
    flat = torch.exp(-variance / flatness_std**2) * env._upright_scale()
    # Missing terrain data disables height and the extra stance preference.
    return torch.where(valid, offset.square(), 0.), torch.where(valid, flat, 0.)


class LegbotRewards:
    """Third terrain task. Keep its signed return separate from G12 clipping."""

    def __init__(self, env):
        self.cfg = env.cfg.rewards.legbot
        self.scales = env.cfg.rewards.legbot_scales
        self.deadzone = math.sin(math.radians(self.cfg["deadzone_degrees"]))
        self.active = torch.zeros_like(env.high_platform_mask)
        self.tracking_sum = torch.zeros_like(env.rew_buf)
        self.rollout_sums = env.rew_buf.new_zeros(8)
        self.bodies = torch.cat((env.platform_thigh_indices, env.platform_calf_indices))
        self.contacts = torch.zeros(self.cfg["contact_history"], env.num_envs, len(self.bodies),
                                    device=env.device, dtype=torch.bool)
        self.cursor = 0
        for name in self.scales:
            env.episode_sums["legbot_" + name] = torch.zeros_like(env.rew_buf)

    @staticmethod
    def task_ids(env):
        # Same assigned-tile labels as the G12 stair and platform curricula.
        # An unannotated plane has no stair course.
        labels = torch.full_like(env.high_platform_mask, 2, dtype=torch.long)
        if env.stair_course is not None:
            labels.masked_fill_(env.stair_course.is_stair, 0)
        return labels.masked_fill_(env.high_platform_mask, 1)

    def record_contacts(self, env):
        # Equivalent to thresholding the maximum force norm over the last
        # three physics samples. Count each of the eight bodies at most once.
        force = env.contact_forces[:, self.bodies].norm(dim=-1)
        self.contacts[self.cursor].copy_(force > self.cfg["contact_threshold"])
        self.cursor = (self.cursor + 1) % len(self.contacts)

    def reset(self, ids):
        self.contacts[:, ids] = False
        self.active[ids] = False
        self.tracking_sum[ids] = 0.

    def weights(self, common_step_counter):
        iteration = common_step_counter // self.cfg["steps_per_iteration"]
        weights = self.scales.copy()
        for name, schedule in self.cfg["schedules"].items():
            fraction = min(1., iteration / schedule["end_it"])
            weights[name] += fraction * (schedule["final_weight"] - weights[name])
        return weights

    def components(self, env):
        cfg = self.cfg
        cmd = env.commands[:, :3]
        quiet_yaw = cmd[:, 2].abs() < cfg["yaw_threshold"]
        standing = quiet_yaw & (cmd[:, :2].norm(dim=1) < cfg["linear_threshold"])
        straight = quiet_yaw & (cmd[:, 1].abs() < cfg["linear_threshold"])
        height_cost, flat = _local_ground(env, cfg["flatness_std"])
        stance = standing * flat
        alignment = _wheel_alignment(env, self.deadzone, cfg["axle_std"])
        context = torch.where(standing, 1., cfg["straight_scale"] * straight.float())

        # Each Nezha leg is [hip, thigh, calf, wheel]. Use measured poses and
        # the URDF limits stored by Gym, independent of the platform's 90% limits.
        leg_pos = env.dof_pos[:, env.LEG_JOINT_IDS]
        lower, upper = env.dof_pos_limits[env.LEG_JOINT_IDS].unbind(1)
        outside = (lower - leg_pos).relu() + (leg_pos - upper).relu()
        deviation = (leg_pos - env.default_dof_pos[:, env.LEG_JOINT_IDS]).abs().view(-1, 4, 3)
        pose_factor = 1. + (cfg["stand_still_scale"] - 1.) * stance
        velocity = env.dof_vel.view(-1, 4, 4)
        leg_cost = (velocity[:, :, :3] / cfg["leg_std"]).square().mean((1, 2))
        wheel_cost = (velocity[:, :, 3] / cfg["wheel_std"]).square().mean(1)
        # The runner may randomize episode_length_buf at startup. Count actions
        # since the physical reset so second differences have two real predecessors.
        history = env.envs_steps_buf >= 3 * env.cfg.control.decimation
        sigma = cfg["tracking_std"]**2
        return {
            "track_lin_vel_xy_exp": torch.exp(-(cmd[:, :2] - env.base_lin_vel[:, :2]).square().sum(1) / sigma),
            "track_ang_vel_z_exp": torch.exp(-(cmd[:, 2] - env.base_ang_vel[:, 2]).square() / sigma),
            "lin_vel_z_l2": env.base_lin_vel[:, 2].square(),
            "ang_vel_xy_l2": env.base_ang_vel[:, :2].square().sum(1),
            "joint_acc_l2": env.dof_acc.square().sum(1),
            "joint_power": (env.torques * env.dof_vel).abs().sum(1),
            "joint_torques_l2": env.torques.square().sum(1),
            "base_height_l2": height_cost,
            "action_rate_l2": (env.actions - env.last_actions).square().sum(1),
            "action_smoothness_l2": env._action_second_difference().square().sum(1) * history,
            "undesired_contacts": self.contacts.any(0).float().sum(1),
            "joint_pos_limits": outside.sum(1),
            "hip_pos_penalty_l1": deviation[:, :, 0].sum(1) * pose_factor,
            "joint_pos_penalty_l1": deviation[:, :, 1:].sum((1, 2)) * pose_factor,
            "wheel_axis_alignment_l2": alignment * context * flat,
            "standing_joint_vel_l2": (leg_cost + wheel_cost) * stance,
        }

    def update(self, env):
        terms = self.components(env)
        # v3 and Legbot use the same exp(-||v_cmd - v||² / 0.25) kernel.
        # Use the v3 coefficient for the speed gate, including stair episodes.
        self.tracking_sum.add_(terms["track_lin_vel_xy_exp"] * env.reward_scales["tracking_lin_vel"])
        total = torch.zeros_like(env.rew_buf)
        for name, weight in self.weights(env.common_step_counter).items():
            value = torch.where(self.active, terms[name] * (weight * env.dt), 0.)
            env.episode_sums["legbot_" + name].add_(value)
            total.add_(value)
        env.rew_buf.copy_(torch.where(self.active, total, env.rew_buf))
        self._record_motion(env, terms["ang_vel_xy_l2"])

    def _record_motion(self, env, wobble):
        # Diagnostic subsets only. Do not change task labels, rewards or sampling.
        x, y, yaw = env.commands[:, :3].unbind(1)
        turn = self.active & (x == 0.) & (y == 0.) & (yaw != 0.)
        lateral = self.active & (y.abs() >= self.cfg["linear_threshold"]) & (y.abs() >= x.abs())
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
        metrics = {"Legbot/turn_fraction": turns / total, "Legbot/lateral_fraction": lateral / total}
        if turns:
            metrics["Legbot/turn_ang_vel_xy_rms"] = math.sqrt(turn_sq / turns)
            metrics["Legbot/turn_yaw_mae"] = yaw_err / turns
            metrics["Legbot/turn_xy_speed"] = drift / turns
        if lateral:
            metrics["Legbot/lateral_ang_vel_xy_rms"] = math.sqrt(lateral_sq / lateral)
            metrics["Legbot/lateral_mae"] = y_err / lateral
        return metrics
