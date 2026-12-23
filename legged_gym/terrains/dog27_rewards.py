"""Dog27-Rough-Blind ordinary locomotion rewards for Nezha.

Reference: uwvwko-zzz/uw_rl_mjlab at 94636af, velocity/config/dog27/locomotion
and velocity/config/yqz_000/mdp/wheel_rewards.py. See experiments/g12_v11.
"""

import torch

from legged_gym.evaluation.geometry import wheel_geometry_from_cfg
from legged_gym.terrains.ordinary_rewards import OrdinaryTerrainRewards


class Dog27Rewards(OrdinaryTerrainRewards):
    """Apply Dog27's continuous terms and failure cost on all non-platform tiles."""

    def __init__(self, env):
        super().__init__(env, "Dog27", vars(env.cfg.rewards.scales))
        self.commands = env.commands[:, :3].clone()
        self.cfg = cfg = env.cfg.rewards.dog27
        geometry = wheel_geometry_from_cfg(env.cfg)
        names = geometry["wheel_names"]
        if (list(env.cfg.asset.feet_names) != names or
                list(env.cfg.asset.wheel_dof_names) != [name + "_joint" for name in names]):
            raise ValueError("Nezha wheel links and joints must be in FL, FR, RL, RR order")
        self.wheel_y = env.rew_buf.new_tensor([offset[1] for offset in geometry["center_offsets"]])
        self.radii = env.rew_buf.new_tensor(geometry["radii"])
        self.standing_std = env.rew_buf.new_tensor(cfg["pose_standing_std"]).repeat(4)
        self.moving_std = env.rew_buf.new_tensor(cfg["pose_moving_std"]).repeat(4)
        # Recover Dog27's 90% range without changing the platform limits.
        limits = env.dof_pos_limits[env.LEG_JOINT_IDS]
        midpoint = limits.mean(1, keepdim=True)
        ratio = cfg["soft_joint_limit_factor"] / env.cfg.rewards.soft_dof_pos_limit
        self.limits = midpoint + (limits - midpoint) * ratio

    def store_commands(self, env):
        # Keep a private snapshot so v4's sampler, stair curriculum and platform
        # reward still see exactly the commands they used before this adapter.
        self.commands.copy_(env.commands[:, :3])
        self.active.copy_(~env.high_platform_mask)

    def update(self, env):
        # The v4 speed curriculum grades the post-callback command with a +3
        # coefficient. Keep that score independent of the experiment's PPO weight.
        tracking = env._reward_tracking_lin_vel() * env.reward_scales["tracking_lin_vel"]
        self.tracking_sum.add_(tracking * self.active)
        self._accumulate(env, self.components(env, self.commands), self.commands)

    def _uphill_progress(self, env, cmd):
        if env.stair_course is None or not env.cfg.terrain.curriculum:
            return torch.zeros_like(env.rew_buf)
        # Rotate the planar body command to world XY using Gym's xyzw quaternion.
        x, y, z, w = env.root_states[:, 3:7].unbind(1)
        vx, vy = cmd[:, 0], cmd[:, 1]
        world_x = (1. - 2. * (y*y + z*z)) * vx + 2. * (x*y - w*z) * vy
        world_y = 2. * (x*y + w*z) * vx + (1. - 2. * (x*x + z*z)) * vy
        delta = env.root_states[:, :2] - env.env_origins[:, :2]
        outward = world_x * delta[:, 0] + world_y * delta[:, 1]
        moving_out = outward > self.cfg["uphill_min_outward_speed"] * delta.norm(dim=1)
        climbing = (env.stair_course.direction > 0) & moving_out
        return env.root_states[:, 9].clamp(-1., 1.) * climbing

    def _wheel_tracking(self, env, cmd):
        # Nezha's four axles all use +Y. The root is offset from the track
        # midpoint, so each wheel uses its own nominal lateral coordinate.
        target = (cmd[:, 0:1] - cmd[:, 2:3] * self.wheel_y) / self.radii
        error = (env.dof_vel[:, env.wheel_indices] - target).square().mean(1)
        fade = (1. - cmd[:, 1].abs() / self.cfg["lateral_fade_speed"]).clamp(0., 1.)
        return torch.exp(-error / self.cfg["wheel_speed_std"]**2) * fade

    def _leg_motion(self, env, speed, tilt, contact):
        cfg = self.cfg
        span = cfg["tilt_relax_end"] - cfg["tilt_relax_start"]
        tilt_relax = ((tilt - cfg["tilt_relax_start"]) / span).clamp(0., 1.)
        contact_relax = (1. - contact / cfg["contact_target"]).clamp(0., 1.)
        scale = 1. - (1. - cfg["min_penalty_scale"]) * torch.maximum(tilt_relax, contact_relax)
        motion = env.dof_vel[:, env.LEG_JOINT_IDS].square().mean(1)
        return motion * (speed > cfg["leg_motion_threshold"]) * scale

    def components(self, env, cmd=None):
        cfg = self.cfg
        if cmd is None:
            cmd = env.commands[:, :3]
        speed = cmd[:, :2].norm(dim=1) + cmd[:, 2].abs()
        planar_error = (cmd[:, :2] - env.base_lin_vel[:, :2]).square().sum(1)
        angular_error = (cmd[:, 2] - env.base_ang_vel[:, 2]).square()
        angular_error += cfg["yaw_xy_factor"] * env.base_ang_vel[:, :2].square().sum(1)
        tilt_sq = env.projected_gravity[:, :2].square().sum(1)
        position = env.dof_pos[:, env.LEG_JOINT_IDS]
        deviation = position - env.default_dof_pos[:, env.LEG_JOINT_IDS]
        std = torch.where((speed < cfg["standing_threshold"])[:, None], self.standing_std, self.moving_std)
        lower, upper = self.limits.unbind(1)
        outside = (lower - position).relu() + (position - upper).relu()
        # Gym reports net forces per link instead of MJLab's contact-pair flags.
        forces = env.contact_forces[:, env.wheel_body_indices].norm(dim=-1)
        contact = (forces > cfg["contact_force_threshold"]).float().mean(1)
        terms = {
            "track_linear_velocity": torch.exp(-planar_error / cfg["linear_std"]**2),
            "track_angular_velocity": torch.exp(-angular_error / cfg["yaw_variance"]),
            "body_orientation_l2": tilt_sq,
            "pose": torch.exp(-(deviation / std).square().mean(1)),
            # The separate angular penalty uses world axes, tracking uses body axes.
            "body_ang_vel": env.root_states[:, 10:12].square().sum(1),
            "is_terminated": env._reward_termination().float(),
            "joint_acc_l2": env.dof_acc[:, env.LEG_JOINT_IDS].square().sum(1),
            "joint_pos_limits": outside.sum(1),
            "action_rate_l2": (env.actions - env.last_actions).square().sum(1),
            "stand_still": deviation.square().sum(1) * (speed <= cfg["standing_threshold"]),
            "wheel_roll_tracking": self._wheel_tracking(env, cmd),
            "wheel_contact_bonus": contact,
            "leg_motion_penalty": self._leg_motion(env, speed, tilt_sq.sqrt(), contact),
            "commanded_uphill_progress": self._uphill_progress(env, cmd),
        }
        # StairCourse already masks both directions and converts landing gains to rates.
        # The signed Dog27 accumulator multiplies each term by dt exactly once.
        if "supported_stair_progress" in self.scales:
            terms["supported_stair_progress"] = env._reward_supported_stair_progress()
        if "stair_stall" in self.scales:
            terms["stair_stall"] = env._reward_stair_stall()
        if "base_height" in self.scales:
            terms["base_height"] = env._scan_base_height_cost(env.cfg.rewards.base_height_target)
        return terms
