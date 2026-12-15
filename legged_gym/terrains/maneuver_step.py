"""Single-wheel swing and touchdown detection for ordinary-terrain maneuvers."""

import math

import torch

from legged_gym.evaluation.geometry import wheel_geometry_from_cfg
from legged_gym.terrains.maneuver_gait import ManeuverGait


class ManeuverSteps:
    """Keep contact history separate from the ordinary two-frame contact penalty."""

    def __init__(self, env):
        cfg = env.cfg.rewards
        t_min, t_max = cfg.maneuver_swing_time_s
        self.min_frames = math.ceil(t_min / env.dt - 1e-6)
        self.max_frames = math.floor(t_max / env.dt + 1e-6)
        self.cooldown_frames = math.ceil(cfg.maneuver_step_cooldown_s / env.dt - 1e-6)
        self.low, self.high = cfg.maneuver_clearance_m
        self.min_shift = cfg.maneuver_min_swing_distance_m
        if not (2 <= self.min_frames <= self.max_frames and self.cooldown_frames >= 0
                and 0 < self.low < self.high and self.min_shift > 0
                and 0 <= cfg.maneuver_contact_loss_scale <= 1):
            raise ValueError("Invalid maneuver swing window, clearance, cooldown, displacement or contact scale")

        geometry = wheel_geometry_from_cfg(env.cfg)
        names = geometry["wheel_names"]
        order = [names.index(name) for name in env.cfg.asset.feet_names]
        # FL/FR move laterally opposite to RL/RR for a pure yaw command.
        self.front_sign = env.rew_buf.new_tensor([geometry["center_offsets"][i][0] for i in order]).sign()
        self.radii = env.rew_buf.new_tensor([geometry["radii"][i] for i in order])
        shape = (env.num_envs, len(order))
        self.frames = torch.zeros(shape, dtype=torch.long, device=env.device)
        self.cooldown = torch.zeros_like(self.frames)
        self.peak = env.rew_buf.new_zeros(shape)
        self.takeoff_y = torch.zeros_like(self.peak)
        self.takeoff_z = torch.zeros_like(self.peak)
        self.progress = torch.zeros_like(self.peak)
        self.pending = torch.zeros_like(self.peak)
        self.mode = torch.zeros_like(env.rew_buf)
        self.ready = torch.zeros_like(self.mode, dtype=torch.bool)
        self.relief = torch.zeros_like(self.ready)
        self.score = torch.zeros_like(self.mode)
        self.counts = env.rew_buf.new_zeros((env.num_envs, 4))
        self.gait = None
        if "maneuver_foot_height" in env.reward_scales or "maneuver_contact_timing" in env.reward_scales:
            self.gait = ManeuverGait(env, self)

    def reset(self, ids, episode):
        if self.gait is not None:
            self.gait.reset(ids)
        frames, turns, lateral, steps = self.counts[ids].sum(0).unbind()
        episode["turn_in_place_fraction"] = turns / frames.clamp_min(1.)
        episode["lateral_fraction"] = lateral / frames.clamp_min(1.)
        episode["maneuver_steps_per_episode"] = steps / len(ids)
        for buf in (self.frames, self.cooldown, self.peak, self.takeoff_y, self.takeoff_z,
                    self.progress, self.pending, self.mode, self.ready, self.relief, self.score, self.counts):
            buf[ids] = 0

    @staticmethod
    def _lateral_positions(env):
        # Project relative wheel positions on the robot's left axis (xyzw quaternion).
        x, y, z, w = env.base_quat.unbind(1)
        left = torch.stack((2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)), dim=1)
        return ((env.feet_pos - env.root_states[:, None, :3]) * left[:, None, :]).sum(-1)

    def update(self, env):
        turn = env.turning_in_place_command
        active = env.maneuver_active
        target = env.maneuver_target
        # Separate signed modes prevent transferring an unfinished swing across a
        # stop, a direction reversal, or a change between turning and strafing.
        mode = target.sign() * (1 + turn.long()) * active
        stable = active & ~env.reset_buf.bool() & (-env.projected_gravity[:, 2] > .85)
        same = (stable & (mode == self.mode))[:, None]
        contact = env.contact_forces[:, env.wheel_body_indices, 2] > 1.
        planted = contact.all(1)
        single = contact.sum(1) == 3
        z = env.feet_pos[:, :, 2]
        y = self._lateral_positions(env)
        # The mixed course already looked up ground under each wheel this step.
        clearance = getattr(env.stair_course, "wheel_clearance", None)
        if clearance is None:
            clearance = env._get_feet_heights() - self.radii

        # Confirm touchdown with a second supported frame. Pay once, then lock
        # this wheel out temporarily. Never reward a reset or a contact flicker.
        confirmed = same & planted[:, None] & (self.pending > 0.)
        self.score.copy_((self.pending * confirmed).sum(1))
        self.cooldown.sub_(1).clamp_min_(0).masked_fill_(confirmed, self.cooldown_frames)

        # Require a real lateral repositioning relative to the trunk, in the
        # commanded direction. Body translation alone cannot earn a step.
        direction = target.sign()[:, None] * torch.where(turn[:, None], self.front_sign, 1.)
        shift = (y - self.takeoff_y) * direction
        # Allow for float32 subtraction at map coordinates far from the origin.
        tol = 2e-5
        reached = (self.peak >= self.low - tol) & (self.peak <= self.high + tol)
        touchdown = (same & planted[:, None] & (self.frames >= self.min_frames)
                     & (self.frames <= self.max_frames) & reached & (shift >= self.min_shift - tol))
        # Average signed velocity tracking over the airborne interval. Saturate
        # at the requested speed so spinning faster never earns a larger bonus.
        mean_tracking = (self.progress / self.frames.clamp_min(1)).clamp(0., 1.)
        self.pending.copy_(mean_tracking * touchdown)

        airborne = (same & single[:, None] & ~contact & (self.cooldown == 0)
                    & (self.ready[:, None] | (self.frames > 0)))
        self.frames.add_(1).mul_(airborne)
        # Reject gaps caused solely by a drop in terrain height.
        lift = torch.minimum(clearance, z - self.takeoff_z)
        self.peak.copy_(torch.maximum(self.peak, lift) * airborne)
        speed = torch.where(turn, env.base_ang_vel[:, 2], env.base_lin_vel[:, 1])
        # Active targets are nonzero. Guard inactive rows without clipping slow strafes.
        tracking = speed * target.sign() / target.abs().clamp_min(1e-6)
        self.progress.add_(tracking[:, None].clamp(-1., 1.)).mul_(airborne)
        qualified = (airborne & (self.frames <= self.max_frames) & (self.peak >= self.low - tol)
                     & (self.peak <= self.high + tol))
        self.relief.copy_(qualified.any(1))
        if self.gait is not None:
            continuing = same[:, 0] & (planted | single)
            self.gait.update(env, self, continuing, lift, shift, tracking)

        self.ready.copy_(stable & planted)
        self.takeoff_y.copy_(torch.where(self.ready[:, None], y, self.takeoff_y))
        self.takeoff_z.copy_(torch.where(self.ready[:, None], z, self.takeoff_z))
        self.mode.copy_(mode)
        self.counts[:, 0].add_(1)
        self.counts[:, 1].add_(active & turn)
        self.counts[:, 2].add_(active & ~turn)
        self.counts[:, 3].add_(self.score > 0.)
