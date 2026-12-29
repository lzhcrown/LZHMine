"""Four-beat adaptation of wheel_quadruped_genesis swing height and contact timing.

The first actual lift anchors the rhythm. The actor needs no external clock.
Source: EmberLuo/wheel_quadruped_genesis. See licenses/dependencies/wheel_quadruped_genesis-MIT.txt.
"""

import math

import torch


class ManeuverGait:
    """Score one swing at a time using the same contacts and clearance as ManeuverSteps."""

    def __init__(self, env, steps):
        cfg = env.cfg.rewards.maneuver_gait
        freq, duration = cfg["frequency_hz"], cfg["swing_time_s"]
        height, self.sigma = cfg["height_m"], cfg["height_sigma_m"]
        self.initial_scale, self.ramp_steps = cfg["initial_scale"], cfg["ramp_steps"]
        if not (freq > 0 and duration > 0 and steps.low <= height <= steps.high and self.sigma > 0
                and 0 <= self.initial_scale <= 1 and self.ramp_steps >= 0):
            raise ValueError("Invalid maneuver gait frequency, height, swing duration or ramp")
        beat = round(1. / (4 * freq * env.dt))
        self.cycle = 4 * beat
        self.swing = round(duration / env.dt)
        # Four contacts must be possible for two consecutive frames between lifts.
        if not (steps.min_frames <= self.swing <= steps.max_frames and self.swing + 2 <= beat
                and self.swing + 1 + steps.cooldown_frames <= self.cycle):
            raise ValueError("Maneuver gait must allow a valid swing, touchdown confirmation and cooldown")

        # Offsets refer to named wheels, independent of how the asset orders its links.
        order = ("FL_foot", "RR_foot", "FR_foot", "RL_foot")
        offsets = [beat * order.index(name) for name in env.cfg.asset.feet_names]
        self.offsets = torch.tensor(offsets, dtype=torch.long, device=env.device)
        self.clock = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        # Midpoint samples of a half sine. Index zero is the planted state.
        self.reference = env.rew_buf.new_tensor(
            [0.] + [height * math.sin(math.pi * (i + .5) / self.swing) for i in range(self.swing)])
        self.height_score = torch.zeros_like(env.rew_buf)
        self.timing_score = torch.zeros_like(env.rew_buf)

    def reset(self, ids):
        self.clock[ids] = -1
        self.height_score[ids] = 0.
        self.timing_score[ids] = 0.

    def update(self, env, steps, continuing, lift, shift, tracking):
        # Ignore contact flicker without lift. Once the wheel has risen by a quarter
        # of the minimum clearance, backdate the reference to its actual takeoff.
        first = (steps.frames > 0) & (steps.frames <= self.swing) & (steps.peak >= .25 * steps.low)
        start = (first * (self.offsets + steps.frames - 1)).sum(1)
        next_tick = torch.where(self.clock >= 0, (self.clock + 1) % self.cycle,
                                torch.where(first.any(1), start, -1))
        self.clock.copy_(torch.where(continuing, next_tick, -1))
        phase = (self.clock[:, None] - self.offsets) % self.cycle
        # Only the scheduled single wheel can earn the contact bonus. All four
        # staying down earns nothing even during the four-wheel support interval.
        on_time = (self.clock[:, None] >= 0) & (phase < self.swing)

        # Shape the height from time since actual takeoff, so an out-of-phase
        # wheel can still learn a smooth swing. Never pay for a drop in ground alone.
        valid = ((steps.frames > 0) & (steps.frames <= self.swing)
                 & (steps.peak <= steps.high + 2e-5) & (shift >= -2e-5))
        target = self.reference[steps.frames.clamp(max=self.swing)]
        height = torch.exp(-((lift - target) / self.sigma).square())
        # Condition both signals on real lift and progress in the commanded direction.
        # Contact timing also requires the wheel to move laterally relative to the trunk.
        progress = min(1., env.common_step_counter / self.ramp_steps) if self.ramp_steps else 1.
        scale = self.initial_scale + (1. - self.initial_scale) * progress
        gain = valid * (lift / steps.low).clamp(0., 1.) * tracking[:, None].clamp(0., 1.) * scale
        self.height_score.copy_((gain * height).sum(1))
        self.timing_score.copy_((gain * on_time * (shift / steps.min_shift).clamp(0., 1.)).sum(1))
