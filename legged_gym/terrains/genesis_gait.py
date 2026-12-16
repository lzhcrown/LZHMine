"""Contact-anchored diagonal stepping for the Nezha adaptation of Genesis."""

import math

import torch


class GenesisGait:
    """Score measured wheel motion. No phase or random target is added to policy inputs."""

    def __init__(self, env, radii):
        self.cfg = cfg = env.cfg.rewards.genesis_maneuver
        self.radii = radii
        self.dt = env.dt
        self.period = 1. / cfg["gait_freq"]
        self.duration = cfg["swing_time_s"]
        self.raw = cfg["adapter"] == "nezha_raw"
        # Genesis specifies height tolerance in units of the target amplitude.
        self.height_sigma = (cfg["gait_lift_amp"] * cfg["gait_height_sigma"] if self.raw
                             else cfg["gait_height_sigma_m"])
        lo, hi = env.cfg.rewards.maneuver_swing_time_s
        self.min_frames = math.ceil(lo / self.dt - 1e-6)
        self.max_frames = math.floor(hi / self.dt + 1e-6)
        if not (2 * self.dt <= lo <= self.duration <= hi < self.period / 2
                and 0 < cfg["min_lift_m"] < cfg["gait_lift_amp"] < cfg["max_lift_m"]
                and cfg["min_shift_m"] > 0):
            raise ValueError("Invalid Genesis swing duration, wheel clearance or displacement")
        ref = env.rew_buf
        self.offset = ref.new_tensor([0., .5, .5, 0.]) * self.period  # FL, FR, RL, RR
        self.mode = torch.zeros_like(ref)
        self.clock = torch.full_like(ref, -1.)
        self.last_lift = torch.zeros_like(ref)
        self.touchdowns = torch.zeros_like(ref)
        self.frames = ref.new_zeros((env.num_envs, 4), dtype=torch.long)
        self.grounded = torch.zeros_like(self.frames, dtype=torch.bool)
        self.start_y = ref.new_zeros(self.frames.shape)
        self.start_z = torch.zeros_like(self.start_y)
        self.peak = torch.zeros_like(self.start_y)
        self.tracking = torch.zeros_like(self.start_y)
        self.pending = torch.zeros_like(self.start_y)

    def reset(self, ids):
        self.clock[ids] = -1.
        for buf in (self.mode, self.last_lift, self.touchdowns, self.frames, self.grounded,
                    self.start_y, self.start_z, self.peak, self.tracking, self.pending):
            buf[ids] = 0

    def update(self, env, feet, contact, follow):
        cfg = self.cfg
        cmd = env.commands
        # Never carry a swing into another task/direction, a reset or a loss of support.
        valid = (env.maneuver_active & ~env.reset_buf.bool() & (-env.projected_gravity[:, 2] > .85)
                 & (contact.sum(1) >= 2))
        mode = env.maneuver_target.sign() * (1. + env.turning_in_place_command.float()) * valid
        same = valid & (mode == self.mode)
        self.mode.copy_(mode)
        y = feet[:, :, 1]
        z = env.feet_pos[:, :, 2]
        clearance = getattr(env.stair_course, "wheel_clearance", None)
        if clearance is None:
            clearance = env._get_feet_heights() - self.radii
        # A descending terrain edge or a body bounce alone cannot complete a step.
        lift = torch.minimum(clearance, z - self.start_z).clamp_min(0.)
        lateral = cmd[:, 1:2] + cmd[:, 2:3] * feet[:, :, 0]
        shift = (y - self.start_y) * lateral.sign()
        displaced = (shift / cfg["min_shift_m"]).clamp(0., 1.)
        # At touchdown, compare only the completed airborne interval to its target.
        # Confirm support again next frame to avoid paying for contact chatter.
        land = (same[:, None] & contact & (self.frames >= self.min_frames) & (self.frames <= self.max_frames)
                & (self.peak >= cfg["min_lift_m"]) & (self.peak <= cfg["max_lift_m"])
                & (shift >= cfg["min_shift_m"] - 2e-5))
        confirmed = same[:, None] & contact & (self.pending > 0.)
        touchdown = (self.pending * confirmed).sum(1).clamp_max(1.)
        self.touchdowns.add_(confirmed.sum(1))
        timing = torch.exp(-((self.frames * self.dt - self.duration) / cfg["swing_sigma_s"]).square())
        self.pending.copy_(timing * land * self.tracking / self.frames.clamp_min(1))

        airborne = same[:, None] & ~contact & (self.grounded | (self.frames > 0))
        self.frames.add_(1).mul_(airborne)
        self.tracking.add_(follow[:, None]).mul_(airborne)
        self.peak.copy_(torch.maximum(self.peak, lift) * airborne)
        self.grounded.copy_(valid[:, None] & contact)
        self.start_y.copy_(torch.where(contact, y, self.start_y))
        self.start_z.copy_(torch.where(contact, z, self.start_z))

        age = (self.frames - .5) * self.dt
        swing = (airborne & (age < self.duration) & (self.peak <= cfg["max_lift_m"])
                 & (shift >= -2e-5))
        amplitude = (lift / cfg["min_lift_m"]).clamp(0., 1.)
        gain = swing * amplitude * follow[:, None]
        target = cfg["gait_lift_amp"] * torch.sin(math.pi * age / self.duration)
        height = torch.exp(-((lift - target) / self.height_sigma).square())

        # The first real lift sets phase. Re-anchor after a full cycle without a lift.
        real = swing & (lift >= cfg["min_lift_m"])
        started = real.any(1)
        anchor = torch.where(real, self.offset + age, -1.).amax(1)
        ongoing = same & (self.clock >= 0.) & (self.last_lift < self.period)
        self.clock.copy_(torch.where(ongoing, (self.clock + self.dt) % self.period, anchor))
        self.last_lift.copy_(torch.where(started, 0., self.last_lift + self.dt))
        phase = (self.clock[:, None] - self.offset) % self.period
        on_time = (self.clock[:, None] >= 0.) & (phase < self.duration)
        matched = gain * displaced * on_time
        # Both members of a measured diagonal must swing, the other two must support.
        diagonal = torch.maximum(torch.minimum(matched[:, 0], matched[:, 3]),
                                 torch.minimum(matched[:, 1], matched[:, 2]))
        if self.raw:
            # Compare measured liftoff times to the two half-period offsets. Using
            # only two reference sinusoids would grant full points to a stuck leg.
            lag = (phase - age) / self.period
            same_error = (lag[:, 0] - lag[:, 3]).square() + (lag[:, 1] - lag[:, 2]).square()
            anti_error = (lag.square() * on_time).sum(1)
            diagonal *= torch.exp(-.5 * (same_error / cfg["gait_same_sigma"]**2
                                         + anti_error / cfg["gait_anti_sigma"]**2))
            mismatch = (on_time != airborne).float().sum(1)
            timing_score = torch.exp(-mismatch / cfg["gait_contact_sigma"]**2)
            # Match the upstream fallback. A slope's wheel-to-wheel height
            # difference is not an obstacle height in the direction of travel.
            needed = getattr(env, "obstacle_clearance_needed", None)
            gate = 0. if needed is None else torch.sigmoid((needed - cfg["obstacle_thr"]) / cfg["obstacle_kappa"])
            modulation = .5 + .5 * gate
            return {
                "feet_air_time": touchdown,
                "air_time_adjusted": touchdown * (.2 + .8 * gate),
                "sinusoid_foot_height": modulation * (gain * height).sum(1) * .5,
                "sinusoid_contact_timing": modulation * timing_score * matched.sum(1) * .5,
                "anti_phase_diagonal": diagonal,
                "feet_contact": gain.sum(1) * .5,
            }
        return {
            "feet_air_time": touchdown,
            "air_time_adjusted": (gain * displaced).sum(1) * .5,
            "sinusoid_foot_height": (gain * height).sum(1) * .5,
            "sinusoid_contact_timing": matched.sum(1) * .5,
            "anti_phase_diagonal": diagonal,
            "feet_contact": gain.sum(1) * .5,
        }
