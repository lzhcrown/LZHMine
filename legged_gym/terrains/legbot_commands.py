"""Legbot WF sampling on G12's ordinary terrain, independent of climbing commands."""

import torch

from rsl_rl.utils.wf_curriculum import COMMAND_AXES, WFCurriculum


class LegbotCommands(WFCurriculum):
    """Use the existing WF sampler without changing the mixed terrain curriculum."""

    def __init__(self, env):
        self.v3_speed = env.cfg.commands.curriculum_profile == "w1w2_stair_course"
        super().__init__(env)
        # MixedCourse samples platforms separately and only draws stairs at reset.
        self.time_left.fill_(float("inf"))
        self.smooth = None
        if not self.v3_speed and env.cfg.terrain.mesh_type in ("trimesh", "heightfield"):
            columns = torch.tensor([name == "smooth_slope" for name in env.terrain.column_types],
                                   device=env.device)
            self.smooth = columns[env.terrain_types]

    def update_command_ranges(self):
        if not self.v3_speed:
            return super().update_command_ranges()
        # W1W2NezhaEnv assigns the first 20% of *global* environment IDs to
        # the expanding range. Assigning 20% of each draw would change the mix.
        env = self.env
        signature = tuple(tuple(env.command_ranges[key]) for key in COMMAND_AXES)
        if signature == self._ranges_signature:
            return
        for key in COMMAND_AXES:
            limits = self.env_command_ranges[key]
            limits[:] = limits.new_tensor(env.command_ranges[key])
        x = self.env_command_ranges["lin_vel_x"]
        slow = torch.arange(env.num_envs, device=env.device) >= env.num_envs * .2
        x[slow] = x.new_tensor([-1., 1.])
        self.max_lin_vel = max(abs(v) for axis in signature[:2] for v in axis)
        self._ranges_signature = signature

    def _finalize_commands(self, ids):
        if self.v3_speed:
            # Enforce v3's high-speed coupling for continuous, limit and
            # reversed commands before WF accumulates the requested distance.
            cmd = self.env.commands
            for axis, key in enumerate(COMMAND_AXES[:2]):
                lo, hi = self.env_command_ranges[key][ids].unbind(1)
                cmd[ids, axis] = cmd[ids, axis].clamp(min=lo, max=hi)
            straight = (ids < self.env.num_envs * .2) & (cmd[ids, 0].abs() >= 1.)
            cmd[ids, 1] *= ~straight
        super()._finalize_commands(ids)

    def reset(self, ids):
        if not len(ids):
            return
        self.commands_xy_accumulation[ids] = 0.
        self.last_is_limit_vel[ids] = False
        self.resample(ids, fresh_episode=True)

    def resample(self, ids, *, fresh_episode=False):
        if not len(ids):
            return
        if self.smooth is not None:
            # Level zero of the smooth slope is the G12 flat tile. Reapply its
            # ceiling after either a terrain promotion or a velocity stage change.
            self.update_command_ranges()
            smooth = ids[self.smooth[ids]]
            flat = self.env.terrain_levels[smooth] == 0
            self._set_terrain_ranges(smooth[flat], "flat")
            self._set_terrain_ranges(smooth[~flat], "smooth_slope")
        super().resample(ids, fresh_episode=fresh_episode)
        self.env.commands[ids, 4] = self.env.cfg.rewards.base_height_target

    def step(self):
        # Called after the action has been graded. Preserve WF's fractional
        # standing windows in addition to the usual five-second interval.
        self.time_left.sub_(self.env.dt)
        due = (self.time_left <= 0.) & ~self.env.high_platform_mask
        if self.env.stair_course is not None:
            due &= ~self.env.stair_course.is_stair
        self.resample(due.nonzero(as_tuple=False).flatten())
