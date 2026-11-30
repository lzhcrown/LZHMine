"""Dreamwaq/highplatform M20 training rules with the Nezha G7 policy interface."""

from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.envs.nezha.dreamwaq_dynamics import DreamwaqDynamicsMixin
from legged_gym.envs.nezha.nezha_moe_cts_env import NezhaMoECTSEnv


class DreamwaqCTSNezhaEnv(DreamwaqDynamicsMixin, NezhaMoECTSEnv):
    # M20 scores the velocity measured after simulation, before its instantaneous push.
    refresh_kinematics_after_callback = False

    def _terrain_move_masks(self, env_ids):
        # M20 grades the final displacement and command at reset for every terrain.
        return LeggedRobot._terrain_move_masks(self, env_ids)

    def _resample_commands(self, env_ids):
        if len(env_ids) == 0:
            return
        limits = self.command_ranges
        if not self.cfg.commands.curriculum:
            for axis, key in enumerate(("lin_vel_x", "lin_vel_y", "ang_vel_yaw")):
                self.commands[env_ids, axis] = self.commands.new_empty(len(env_ids)).uniform_(*limits[key])
            return

        # M20 samples ordinary forward commands from fixed [-1, 1] even as it
        # updates the logged command range when velocity tracking improves.
        self.commands[env_ids, 0] = self.commands.new_empty(len(env_ids)).uniform_(-1., 1.)
        self.commands[env_ids, 1] = self.commands.new_empty(len(env_ids)).uniform_(*limits["lin_vel_y"])
        self.commands[env_ids, 3] = self.commands.new_empty(len(env_ids)).uniform_(*limits["heading"])
        self.commands[env_ids, :2] *= (self.commands[env_ids, :2].norm(dim=1) > .2)[:, None]

        platform_ids = env_ids[self.high_platform_mask[env_ids]]
        high = self.cfg.commands.highplatform
        for axis, key in ((0, "lin_vel_x_pos"), (1, "lin_vel_y"), (3, "heading")):
            self.commands[platform_ids, axis] = self.commands.new_empty(len(platform_ids)).uniform_(*high[key])

    def _post_physics_step_callback(self):
        period = int(self.cfg.commands.resampling_time / self.dt)
        due = (self.episode_length_buf % period == 0).nonzero(as_tuple=False).flatten()
        self._resample_commands(due)
        if self.cfg.commands.heading_command:
            self.commands[:, 2] = (.5 * self._platform_heading_error()).clamp(-1., 1.)
        if self.cfg.terrain.measure_heights:
            self.measured_heights = self._get_heights()
            self.base_height = (self.root_states[:, 2:3] - self.measured_heights).mean(dim=1)
        if self.cfg.domain_rand.push_robots and self.common_step_counter % self.cfg.domain_rand.push_interval == 0:
            self._push_robots()

    def check_termination(self):
        contact = self.contact_forces[:, self.termination_contact_indices].norm(dim=-1).gt(1.).any(dim=1)
        overturned = (self.feet_pos[:, :, 2] > self.root_states[:, 2:3]).all(dim=1)
        heading_failure = (self.high_platform_mask &
                           (self._platform_heading_error().abs() > self.cfg.commands.highplatform["max_heading_error"]))
        self.time_out_buf.copy_(self.episode_length_buf > self.max_episode_length)
        self.reset_buf.copy_(contact | overturned | heading_failure | self.time_out_buf)

    def update_command_curriculum(self, env_ids):
        score = self.episode_sums["tracking_lin_vel"][env_ids].mean() / self.max_episode_length
        if score > .8 * self.reward_scales["tracking_lin_vel"]:
            low, high = self.command_ranges["lin_vel_x"]
            limit = self.cfg.commands.max_curriculum
            self.command_ranges["lin_vel_x"] = [max(-limit, low - .05), min(limit, high + .05)]
