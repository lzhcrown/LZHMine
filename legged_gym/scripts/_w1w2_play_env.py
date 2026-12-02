"""Fixed-command student playback with the W1W2 training environment."""

from legged_gym.envs.nezha.w1w2_env import W1W2NezhaEnv
from legged_gym.scripts._play_env import StudentPlayEnv


class W1W2StudentPlayEnv(StudentPlayEnv, W1W2NezhaEnv):
    def _get_env_origins(self):
        super()._get_env_origins()
        direction = getattr(self.cfg.terrain, "play_stair_direction", None)
        if direction is None:
            return
        column = self.terrain.column_types.index("stairs_" + direction)
        self.terrain_types.fill_(column)
        level = self.cfg.terrain.play_stair_level
        if level is not None:
            max_level = self.terrain_origins.shape[0] - 1
            required_steps = getattr(self.cfg.terrain, "required_stair_steps", None)
            if required_steps is not None:
                max_level = min(max_level, len(required_steps) - 1)
            if not 0 <= level <= max_level:
                raise ValueError(f"--stair_level must be in [0, {max_level}] for this checkpoint's terrain, got {level}")
            self.terrain_levels.fill_(level)
        self.env_origins.copy_(self.terrain_origins[self.terrain_levels, self.terrain_types])

    def _resample_commands(self, env_ids):
        ranges = self.cfg.commands.ranges
        command = (ranges.lin_vel_x[0], ranges.lin_vel_y[0], ranges.ang_vel_yaw[0])
        self.commands[env_ids, :3] = self.commands.new_tensor(command)
        self.commands[env_ids, 4] = self.cfg.rewards.base_height_target
