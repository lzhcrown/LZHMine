"""Fixed-command student playback with the W1W2 training environment."""

from legged_gym.envs.nezha.w1w2_env import W1W2NezhaEnv
from legged_gym.scripts._play_env import StudentPlayEnv


class W1W2StudentPlayEnv(StudentPlayEnv, W1W2NezhaEnv):
    def _get_env_origins(self):
        from legged_gym.terrains.wf import terrain_level_count

        super()._get_env_origins()
        terrain_cfg = self.cfg.terrain
        direction = getattr(terrain_cfg, "play_stair_direction", None)
        if direction is None:
            return
        kind = "stairs_" + direction
        self.terrain_types.fill_(self.terrain.column_types.index(kind))
        max_level = self.terrain_origins.shape[0] - 1
        if hasattr(terrain_cfg, "required_stair_steps"):
            max_level = min(max_level, len(terrain_cfg.required_stair_steps) - 1,
                            terrain_level_count(terrain_cfg, kind) - 1)
        if hasattr(self, "terrain_level_counts"):
            self.terrain_level_counts.fill_(max_level + 1)
        level = terrain_cfg.play_stair_level
        if level is None:
            self.terrain_levels.clamp_max_(max_level)
        else:
            if not 0 <= level <= max_level:
                raise ValueError(f"--stair_level must be in [0, {max_level}] for this checkpoint's terrain, got {level}")
            self.terrain_levels.fill_(level)
        self.env_origins.copy_(self.terrain_origins[self.terrain_levels, self.terrain_types])

    def _resample_commands(self, env_ids):
        ranges = self.cfg.commands.ranges
        command = (ranges.lin_vel_x[0], ranges.lin_vel_y[0], ranges.ang_vel_yaw[0])
        self.commands[env_ids, :3] = self.commands.new_tensor(command)
        self.commands[env_ids, 4] = self.cfg.rewards.base_height_target
