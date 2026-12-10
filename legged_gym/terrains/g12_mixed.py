"""G12 mixed courses join the native W1W2 map and the G12 platform map side by side."""

from copy import copy

import numpy as np

from legged_gym.terrains import w1w2
from legged_gym.terrains.wf import PLATFORM_TYPES, terrain_level_count, terrain_reference_level_count


PROFILE = "w1w2_with_platforms"


def add_platform_course(cfg, platform):
    """Join a configured G7 v1 course with the platform columns of G12 v1."""
    cfg.generator_profile = cfg.curriculum_rule = PROFILE
    cfg.ordinary_max_level = cfg.num_rows - 1
    # Extend both stair directions at their existing 2.5 cm increment.
    extra_stair_levels = 5
    step_increment = (cfg.max_step_height - cfg.min_step_height) / cfg.ordinary_max_level
    cfg.max_step_height += extra_stair_levels * step_increment
    cfg.required_stair_steps = cfg.required_stair_steps + [cfg.required_stair_steps[-1]] * extra_stair_levels
    cfg.ordinary_num_cols = cfg.num_cols
    cfg.ordinary_terrain_proportions = cfg.terrain_proportions
    cfg.platform_terrain_length = platform.terrain_length
    cfg.platform_terrain_width = platform.terrain_width
    cfg.platform_sub_terrain_border_width = platform.sub_terrain_border_width
    cfg.platform_max_init_terrain_level = platform.max_init_terrain_level
    cfg.platform_spawn_xy_range = platform.spawn_xy_range
    cfg.platform_spawn_z_range = list(platform.spawn_z_range)
    cfg.platform_yaw_init_range = platform.yaw_init_range
    cfg.num_rows = platform.num_rows
    cfg.difficulty_reference_rows = platform.difficulty_reference_rows
    cfg.difficulty_range = list(platform.difficulty_range)
    specs = platform.wf_sub_terrains
    cfg.wf_sub_terrains = {kind: specs[kind] for kind in PLATFORM_TYPES}
    # Preserve each source's actual column counts: 20 W1W2, 2 pits, 2 blocks.
    platform_cols = [round(platform.num_cols * specs[kind]["proportion"]) for kind in PLATFORM_TYPES]
    cfg.num_cols = cfg.ordinary_num_cols + sum(platform_cols)
    cfg.terrain_proportions = [p * cfg.ordinary_num_cols / cfg.num_cols for p in cfg.ordinary_terrain_proportions]
    cfg.terrain_proportions += [count / cfg.num_cols for count in platform_cols]


def remove_ordinary_obstacles(cfg):
    """Remove the W1W2 rectangular obstacle columns, retaining all other column counts."""
    ordinary_counts = [round(p * cfg.ordinary_num_cols) for p in cfg.ordinary_terrain_proportions]
    platform_counts = [round(p * cfg.num_cols) for p in cfg.terrain_proportions[len(ordinary_counts):]]
    ordinary_counts[w1w2.TERRAIN_TYPES.index("obstacles")] = 0
    cfg.ordinary_num_cols = sum(ordinary_counts)
    cfg.num_cols = cfg.ordinary_num_cols + sum(platform_counts)
    cfg.ordinary_terrain_proportions = [n / cfg.ordinary_num_cols for n in ordinary_counts]
    cfg.terrain_proportions = [n / cfg.num_cols for n in ordinary_counts + platform_counts]


class MixedTerrain:
    """Use the original tile builders, mesh slopes and spawn origins of each course."""

    def __init__(self, cfg, num_robots, terrain_factory):
        self.cfg, self.num_robots, self.type = cfg, num_robots, cfg.mesh_type
        self.env_length, self.env_width = cfg.terrain_length, cfg.terrain_width
        self.w1w2_stair_course = True
        cfg.num_sub_terrains = cfg.num_rows * cfg.num_cols

        ordinary_cfg = copy(cfg)
        ordinary_cfg.generator_profile = w1w2.PROFILE
        ordinary_cfg.num_cols = cfg.ordinary_num_cols
        # Keep the physical grid and seeded texture draws of the original course.
        ordinary_cfg.num_rows = terrain_reference_level_count(cfg, "stairs_up")
        ordinary_cfg.terrain_proportions = cfg.ordinary_terrain_proportions
        ordinary = terrain_factory(ordinary_cfg, num_robots)

        platform_cfg = copy(cfg)
        platform_cfg.generator_profile = "legbot_wf"
        platform_cfg.num_cols = cfg.num_cols - ordinary_cfg.num_cols
        platform_cfg.terrain_length = cfg.platform_terrain_length
        platform_cfg.terrain_width = cfg.platform_terrain_width
        platform_cfg.sub_terrain_border_width = cfg.platform_sub_terrain_border_width
        platforms = terrain_factory(platform_cfg, num_robots)

        # Meet at a shared border vertex. Both maps keep their own flat borders;
        # height observations, physics vertices and world origins get the same shift.
        split = ordinary.tot_cols - 1
        shift_y = split * cfg.horizontal_scale
        self.tot_rows = max(ordinary.tot_rows, platforms.tot_rows)
        self.tot_cols = split + platforms.tot_cols
        self.border = ordinary.border
        self.height_field_raw = np.zeros((self.tot_rows, self.tot_cols), dtype=np.int16)
        self.height_field_raw[:ordinary.tot_rows, :ordinary.tot_cols] = ordinary.height_field_raw
        self.height_field_raw[:platforms.tot_rows, split:] = platforms.height_field_raw
        self.heightsamples = self.height_field_raw
        if self.type == "trimesh":
            platforms.vertices[:, 1] += shift_y
            self.vertices = np.concatenate((ordinary.vertices, platforms.vertices))
            self.triangles = np.concatenate((ordinary.triangles, platforms.triangles + len(ordinary.vertices)))

        platforms.env_origins[:, :, 1] += shift_y
        self.column_types = ordinary.column_types + platforms.column_types
        # Pad each ordinary column with its own last accessible tile.
        caps = [terrain_level_count(ordinary_cfg, kind) - 1 for kind in ordinary.column_types]
        indices = (np.minimum(np.arange(cfg.num_rows)[:, None], caps), np.arange(ordinary_cfg.num_cols))
        self.env_origins = np.concatenate((ordinary.env_origins[indices], platforms.env_origins), axis=1)
        self.tile_types = np.concatenate((ordinary.tile_types[indices], platforms.tile_types), axis=1)
        self.difficulties = np.concatenate((ordinary.difficulties[indices], platforms.difficulties), axis=1)
        self.stair_heights = np.concatenate((ordinary.stair_heights[indices],
                                             np.ones_like(platforms.difficulties)), axis=1)
        self.tile_centers_xy = self.env_origins[:, :, :2].copy()
        # Convex platforms start on the approach. Bounds use the geometric centre.
        self.tile_centers_xy[:, ordinary_cfg.num_cols:, 0] = (
            np.arange(cfg.num_rows)[:, None] + .5) * platform_cfg.terrain_length
