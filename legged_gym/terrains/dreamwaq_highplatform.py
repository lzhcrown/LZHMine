"""M20 training terrain from Dreamwaq/highplatform (1144ec1)."""

import numpy as np


PROFILE = "dreamwaq_highplatform"
TERRAIN_TYPES = ("smooth_slope", "rough_slope", "stairs_down", "stairs_up", "obstacles", "platform_pit")


def configure_terrain(cfg):
    cfg.generator_profile = PROFILE
    cfg.curriculum_rule = "dreamwaq"
    cfg.mesh_type = "trimesh"
    cfg.curriculum = True
    cfg.terrain_length = cfg.terrain_width = 8.0
    cfg.num_rows = cfg.difficulty_reference_rows = 40
    cfg.num_cols = 20
    cfg.max_init_terrain_level = 20
    cfg.horizontal_scale = 0.1
    cfg.vertical_scale = 0.005
    cfg.border_size = 25.0
    cfg.difficulty_range = [0.0, 1.0]
    cfg.slope_treshold = 0.75
    cfg.static_friction = cfg.dynamic_friction = 1.0
    cfg.restitution = 0.0
    cfg.terrain_proportions = [0.10, 0.15, 0.25, 0.25, 0.10, 0.15]
    cfg.wf_sub_terrains = {}
    cfg.sub_terrain_border_width = 0.0
    cfg.yaw_init_range = 0.0
    cfg.spawn_xy_range = 0.5
    cfg.spawn_z_range = [0.0, 0.0]
    cfg.measure_heights = True
    cfg.measured_points_x = [step / 10 for step in range(-8, 9)]
    cfg.measured_points_y = [step / 10 for step in range(-5, 6)]
    cfg.selected = False
    vars(cfg).pop("ordinary_max_level", None)


def populate_terrain(terrain, gym_terrain_utils, pit_terrain):
    """Fill the standard Gym heightfield, including labels for reward routing."""
    cfg = terrain.cfg
    rows, cols = cfg.num_rows, cfg.num_cols
    # The M20 generator iterates columns first for a curriculum, rows first
    # for a random map. This matters for seeded noise and obstacle draws.
    if cfg.curriculum:
        tiles = ((row, col) for col in range(cols) for row in range(rows))
    else:
        tiles = np.ndindex(rows, cols)
    bounds = terrain.proportions
    column_choices = np.arange(cols) / cols + 0.001
    terrain.column_types = [TERRAIN_TYPES[i] for i in np.searchsorted(bounds, column_choices, side="right")]
    terrain.tile_types = np.empty((rows, cols), dtype=object)
    terrain.difficulties = np.empty((rows, cols), dtype=float)
    for row, col in tiles:
        choice = column_choices[col] if cfg.curriculum else np.random.uniform(0.0, 1.0)
        difficulty = row / rows if cfg.curriculum else np.random.choice([1.0])
        kind = TERRAIN_TYPES[np.searchsorted(bounds, choice, side="right")]
        tile = gym_terrain_utils.SubTerrain(
            "terrain", width=terrain.width_per_env_pixels, length=terrain.length_per_env_pixels,
            vertical_scale=cfg.vertical_scale, horizontal_scale=cfg.horizontal_scale,
        )
        if kind in ("smooth_slope", "rough_slope"):
            slope = 0.1 + 0.5 * difficulty
            if choice < bounds[0] / 2:
                slope *= -1
            gym_terrain_utils.pyramid_sloped_terrain(tile, slope=slope, platform_size=3.0)
            if kind == "rough_slope":
                gym_terrain_utils.random_uniform_terrain(tile, min_height=-0.05, max_height=0.05,
                                                        step=0.005, downsampled_scale=0.2)
        elif kind in ("stairs_down", "stairs_up"):
            height = 0.05 + 0.20 * difficulty
            gym_terrain_utils.pyramid_stairs_terrain(tile, step_width=0.31,
                                                    step_height=-height if kind == "stairs_down" else height,
                                                    platform_size=3.0)
        elif kind == "obstacles":
            gym_terrain_utils.discrete_obstacles_terrain(tile, 0.05 + 0.25 * difficulty, 1., 2., 20,
                                                         platform_size=3.)
        else:
            pit_terrain(tile, depth=0.20 + 0.80 * difficulty, platform_size=4.0)
        terrain.tile_types[row, col] = kind
        terrain.difficulties[row, col] = difficulty
        terrain.add_terrain_to_map(tile, row, col)
