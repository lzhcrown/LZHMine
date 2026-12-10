"""G7 v1 mixed-terrain curriculum based on W1W_2's supported-stair course."""
import numpy as np

PROFILE = "w1w2_stair_course"
TERRAIN_TYPES = (
    "smooth_slope", "rough_slope", "stairs_up", "stairs_down", "obstacles",
    "stepping_stones", "t_stairs", "ramp", "gravel", "rubble", "wall", "speed_bump",
)
STEP_WIDTH = 0.31
LANDING_WIDTH = 3.0


def configure_terrain(cfg):
    vars(cfg).pop("terrain_max_levels", None)
    cfg.generator_profile = cfg.curriculum_rule = PROFILE
    cfg.curriculum = cfg.measure_heights = True
    cfg.mesh_type = "trimesh"
    cfg.terrain_length = cfg.terrain_width = 8.0
    # Higher levels retain the full-flight requirement of nine risers.
    cfg.required_stair_steps = [3, 4, 6, 7, 8, 9, 9, 9, 9, 9, 9]
    cfg.num_rows = cfg.difficulty_reference_rows = len(cfg.required_stair_steps)
    cfg.num_cols = 20
    cfg.max_init_terrain_level = 1
    cfg.min_step_height, cfg.max_step_height = 0.05, 0.30
    cfg.max_slope_angle_deg = 30.0
    cfg.min_discrete_obstacle_height, cfg.max_discrete_obstacle_height = 0.05, 0.30
    cfg.terrain_proportions = [0.05, 0.05, 0.35, 0.30, 0.15, 0., 0., 0., 0.05, 0.05, 0., 0.]
    cfg.horizontal_scale, cfg.vertical_scale, cfg.border_size = 0.1, 0.005, 25.0
    cfg.slope_treshold = 0.75
    cfg.static_friction = cfg.dynamic_friction = 1.0
    cfg.restitution = 0.0
    cfg.wf_sub_terrains = {}
    cfg.sub_terrain_border_width = 0.0
    cfg.spawn_xy_range, cfg.spawn_z_range, cfg.yaw_init_range = 1.0, [0., 0.], 0.0
    cfg.measured_points_x = [step / 10 for step in range(-8, 9)]
    cfg.measured_points_y = [step / 10 for step in range(-5, 6)]
    cfg.selected = False


def _pit_surface(tile, rubble):
    """Reference 5 m pit, with different surface textures on its two halves."""
    h = tile.height_field_raw
    vs, hs = tile.vertical_scale, tile.horizontal_scale
    half = int(round(2.5 / hs))
    cx, cy = tile.length // 2, tile.width // 2
    x0, x1 = max(0, cx - half), min(tile.length, cx + half)
    y0, y1 = max(0, cy - half), min(tile.width, cy + half)
    left, right = h[x0:x1, y0:cy], h[x0:x1, cy:y1]
    if rubble:
        for surface, size, amplitude in ((left, .08, .04), (right, .12, .07)):
            block = max(1, int(round(size / hs)))
            nx, ny = surface.shape
            values = np.random.uniform(-.1 - amplitude, -.1 + amplitude,
                                       ((nx + block - 1) // block, (ny + block - 1) // block))
            surface[:] = np.rint(values / vs).repeat(block, 0).repeat(block, 1)[:nx, :ny]
    else:
        depth = int(round(-.10 / vs))
        left[:] = depth + (np.random.normal(0., .025, left.shape) / vs).astype(int)
        right[:] = depth + (np.random.uniform(-.06, .06, right.shape) / vs).astype(int)


def populate_terrain(terrain, sdk):
    from legged_gym.terrains.wf import terrain_level_count, terrain_reference_level_count

    cfg = terrain.cfg
    rows, cols = cfg.num_rows, cfg.num_cols
    bounds = np.cumsum(cfg.terrain_proportions)
    column_choice = np.arange(cols) / cols + .001
    terrain.column_types = [TERRAIN_TYPES[i] for i in bounds.searchsorted(column_choice, side="right")]
    terrain.tile_types = np.empty((rows, cols), dtype=object)
    terrain.difficulties = np.empty((rows, cols))
    terrain.stair_heights = np.empty((rows, cols))
    terrain.w1w2_stair_course = True
    tiles = ((r, c) for c in range(cols) for r in range(rows)) if cfg.curriculum else np.ndindex(rows, cols)
    for row, col in tiles:
        choice = column_choice[col] if cfg.curriculum else np.random.uniform(0., 1.)
        kind = TERRAIN_TYPES[bounds.searchsorted(choice, side="right")]
        reference_levels = terrain_reference_level_count(cfg, kind)
        max_level = terrain_level_count(cfg, kind) - 1
        reference_max = max(1, reference_levels - 1)
        if cfg.curriculum:
            ratio = min(row, max_level) / reference_max
        else:
            difficulty = np.random.choice([.5, .75, .9])
            ratio = min(1., difficulty / max((reference_levels - 1) / reference_levels, 1e-6))
            if max_level < reference_levels - 1:
                ratio = min(ratio, max_level / reference_max)
        tile = sdk.SubTerrain("terrain", width=terrain.length_per_env_pixels, length=terrain.width_per_env_pixels,
                              vertical_scale=cfg.vertical_scale, horizontal_scale=cfg.horizontal_scale)
        height = cfg.min_step_height + ratio * (cfg.max_step_height - cfg.min_step_height)
        height = np.rint(height / cfg.vertical_scale) * cfg.vertical_scale
        if kind in ("smooth_slope", "rough_slope"):
            slope = ratio * np.tan(np.deg2rad(cfg.max_slope_angle_deg))
            sdk.pyramid_sloped_terrain(tile, slope=-slope if choice < bounds[0] / 2 else slope,
                                       platform_size=LANDING_WIDTH)
            if kind == "rough_slope":
                sdk.random_uniform_terrain(tile, min_height=-.05, max_height=.05, step=.005, downsampled_scale=.2)
        elif kind in ("stairs_up", "stairs_down"):
            # The Gym primitive truncates to integer height units. A negative
            # pyramid ascends when the robot travels outward from its centre.
            signed_height = (height + 1e-8) * (-1 if kind == "stairs_up" else 1)
            sdk.pyramid_stairs_terrain(tile, step_width=STEP_WIDTH, step_height=signed_height,
                                       platform_size=LANDING_WIDTH)
        elif kind == "obstacles":
            obstacle = cfg.min_discrete_obstacle_height + ratio * (
                cfg.max_discrete_obstacle_height - cfg.min_discrete_obstacle_height)
            sdk.discrete_obstacles_terrain(tile, obstacle, 1., 2., 20, platform_size=LANDING_WIDTH)
        elif kind in ("gravel", "rubble"):
            _pit_surface(tile, rubble=kind == "rubble")
        else:
            raise ValueError(f"Unsupported W1W_2 terrain with nonzero proportion: {kind}")
        terrain.tile_types[row, col] = kind
        terrain.difficulties[row, col] = ratio
        terrain.stair_heights[row, col] = height
        terrain.add_terrain_to_map(tile, row, col)
