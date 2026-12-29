"""Mixed stairs/platform regressions using real environment methods on CPU."""
import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from experiments.registry import clone_config, get_experiment
from legged_gym.terrains.platform_rewards import platform_v1_reward_scales
from legged_gym.terrains.wf import PLATFORM_TYPES
from legged_gym.terrains.w1w2_stair_course import StairCourse
from test_cts_experiments import actual_config_module
from test_dreamwaq_cts_training_rules import load_classes
from test_platform_rewards import robot
from test_w1w2_training import env


ORDINARY_COLUMNS = (["smooth_slope", "rough_slope"] + ["stairs_up"] * 7 + ["stairs_down"] * 6
                    + ["gravel", "rubble"])
MIXED_COLUMNS = ORDINARY_COLUMNS + ["platform_pit"] * 2 + ["platform_block"] * 2
POSTURE_SCALES = dict(run_still=-.07, stand_still=-.60, hip_default=-.60)
TARGET_HEIGHT = .53


def expected_cap(kind):
    if kind in ("stairs_up", "stairs_down"):
        return 15
    if kind in PLATFORM_TYPES:
        return 19
    return 10


@pytest.fixture
def mixed_map_builder(actual_config_module, monkeypatch):
    # Stub only the native geometry primitives; the G12 mixed assembler, ordinary
    # Gym primitive arguments, and G12 platform collision rasters are exercised.
    sdk = Mock()
    sdk.SubTerrain.side_effect = lambda _, **kw: SimpleNamespace(
        **kw, height_field_raw=np.zeros((kw["width"], kw["length"]), dtype=np.int16))
    monkeypatch.setitem(sys.modules, "isaacgym", SimpleNamespace(terrain_utils=sdk))
    path = Path(__file__).parents[1] / "utils" / "terrain.py"
    spec = importlib.util.spec_from_file_location("gym_terrain_for_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def build(key, *, terrain_max_levels=None):
        cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
        get_experiment(key).configure_environment(cfg)
        if terrain_max_levels is not None:
            cfg.terrain.terrain_max_levels = terrain_max_levels
        cfg.terrain.mesh_type = "heightfield"
        cfg.terrain.seed = 10
        state = np.random.get_state()
        try:
            np.random.seed(cfg.terrain.seed)
            terrain = module.Terrain(cfg.terrain, 48)
        finally:
            np.random.set_state(state)
        return cfg, terrain, sdk

    return build


@pytest.mark.parametrize("key", ["g12_v9", "g12_v10", "g12_v11", "g12_v12", "g12_v13", "g12_v14"])
def test_map_keeps_source_tile_sizes_spawn_points_and_height_schedules(mixed_map_builder, key):
    cfg, terrain, sdk = mixed_map_builder(key)
    names = MIXED_COLUMNS
    assert list(terrain.column_types) == names
    np.testing.assert_array_equal(terrain.tile_types, np.tile(names, (20, 1)))
    assert cfg.terrain.required_stair_steps == [3, 4, 6, 7, 8] + [9] * 11
    ordinary_cols = len(names) - 4
    for column, kind in enumerate(names[:ordinary_cols]):
        levels = np.minimum(np.arange(20), expected_cap(kind))
        np.testing.assert_allclose(terrain.env_origins[:, column, 0], (levels + .5) * 8.)
        if kind.startswith("stairs_"):
            np.testing.assert_allclose(terrain.stair_heights[:, column], .05 + .025 * levels)
        else:
            np.testing.assert_allclose(terrain.difficulties[:, column], levels / 10.)
    sdk.discrete_obstacles_terrain.assert_not_called()
    actual_risers = [c.kwargs["step_height"] for c in sdk.pyramid_stairs_terrain.call_args_list]
    max_riser = .05 + .025 * expected_cap("stairs_up")
    assert min(actual_risers) == pytest.approx(-max_riser)
    assert max(actual_risers) == pytest.approx(max_riser)
    centers = terrain.tile_centers_xy
    np.testing.assert_allclose(np.diff(centers[:, -1, 0]), 9.)

    def sample(xy):
        grid = np.rint((xy + cfg.terrain.border_size) / cfg.terrain.horizontal_scale).astype(int)
        return terrain.height_field_raw[grid[..., 0], grid[..., 1]]

    for column in range(ordinary_cols, len(names)):
        pit = names[column] == "platform_pit"
        difficulty = terrain.difficulties[:, column]
        row = np.arange(20)
        assert np.all((row / 10 <= difficulty) & (difficulty < (row + 1) / 10))
        amplitude = np.rint((.2 + .5 * difficulty) / cfg.terrain.vertical_scale)
        np.testing.assert_array_equal(sample(centers[:, column]), -amplitude if pit else amplitude)
        origins = terrain.env_origins[:, column]
        np.testing.assert_allclose(origins[:, 2], sample(origins[:, :2]) * cfg.terrain.vertical_scale)
        offset = centers[:, column, 0] - origins[:, 0]
        np.testing.assert_allclose(offset, 0. if pit else 3.05, atol=1e-5)


def test_per_terrain_caps_preserve_reachable_pit_textures_and_platforms_for_same_seed(mixed_map_builder):
    caps = {"stairs_up": 12, "stairs_down": 12, "gravel": 8, "rubble": 8}
    _, original, _ = mixed_map_builder("g12_v10")
    cfg, capped, _ = mixed_map_builder("g12_v10", terrain_max_levels=caps)
    hs = cfg.terrain.horizontal_scale
    for column, kind in enumerate(MIXED_COLUMNS):
        if kind not in ("gravel", "rubble", *PLATFORM_TYPES):
            continue
        size = cfg.terrain.platform_terrain_length if kind in PLATFORM_TYPES else cfg.terrain.terrain_length
        for level in range(caps.get(kind, expected_cap(kind)) + 1):
            center = capped.tile_centers_xy[level, column]
            np.testing.assert_allclose(center, original.tile_centers_xy[level, column])
            x, y = np.rint((center + cfg.terrain.border_size - size / 2) / hs).astype(int)
            pixels = round(size / hs)
            tile = np.s_[x:x + pixels, y:y + pixels]
            np.testing.assert_array_equal(capped.height_field_raw[tile], original.height_field_raw[tile])


@pytest.fixture(params=["g12_v10"])
def mixed(env, actual_config_module, request):
    w1w2 = type(env)
    nezha = next(c for c in w1w2.__mro__ if c.__name__ == "NezhaRobot")
    classes = load_classes("envs/nezha/mixed_course_env.py", W1W2NezhaEnv=w1w2,
                           NezhaRobot=nezha, LeggedRobot=nezha.__base__,
                           PLATFORM_TYPES=PLATFORM_TYPES, np=np, torch=torch, math=math)
    new = classes["MixedCourseNezhaEnv"].__new__(classes["MixedCourseNezhaEnv"])
    new.__dict__.update(vars(env))
    new.cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    new.experiment_key = request.param
    get_experiment(request.param).configure_environment(new.cfg)
    new.command_ranges = {axis: getattr(new.cfg.commands.ranges, axis) for axis in env.command_ranges}
    return new


@pytest.fixture
def map_env(mixed, mixed_map_builder):
    e = mixed
    e.cfg, e.terrain, _ = mixed_map_builder(e.experiment_key)
    rows, cols = e.terrain.tile_types.shape
    e.num_envs = n = rows * cols
    e.terrain_levels = torch.arange(rows).repeat_interleave(cols)
    e.terrain_types = torch.arange(cols).repeat(rows)
    e.high_platform_mask = e.terrain_types >= e.cfg.terrain.ordinary_num_cols
    e.root_states = torch.zeros(n, 13)
    e.root_states[:, :3] = torch.as_tensor(e.terrain.env_origins.reshape(n, 3))
    e.stair_course = StairCourse(e)
    e.commands = torch.zeros(n, 5)
    e.actions = torch.zeros(n, 16)
    e.reward_scales = vars(e.cfg.rewards.scales)
    return e


def tick(e, *, resample=False):
    e._store_actions(e.actions)
    if resample:
        e.commands.zero_()
    e.compute_reward()


def prepare(e):
    e.rew_buf = torch.zeros(e.num_envs)
    e.dof_pos_limits = torch.tensor([[-2., 2.]] * 16)
    # LeggedRobot._parse_cfg calls class_to_dict, which iterates dir(scales).
    e.reward_scales = dict(sorted(vars(e.cfg.rewards.scales).items()))
    e.platform_scales = {k: v * e.dt for k, v in e.cfg.rewards.platform_scales.items()}
    e._prepare_reward_function()
    assert len(e.reward_names) == len(set(e.reward_names))
    assert e.maneuver_steps is None and e.maneuver_scales is None
    if hasattr(e.cfg.rewards, "legbot_scales"):
        assert e.legbot_rewards is not None


def make_course(e):
    # Exercise ordinary ground, stairs and a platform with identical lateral commands.
    n = e.num_envs
    e.cfg.terrain.mesh_type = "plane"
    e.high_platform_mask = torch.tensor([False, False, True])
    e.stair_course = SimpleNamespace(
        is_stair=torch.tensor([False, True, False]), relief=torch.zeros(n), ground_span=torch.zeros(n),
        wheel_clearance=torch.zeros(n, 4), progress_reward=torch.zeros(n), stall_penalty=lambda: torch.zeros(n),
    )
    e.commands[:] = torch.tensor([0., .5, 0., 0., .53])
    e.base_lin_vel = e.commands[:, :3].clone()
    e.base_ang_vel = torch.zeros(n, 3)
    e.base_height = torch.full((n,), .53)
    e.measured_heights = torch.zeros(n, 187)
    e.feet_pos = torch.zeros(n, 4, 3)
    e.feet_pos[:, :, 2] = .11
    e.dof_vel_limits = torch.tensor([12., 12., 8., 47.] * 4)
    e.torque_limits = torch.tensor([150., 150., 225., 56.] * 4)
    e.wheel_indices = [3, 7, 11, 15]
    e.wheel_body_indices = torch.tensor([6, 10, 14, 16])
    e.trunk_body_index = 2
    e.platform_hip_indices = torch.tensor([0, 4, 8, 12])
    e.platform_thigh_indices = torch.tensor([1, 5, 9, 13])
    e.platform_calf_indices = torch.tensor([3, 7, 11, 15])
    e.penalised_contact_indices = [2, 0, 4, 8, 12, 1, 5, 9, 13, 3, 7, 11, 15]
    e.contact_forces = torch.zeros(n, 17, 3)
    e.contact_forces[:, e.wheel_body_indices, 2] = 50.
    e.last_contacts = torch.ones(n, 4, dtype=torch.bool)
    e.reset_buf = e.time_out_buf = torch.zeros(n, dtype=torch.bool)
    e.envs_steps_buf = torch.full((n,), 20)
    for name in ("actions", "last_actions", "last_last_actions", "torques", "dof_vel",
                 "last_dof_vel", "dof_pos", "default_dof_pos"):
        setattr(e, name, torch.zeros(n, 16))
    prepare(e)
    return e


def test_mixed_rewards_use_each_source_formula_scale_and_clipping(mixed, actual_config_module):
    cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    get_experiment("g7_v1").configure_environment(cfg)
    ordinary = cfg.rewards
    env = mixed
    expected_ordinary_scales = vars(ordinary.scales).copy()
    platform_scales = platform_v1_reward_scales()
    expected_ordinary_scales.update(orientation=-1.5, action_rate=-.02, smoothness=-.02,
                                    wheel_contact_loss=-.01, termination=-1., collision=-1.)
    del platform_scales["collision"]
    platform_scales.update(smoothness=-.008, action_rate=-.008, collision_trunk=-2., collision_hip=-2.,
                           collision_thigh=-1.5, collision_calf=-1.5)
    assert vars(env.cfg.rewards.scales) == expected_ordinary_scales
    platform_scales.update(POSTURE_SCALES)
    assert env.cfg.rewards.platform_scales == platform_scales
    target = TARGET_HEIGHT
    assert env.cfg.rewards.platform_base_height_target == target
    assert not env.uses_shared_platform_rewards
    env.rew_buf = torch.zeros(3)
    # Probe overlapping base height, ordinary-only stair/terminal terms and
    # platform-only roll/yaw. Large stair progress catches per-term clipping.
    names = ("tracking_lin_vel", "supported_stair_progress", "termination", "base_height")
    env.reward_scales = {key: getattr(env.cfg.rewards.scales, key) for key in names}
    env.platform_scales = {key: platform_scales[key] * env.dt
                           for key in ("tracking_lin_vel", "ang_vel_xz", "base_height")}
    env.stair_course = SimpleNamespace(progress_reward=torch.full((3,), 50.))
    env.commands[:, 4] = target
    env.base_height = torch.full((3,), .42)
    env.root_states[:, 2] = 1.18
    env.measured_heights = torch.full((3, 187), .6)
    env.base_lin_vel = torch.zeros(3, 3)
    env.base_ang_vel = torch.tensor([[2., 5., 0.]]).repeat(3, 1)
    env.reset_buf = torch.ones(3, dtype=torch.bool)
    env.time_out_buf = torch.zeros(3, dtype=torch.bool)
    env._prepare_reward_function()
    env.compute_reward()
    def rates(name):
        return env.episode_sums[name] / env.dt
    torch.testing.assert_close(rates("supported_stair_progress"), torch.tensor([25., 0., 0.]))
    termination = -1.
    torch.testing.assert_close(rates("termination"), torch.tensor([termination, 0., 0.]))
    torch.testing.assert_close(rates("ang_vel_xz"), torch.tensor([0., -.2, -.2]))
    ordinary_height_rate = -2. * (.42 - target)**2
    platform_height_rate = -10. * (1.18 - .6 - target)**2
    height_rates = torch.tensor([ordinary_height_rate, platform_height_rate, platform_height_rate])
    torch.testing.assert_close(rates("base_height"), height_rates)
    torch.testing.assert_close(env.rew_buf / env.dt, torch.tensor([28. + termination, 2.8, 2.8]) + height_rates)


def test_vertical_speed_penalty_is_selected_by_terrain(mixed):
    env = mixed
    env.base_lin_vel = torch.tensor([[0., 0., -.5], [0., 0., .5], [0., 0., -.5]])
    env.rew_buf = torch.zeros(3)
    env.reward_scales = {"lin_vel_z": env.cfg.rewards.scales.lin_vel_z}
    env.platform_scales = {"lin_vel_z": env.cfg.rewards.platform_scales["lin_vel_z"] * env.dt}
    env._prepare_reward_function()
    env.compute_reward()
    ordinary = -.5
    torch.testing.assert_close(env.episode_sums["lin_vel_z"], torch.tensor([ordinary, -2., -2.]) * .25 * env.dt)


def test_v10_turn_and_stair_strafe_keep_ordinary_contact_and_tilt_costs(mixed):
    e = mixed
    e.high_platform_mask = torch.tensor([False, False, True])
    e.stair_course = SimpleNamespace(is_stair=torch.tensor([False, True, False]), relief=torch.zeros(3))
    e.commands[:, :3] = torch.tensor([[0., 0., .5], [0., .5, 0.], [.5, 0., 0.]])
    e.projected_gravity[:] = torch.tensor([.6, 0., -.8])
    e.wheel_body_indices = torch.arange(4)
    e.contact_forces = torch.zeros(3, 4, 3)
    e.contact_forces[:, 1:, 2] = 50.
    e.last_contacts = torch.ones(3, 4, dtype=torch.bool)
    e.reset_buf = torch.ones(3, dtype=torch.bool)
    e.time_out_buf = torch.tensor([False, True, False])
    e.rew_buf = torch.zeros(3)
    terms = ("orientation", "wheel_contact_loss", "termination")
    e.reward_scales = {name: getattr(e.cfg.rewards.scales, name) for name in terms}
    e.platform_scales = {k: v * e.dt for k, v in e.cfg.rewards.platform_scales.items() if k in terms}
    e._prepare_reward_function()
    # A single lost contact is filtered on the first frame only.
    e.compute_reward()
    assert not e.episode_sums["wheel_contact_loss"].any()
    e.compute_reward()
    torch.testing.assert_close(e.episode_sums["wheel_contact_loss"], torch.tensor([-.01, -.01, 0.]) * e.dt)
    torch.testing.assert_close(e.episode_sums["orientation"], torch.tensor([-1.5, -1.5, -.5]) * .6**2 * 2 * e.dt)
    # Termination is added after the reward floor and never applies on timeout.
    torch.testing.assert_close(e.rew_buf, torch.tensor([-1., 0., -.8]) * e.dt)


def test_wheel_speed_cost_on_fast_stop_slow_stop_and_turn(mixed):
    env = mixed
    env.commands.zero_()
    env.commands[2, 2] = .5
    env.base_lin_vel = torch.zeros(3, 3)
    env.base_lin_vel[:, 0] = torch.tensor([.6, .5, 0.])
    env.wheel_indices = [3, 7, 11, 15]
    env.wheel_body_indices = [0, 1, 2, 3]
    env.dof_vel = torch.zeros(3, 16)
    env.dof_vel[:, env.wheel_indices] = torch.tensor([-1., 2., -3., 4.])
    env.contact_forces = torch.zeros(3, 4, 3)
    env.contact_forces[:, 1:, 2] = 2.  # Only the first wheel is airborne.
    cost = env._reward_wheel_vel_penalty() * env.cfg.rewards.scales.wheel_vel_penalty
    torch.testing.assert_close(cost, -.01 * torch.tensor([1., 10., 1.]))


def test_platform_posture_and_soft_limits_in_mixed_rollout(mixed):
    env = mixed
    # Ordinary, stationary pit, moving block. Deliberately tilt all three;
    # W1W2 scales static posture by uprightness, while v1 counts full leg error.
    env.projected_gravity[:, 2] = -.35
    env.commands[2, 0] = .7
    env.wheel_indices = [3, 7, 11, 15]
    env.dof_pos_limits = torch.tensor([[-1., 1.]] * 16)
    env.default_dof_pos = torch.zeros(1, 16)
    env.dof_pos = torch.zeros(3, 16)
    env.dof_pos[:, :3] = torch.tensor([.2, -.4, .99])
    env.dof_pos[:, env.wheel_indices] = 8.0
    env.rew_buf = torch.zeros(3)
    env.reward_scales = {"stand_still": env.cfg.rewards.scales.stand_still}
    names = ("stand_still", "run_still", "hip_default", "dof_pos_limits")
    env.platform_scales = {name: env.cfg.rewards.platform_scales[name] * env.dt for name in names}
    env._prepare_reward_function()
    env.compute_reward()
    terms = {name: env.episode_sums[name] / env.dt for name in names}
    leg_error = .2 + .4 + .99
    ordinary_stand = env.cfg.rewards.scales.stand_still * leg_error * .5
    scales = POSTURE_SCALES
    torch.testing.assert_close(terms["stand_still"], torch.tensor([ordinary_stand, scales["stand_still"] * leg_error, 0.]))
    torch.testing.assert_close(terms["run_still"], torch.tensor([0., 0., scales["run_still"] * leg_error]))
    hip_cost = scales["hip_default"] * .2**2
    torch.testing.assert_close(terms["hip_default"], torch.tensor([0., hip_cost, hip_cost]))
    torch.testing.assert_close(terms["dof_pos_limits"], torch.tensor([0., -5. * .09, -5. * .09]))


def test_mixed_contact_weights_count_each_body_once_and_exclude_wheels(mixed):
    env = mixed
    env.trunk_body_index = 2
    env.platform_hip_indices = torch.tensor([0, 4, 8, 12])
    env.platform_thigh_indices = torch.tensor([1, 5, 9, 13])
    env.platform_calf_indices = torch.tensor([3, 7, 11, 15])
    env.penalised_contact_indices = [2, 0, 4, 8, 12, 1, 5, 9, 13, 3, 7, 11, 15]
    env.contact_forces = torch.zeros(3, 17, 3)
    env.contact_forces[:, [6, 10, 14, 16], 2] = 200.  # wheel support
    env.contact_forces[:2, [2, 0, 5, 11], 0] = -.2  # trunk, hip, thigh and calf; lateral contact
    env.contact_forces[1, 4, 1] = 3.  # second hip in pit
    env.contact_forces[2, [9, 7, 15], 2] = 1.  # one thigh and two calves on block
    env.contact_forces[2, [2, 4], 2] = .1  # strict threshold
    env.rew_buf = torch.zeros(3)
    env.base_lin_vel = torch.zeros(3, 3)
    env.commands.zero_()
    # Positive tracking return keeps the collision costs above the total reward floor.
    env.reward_scales = {"tracking_lin_vel": 10., "collision": env.cfg.rewards.scales.collision}
    env.platform_scales = {name: value * env.dt for name, value in env.cfg.rewards.platform_scales.items()
                           if name.startswith("collision")}
    env.platform_scales["tracking_lin_vel"] = 10. * env.dt
    env._prepare_reward_function()
    env.compute_reward()

    expected = {
        "collision": [-4., 0., 0.], "collision_trunk": [0., -2., 0.],
        "collision_hip": [0., -4., 0.], "collision_thigh": [0., -1.5, -1.5],
        "collision_calf": [0., -1.5, -3.],
    }
    total_cost = [-4., -9., -4.5]
    for name, cost in expected.items():
        torch.testing.assert_close(env.episode_sums[name] / env.dt, torch.tensor(cost))
    torch.testing.assert_close(env.rew_buf / env.dt, 10. + torch.tensor(total_cost))


def test_grade_stair_and_two_platforms_at_their_own_thresholds(mixed, monkeypatch):

    env = mixed
    env.init_done = True
    env.max_terrain_level = 20
    env.max_episode_length_s = 20.
    env.terrain.env_length = 8.
    env.terrain_levels = torch.tensor([10, 18, 18])
    env.terrain_types = torch.arange(3)
    stair_cap = expected_cap("stairs_up")
    env.terrain_level_counts = torch.tensor([stair_cap + 1, 20, 20])
    env.terrain_origins = torch.zeros(20, 3, 3)
    env.env_origins = torch.zeros(3, 3)
    env.episode_length_buf = torch.full((3,), 1000)
    env.commands[:, 0] = .5
    env.root_states[:, 0] = torch.tensor([5., 4.5, 4.51])
    env.contact_forces = torch.zeros(3, 4, 3)
    env.termination_contact_indices = [0]
    course = StairCourse.__new__(StairCourse)
    course.env = env
    course.is_stair = torch.tensor([True, False, False])
    course.required_steps = torch.tensor(env.cfg.terrain.required_stair_steps)
    course.requested_distance = torch.full((3,), 2.)
    course.best = torch.zeros(3)
    course.last_promoted = torch.zeros(3, dtype=torch.bool)
    course.last_demoted = torch.zeros(3, dtype=torch.bool)
    course.last_failed = torch.zeros(3, dtype=torch.bool)
    env.stair_course = course
    env._update_terrain_curriculum(torch.arange(3))
    # The stair crossed the distance threshold but had no supported landing.
    # For platforms exactly half a tile does not promote, while 4.51 m does.
    assert env.terrain_levels.tolist() == [9, 17, 19]
    course.best[0] = 9
    for next_level in (*range(10, stair_cap + 1), stair_cap):
        env._update_terrain_curriculum(torch.tensor([0]))
        assert env.terrain_levels[0].item() == next_level
    assert not course.last_promoted[0]
    course.is_stair[0] = False
    # A completed non-stair tile redraws from the levels of its own terrain.
    monkeypatch.setattr(torch, "randint_like", lambda values, high: torch.zeros_like(values))
    monkeypatch.setattr(torch, "rand_like", lambda values, **kwargs: torch.zeros_like(values, **kwargs))
    for kind in ("smooth_slope", "gravel", "rubble"):
        cap = expected_cap(kind)
        env.terrain_level_counts[0] = cap + 1
        env.terrain_levels[0] = cap - 1
        env._update_terrain_curriculum(torch.tensor([0]))
        assert env.terrain_levels[0].item() == cap
        env._update_terrain_curriculum(torch.tensor([0]))
        assert env.terrain_levels[0].item() == 0


def test_mixed_course_overrides_do_not_modify_source_experiments(actual_config_module):
    def configured(name):
        cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
        get_experiment(name).configure_environment(cfg)
        return cfg

    for name in ("g12_v9", "g12_v10", "g12_v11", "g12_v12", "g12_v13", "g12_v14"):
        configured(name)
    ordinary = configured("g7_v1")
    assert ordinary.terrain.max_init_terrain_level == 1
    assert ordinary.terrain.num_rows == len(ordinary.terrain.required_stair_steps) == 11
    assert ordinary.terrain.max_step_height == .30
    assert ordinary.commands.ranges.range_height == [.40, .62]
    source = configured("g7_v2")
    assert source.terrain.max_init_terrain_level == 5
    assert source.terrain.num_rows == 20
    assert source.rewards.base_height_target == .52
    mixed_cfg = configured("g12_v12")
    assert mixed_cfg.terrain.max_init_terrain_level == 0
    assert mixed_cfg.rewards.base_height_target == .53


def test_starts_and_commands_follow_assigned_terrain(mixed, mixed_map_builder):
    from rsl_rl.utils.cts_observations import normalize_height_command

    env = mixed
    env.cfg, env.terrain, _ = mixed_map_builder(env.experiment_key)
    cfg = env.cfg.terrain
    env.num_envs = 2400
    names = MIXED_COLUMNS
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        env._get_env_origins()
        high = env.terrain_types >= cfg.ordinary_num_cols
        is_stair_col = torch.tensor([name.startswith("stairs_") for name in names])
        is_stair = is_stair_col[env.terrain_types]
        assert env.terrain_types.unique().numel() == len(names)
        assert env.terrain_levels.unique().tolist() == [0]
        counts = torch.tensor([expected_cap(kind) + 1 for kind in names])
        torch.testing.assert_close(env.terrain_level_counts, counts[env.terrain_types])
        env.high_platform_mask = high
        env.root_states = torch.zeros(env.num_envs, 13)
        env.root_states[:, :3] = env.env_origins
        env.stair_course = StairCourse(env)
        env.commands = torch.zeros(env.num_envs, 5)
        env._resample_commands(torch.arange(env.num_envs))
        assert env.cfg.commands.wf_settings["terrain_max_command_ranges"]["high_platform"]["standing_probability"] == .1
        high_ids = high.nonzero(as_tuple=True)[0]
        standing_counts = torch.zeros(len(high_ids))
        for _ in range(32):
            env._resample_commands(high_ids)
            standing_counts += (env.commands[high_ids, 0] == 0)
        for shape in PLATFORM_TYPES:
            shape_ids = torch.tensor([kind == shape for kind in names])[env.terrain_types[high_ids]]
            assert standing_counts[shape_ids].mean().item() / 32 == pytest.approx(.1, abs=.02)
    platform = env.commands[high]
    speed = platform[:, 0]
    assert .05 < (speed == 0).float().mean() < .15
    assert torch.all((speed == 0) | ((speed >= .5) & (speed <= 1.)))
    assert (platform[:, 1:3] == 0).all()
    assert (env.commands[is_stair, 1].abs() > .1).any()
    target = TARGET_HEIGHT
    for mask in (high, is_stair, ~(high | is_stair)):
        moving = env.commands[mask, :3].norm(dim=1) > 0.
        assert moving.any() and (~moving).any()
        assert (env.commands[mask, 4] == target).all()
    assert env.cfg.rewards.base_height_target == env.cfg.rewards.platform_base_height_target == target
    schema = env.cfg.env.observation_config
    assert schema["height_command"] == {"range_m": [.40, .62], "default_m": target}
    torch.testing.assert_close(normalize_height_command(env.commands[:, 4], schema),
                               torch.full((env.num_envs,), (target - .51) / .11))
    env.platform_resampling_steps = round(env.cfg.commands.platform_resampling_time / env.dt)
    env.episode_length_buf = torch.full((env.num_envs,), env.platform_resampling_steps)
    torch.testing.assert_close(env._commands_due(), high)


@pytest.mark.parametrize("shape", [None, "block", "pit"], ids=["default-stairs", "fixed-block", "fixed-pit"])
def test_student_play_routes_mixed_checkpoint_to_requested_course(mixed, shape, monkeypatch):
    from legged_gym.scripts._platform_play import configure_fixed_platform
    from legged_gym.terrains.g12_mixed import PROFILE
    from legged_gym.terrains.wf import WFTerrain
    from legged_gym.terrains.w1w2 import PROFILE as STAIR_PROFILE
    import ast

    # Compile playback classes against the CPU training classes, preserving the
    # production multiple-inheritance order without loading the PhysX extension.
    w1w2 = type(mixed).__base__
    cts = next(cls for cls in w1w2.__mro__ if cls.__name__ == "NezhaMoECTSEnv")
    base_play = load_classes("scripts/_play_env.py", NezhaMoECTSEnv=cts,
                             DreamwaqCTSNezhaEnv=type("DreamwaqCTSNezhaEnv", (cts,), {}))["StudentPlayEnv"]
    stair_play = load_classes("scripts/_w1w2_play_env.py", W1W2NezhaEnv=w1w2, StudentPlayEnv=base_play)[
        "W1W2StudentPlayEnv"]
    cls = load_classes("scripts/_mixed_course_play_env.py", W1W2StudentPlayEnv=stair_play,
                       MixedCourseNezhaEnv=type(mixed))["MixedCourseStudentPlayEnv"]
    monkeypatch.setitem(sys.modules, "legged_gym.scripts._mixed_course_play_env",
                        SimpleNamespace(MixedCourseStudentPlayEnv=cls))
    path = Path(__file__).parents[1] / "scripts/play_nezha_moe_cts.py"
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "_configure_traversal_play"]
    scope = dict(configure_fixed_platform=configure_fixed_platform, MAX_ATTEMPT_SECONDS=30.,
                 W1W2_TERRAIN=STAIR_PROFILE, MIXED_TERRAIN=PROFILE)
    exec(compile(tree, str(path), "exec"), scope)
    args = SimpleNamespace(command_x=.7, command_y=0., command_yaw=0., terrain="heightfield",
                           platform_shape=shape, platform_height=.754 if shape else None,
                           platform_width=None, play_num_envs=1)
    play_class, height = scope["_configure_traversal_play"](mixed.cfg, args)
    assert play_class is cls
    assert play_class.compute_reward is type(mixed).compute_reward
    assert play_class._resample_commands is stair_play._resample_commands
    assert play_class.check_termination is base_play.check_termination
    terrain_cfg = mixed.cfg.terrain
    if shape is None:
        assert height is None and terrain_cfg.generator_profile == PROFILE
        assert terrain_cfg.play_stair_direction == "up" and terrain_cfg.play_stair_level is None
        play = cls.__new__(cls)
        play.__dict__.update(vars(mixed))
        play.num_envs = 1
        names = MIXED_COLUMNS
        origins = np.arange(20 * len(names) * 3).reshape(20, len(names), 3)
        play.terrain = SimpleNamespace(column_types=names, env_origins=origins,
                                       tile_centers_xy=origins[:, :, :2])
        cap = expected_cap("stairs_up")
        terrain_cfg.play_stair_level = cap
        play._get_env_origins()
        assert play.terrain_levels.tolist() == [cap]
        assert play.env_origins[0].tolist() == origins[cap, names.index("stairs_up")].tolist()
        terrain_cfg.play_stair_level = cap + 1
        with pytest.raises(ValueError, match=rf"\[0, {cap}\]"):
            play._get_env_origins()
    else:
        assert height == pytest.approx(.755)
        assert terrain_cfg.terrain_width == terrain_cfg.terrain_length == 9.
        terrain = WFTerrain(terrain_cfg, 1, mesh_converter=None)
        assert terrain.tile_types[0, 0] == "platform_" + shape
        block = shape == "block"
        np.testing.assert_allclose(terrain.env_origins[0, 0], [1.45 if block else 4.5, 4.5, 0 if block else -height])
        cells = set(np.unique(terrain.height_field_raw))
        assert cells == {0, 151 if block else -151}


def test_action_penalties_use_the_executed_action_history_and_terrain(mixed):
    env = mixed
    env.cfg.terrain.mesh_type = "plane"
    env.commands[:, :3] = torch.tensor([[.2, -.2, 0.], [0., .3, 0.], [0., 0., .25]])
    env.high_platform_mask = torch.tensor([False, False, True])
    env.actions = torch.zeros(env.num_envs, 16)
    env.last_last_actions = torch.zeros_like(env.actions)
    env.last_actions = torch.zeros_like(env.actions)
    env.last_actions[:, ::4] = -0.5
    env.last_last_actions[:, 1::4] = 0.5
    # Joint angles and targets stay fixed while the action history changes.
    env.dof_pos = torch.zeros_like(env.actions)
    env.joint_pos_target = env.last_joint_pos_target = env.last_last_joint_pos_target = env.dof_pos
    env.cfg.normalization.clip_actions = 1.
    env.rew_buf = torch.zeros(env.num_envs)
    names = ("smoothness", "action_rate")
    env.reward_scales = {name: getattr(env.cfg.rewards.scales, name) for name in names}
    env.platform_scales = {name: scale * env.dt for name, scale in env.cfg.rewards.platform_scales.items()
                           if name in names}
    env._prepare_reward_function()

    actions = torch.ones_like(env.actions) * 2.  # clipped to 1 by the real action setter
    env._store_actions(actions)
    env.commands.zero_()  # next command sampled before reward calculation
    env.compute_reward()
    # Both first and second differences use the same terrain-specific weight.
    scale = torch.where(env.high_platform_mask, -.008, -.02)
    torch.testing.assert_close(env.episode_sums["action_rate"] / env.dt, 21 * scale)
    torch.testing.assert_close(env.episode_sums["smoothness"] / env.dt, 33 * scale)
