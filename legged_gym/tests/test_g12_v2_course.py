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

from experiments.g12_v1 import maneuver
from experiments.g12_v2 import genesis
from experiments.registry import clone_config, get_experiment
from legged_gym.terrains.platform_rewards import platform_v1_reward_scales
from legged_gym.terrains.wf import PLATFORM_TYPES
from test_cts_checkpoint_restoration import configure_previous_v2, configure_previous_v7
from test_cts_experiments import actual_config_module
from test_dreamwaq_cts_training_rules import load_classes
from test_platform_rewards import robot
from test_w1w2_training import env


ORDINARY_COLUMNS = (["smooth_slope", "rough_slope"] + ["stairs_up"] * 7 + ["stairs_down"] * 6
                    + ["gravel", "rubble"])
MIXED_COLUMNS = ORDINARY_COLUMNS + ["platform_pit"] * 2 + ["platform_block"] * 2
MANEUVER_V1 = maneuver.REVISION
GENESIS_V2 = genesis.REVISION
ARCHIVED_V2 = "v1_genesis_maneuver_gait"
ARCHIVED_V7 = "v6_maneuver_tilt_high_freq"
THREE_TASKS = (GENESIS_V2, "g12_v7", "g12_v8")
POSTURE_SCALES = {
    MANEUVER_V1: dict(run_still=-.07, stand_still=-.60, hip_default=-.60),
    GENESIS_V2: dict(run_still=-.07, stand_still=-.60, hip_default=-.60),
    ARCHIVED_V2: dict(run_still=-.07, stand_still=-.60, hip_default=-.60),
    "g12_v3": dict(run_still=-.07, stand_still=-.60, hip_default=-.60),
    "g12_v4": dict(run_still=-.07, stand_still=-.60, hip_default=-.60),
    "g12_v4_single_value": dict(run_still=-.07, stand_still=-.60, hip_default=-.60),
    "g12_v5": dict(run_still=-.07, stand_still=-.60, hip_default=-.60),
    "g12_v6": dict(run_still=-.07, stand_still=-.60, hip_default=-.60),
    "g12_v7": dict(run_still=-.07, stand_still=-.60, hip_default=-.60),
    ARCHIVED_V7: dict(run_still=-.07, stand_still=-.60, hip_default=-.60),
    "g12_v8": dict(run_still=-.07, stand_still=-.60, hip_default=-.60),
    "g12_v10": dict(run_still=-.07, stand_still=-.60, hip_default=-.60),
}
TARGET_HEIGHT = dict.fromkeys(POSTURE_SCALES, .53)


def course_experiment(key):
    if key == MANEUVER_V1:
        return maneuver
    if key == GENESIS_V2:
        return genesis
    return get_experiment(key)


def configure_course(cfg, key):
    if key == ARCHIVED_V2:
        configure_previous_v2(cfg)
    elif key == ARCHIVED_V7:
        configure_previous_v7(cfg)
    else:
        course_experiment(key).configure_environment(cfg)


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
        configure_course(cfg, key)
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


@pytest.mark.parametrize("key", POSTURE_SCALES)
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
    _, original, _ = mixed_map_builder("g12_v4")
    cfg, capped, _ = mixed_map_builder("g12_v4", terrain_max_levels=caps)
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


@pytest.fixture(params=POSTURE_SCALES)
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
    configure_course(new.cfg, request.param)
    new.command_ranges = {axis: getattr(new.cfg.commands.ranges, axis) for axis in env.command_ranges}
    return new


def prepare_ordinary_and_platform_probe(env):
    # These reduced fixtures supply only the sensors for the selected terms.
    # An empty third table keeps command snapshots and routing active. No
    # maneuver term should contribute to these ordinary and platform probes.
    if env.experiment_key in THREE_TASKS:
        env.cfg.rewards.maneuver_scales = {}
        if env.experiment_key == GENESIS_V2:
            del env.cfg.rewards.genesis_maneuver
    env._prepare_reward_function()


def test_mixed_rewards_use_each_source_formula_scale_and_clipping(mixed, actual_config_module):
    cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    get_experiment("g7_v1").configure_environment(cfg)
    ordinary = cfg.rewards
    env = mixed
    expected_ordinary_scales = vars(ordinary.scales).copy()
    platform_scales = platform_v1_reward_scales()
    if mixed.experiment_key in ("g12_v5", "g12_v6", ARCHIVED_V7):
        expected_ordinary_scales.update(action_rate=-.01, smoothness=-.01, hip_action_smoothness=-.01)
        platform_scales["smoothness"] = -.01
    if mixed.experiment_key == ARCHIVED_V2:
        expected_ordinary_scales.update(maneuver_foot_height=.12, maneuver_contact_timing=.08)
    if mixed.experiment_key == ARCHIVED_V7:
        expected_ordinary_scales.update(maneuver_tilt_high_freq=-.2)
    if mixed.experiment_key in ("g12_v6", ARCHIVED_V7):
        expected_ordinary_scales.update(thigh_calf_action_smoothness=-.006, wheel_vel_penalty=-.02)
        platform_scales["collision"] = -1.5
    elif mixed.experiment_key == "g12_v10":
        expected_ordinary_scales.update(orientation=-1.5, action_rate=-.02, smoothness=-.02,
                                        wheel_contact_loss=-.01, termination=-1., collision=-1.)
        del platform_scales["collision"]
        platform_scales.update(smoothness=-.008, action_rate=-.008, collision_trunk=-2., collision_hip=-2.,
                               collision_thigh=-1.5, collision_calf=-1.5)
    elif mixed.experiment_key in (MANEUVER_V1, ARCHIVED_V2, "g12_v3", *THREE_TASKS):
        expected_ordinary_scales.update(
            wheel_vel_penalty=-.03, action_rate=-.015, smoothness=-.015, hip_action_smoothness=-.01)
        del platform_scales["collision"]
        platform_scales.update(smoothness=-.015, action_rate=-.015, collision_trunk=-2., collision_hip=-2.,
                               collision_thigh=-1.5, collision_calf=-1.5)
        if mixed.experiment_key != "g12_v3":
            platform_scales.update(collision_trunk=-1.8, collision_hip=-1.8)
        if mixed.experiment_key in (MANEUVER_V1, *THREE_TASKS):
            expected_ordinary_scales.update(action_rate=-.01, smoothness=-.01)
            platform_scales.update(action_rate=-.01, smoothness=-.01)
        if mixed.experiment_key == MANEUVER_V1:
            expected_ordinary_scales.update(maneuver_orientation=-.20, maneuver_ang_vel_xy=-.08, maneuver_step=.15)
            assert env.cfg.rewards.maneuver_overrides == dict(lin_vel_z=-.8, action_rate=-.015, smoothness=-.015)
            assert not hasattr(env.cfg.rewards, "maneuver_scales")
        elif mixed.experiment_key in THREE_TASKS:
            assert env.cfg.rewards.maneuver_scales
            assert not hasattr(env.cfg.rewards, "maneuver_overrides")
            assert course_experiment(mixed.experiment_key).POLICY["critic_task_count"] == 3
        elif mixed.experiment_key == ARCHIVED_V2:
            expected_ordinary_scales.update(
                action_rate=-.01, smoothness=-.01, lin_vel_z=-.8, wheel_vel_penalty=-.02, maneuver_step=.04,
                maneuver_orientation=-.05, maneuver_ang_vel_xy=-.03)
            assert not hasattr(env.cfg.rewards, "maneuver_overrides")
    assert vars(env.cfg.rewards.scales) == expected_ordinary_scales
    platform_scales.update(POSTURE_SCALES[mixed.experiment_key])
    assert env.cfg.rewards.platform_scales == platform_scales
    target = TARGET_HEIGHT[mixed.experiment_key]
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
    prepare_ordinary_and_platform_probe(env)
    env.compute_reward()
    def rates(name):
        return env.episode_sums[name] / env.dt
    torch.testing.assert_close(rates("supported_stair_progress"), torch.tensor([25., 0., 0.]))
    termination = -1. if env.experiment_key == "g12_v10" else -.5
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
    prepare_ordinary_and_platform_probe(env)
    env.compute_reward()
    ordinary = -.8 if env.experiment_key == ARCHIVED_V2 else -.5
    torch.testing.assert_close(env.episode_sums["lin_vel_z"], torch.tensor([ordinary, -2., -2.]) * .25 * env.dt)


@pytest.mark.parametrize("mixed", ["g12_v10"], indirect=True)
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


@pytest.mark.parametrize(("mixed", "weight", "fast_stop"), [
    (MANEUVER_V1, -.03, 1.), ("g12_v8", -.03, 1.), (GENESIS_V2, -.03, 1.), (ARCHIVED_V2, -.02, 1.),
    ("g12_v7", -.03, 1.), ("g12_v10", -.01, 1.), ("g12_v6", -.02, 1.), ("g12_v3", -.03, 10.),
], indirect=["mixed"])
def test_wheel_speed_cost_on_fast_stop_slow_stop_and_turn(mixed, weight, fast_stop):
    env = mixed
    if env.experiment_key in (MANEUVER_V1, *THREE_TASKS):
        assert env.cfg.rewards.wheel_stop_penalty_all_speeds is False
    if env.experiment_key in ("g12_v7", "g12_v8"):
        assert env.cfg.rewards.maneuver_scales["wheel_vel_penalty"] == weight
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
    torch.testing.assert_close(cost, weight * torch.tensor([fast_stop, 10., 1.]))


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
    prepare_ordinary_and_platform_probe(env)
    env.compute_reward()
    terms = {name: env.episode_sums[name] / env.dt for name in names}
    leg_error = .2 + .4 + .99
    ordinary_stand = env.cfg.rewards.scales.stand_still * leg_error * .5
    scales = POSTURE_SCALES[mixed.experiment_key]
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
    prepare_ordinary_and_platform_probe(env)
    env.compute_reward()

    if env.experiment_key in (MANEUVER_V1, ARCHIVED_V2, "g12_v3", "g12_v10", *THREE_TASKS):
        upper_body = -2. if env.experiment_key in ("g12_v3", "g12_v10") else -1.8
        ordinary_cost = -4. if env.experiment_key == "g12_v10" else -2.
        expected = {
            "collision": [ordinary_cost, 0., 0.], "collision_trunk": [0., upper_body, 0.],
            "collision_hip": [0., 2 * upper_body, 0.], "collision_thigh": [0., -1.5, -1.5],
            "collision_calf": [0., -1.5, -3.],
        }
        total_cost = [ordinary_cost, 3 * upper_body - 3., -4.5]
    else:
        total_cost = [-2., -7.5, -4.5] if env.experiment_key in ("g12_v6", ARCHIVED_V7) else [-2., -5., -3.]
        expected = {"collision": total_cost}
    for name, cost in expected.items():
        torch.testing.assert_close(env.episode_sums[name] / env.dt, torch.tensor(cost))
    torch.testing.assert_close(env.rew_buf / env.dt, 10. + torch.tensor(total_cost))


def test_grade_stair_and_two_platforms_at_their_own_thresholds(mixed, monkeypatch):
    from legged_gym.terrains.w1w2_stair_course import StairCourse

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


@pytest.mark.parametrize("old_revision", [
    None, "w1w2_platform", "m20_posture_1p2", "v4_thigh_calf_smoothness_platform_collision",
    "v4_thigh_calf_smoothness_wheel_0p02", "v5_thigh_calf_smoothness_wheel_0p02",
    "v6_turn_orientation_maneuver_ang_vel_xy", ARCHIVED_V2, "v8_genesis_maneuver", "v8_genesis_nezha",
    "v8_genesis_nezha_raw", GENESIS_V2,
])
def test_old_g12_v2_checkpoint_is_distinguished(old_revision):
    from experiments.registry import validate_experiment_revision

    env_key = "g12_v2"
    run = {"experiment_key": env_key}
    if old_revision is not None:
        run["experiment_revision"] = old_revision
    checkpoint = {"train_config": {"runner": run}}
    with pytest.raises(ValueError, match="earlier revision"):
        validate_experiment_revision(env_key, checkpoint)
    if old_revision is not None:
        validate_experiment_revision(env_key, checkpoint, allow_archived=True)
    run["experiment_revision"] = get_experiment(env_key).REVISION
    validate_experiment_revision(env_key, checkpoint)


@pytest.mark.parametrize(("source", "other"), [("g12_v2", "g12_v6"), ("g12_v6", "g12_v2")])
def test_identical_v5_reward_revisions_keep_their_original_experiment_key(source, other):
    from experiments.registry import validate_experiment_revision

    checkpoint = {"train_config": {"runner": {
        "experiment_key": source, "experiment_revision": "v5_thigh_calf_smoothness_wheel_0p02",
    }}}
    validate_experiment_revision(source, checkpoint, allow_archived=True)
    with pytest.raises(ValueError, match=f"Expected a checkpoint from {other}"):
        validate_experiment_revision(other, checkpoint, allow_archived=True)


def test_mixed_course_overrides_do_not_modify_source_experiments(actual_config_module):
    def configured(name):
        cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
        configure_course(cfg, name)
        return cfg

    configured(GENESIS_V2)
    configured(MANEUVER_V1)
    configured("g12_v2")
    configured("g12_v6")
    configured("g12_v7")
    configured("g12_v10")
    ordinary = configured("g7_v1")
    assert ordinary.terrain.max_init_terrain_level == 1
    assert ordinary.terrain.num_rows == len(ordinary.terrain.required_stair_steps) == 11
    assert ordinary.terrain.max_step_height == .30
    assert ordinary.commands.ranges.range_height == [.40, .62]
    source = configured("g7_v2")
    assert source.terrain.max_init_terrain_level == 5
    assert source.terrain.num_rows == 20
    assert source.rewards.base_height_target == .52
    v1 = configured("g12_v1")
    assert v1.terrain.max_init_terrain_level == 0
    assert v1.rewards.base_height_target == .53


def test_starts_and_commands_follow_assigned_terrain(mixed, mixed_map_builder):
    from legged_gym.terrains.w1w2_stair_course import StairCourse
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
    target = TARGET_HEIGHT[mixed.experiment_key]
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


@pytest.mark.parametrize(("mixed", "regional_costs", "smooth_ordinary", "smooth_platform", "rate_ordinary", "rate_platform"), [
    (ARCHIVED_V2, {"hip_action_smoothness": 16 * -.01}, -.01, -.015, -.01, -.015),
    (GENESIS_V2, {"hip_action_smoothness": 16 * -.01}, -.01, -.01, -.01, -.01),
    ("g12_v7", {"hip_action_smoothness": 16 * -.01}, -.01, -.01, -.01, -.01),
    ("g12_v10", {}, -.02, -.008, -.02, -.008),
    ("g12_v8", {"hip_action_smoothness": 16 * -.01}, -.01, -.01, -.01, -.01),
    ("g12_v6", {"hip_action_smoothness": 16 * -.01, "thigh_calf_action_smoothness": 13 * -.006}, -.01, -.01, -.01, -.011),
    ("g12_v5", {"hip_action_smoothness": 16 * -.01}, -.01, -.01, -.01, -.011),
    (MANEUVER_V1, {"hip_action_smoothness": 16 * -.01}, -.01, -.01, -.01, -.01),
    ("g12_v3", {"hip_action_smoothness": 16 * -.01}, -.015, -.015, -.015, -.015),
], indirect=["mixed"])
def test_action_penalties_use_the_executed_command_action_history_and_terrain(
        mixed, regional_costs, smooth_ordinary, smooth_platform, rate_ordinary, rate_platform):
    env = mixed
    env.cfg.terrain.mesh_type = "plane"
    # (vx, vy, yaw), episode control step, platform flag, eligible maneuver.
    updated = env.experiment_key in (MANEUVER_V1, *THREE_TASKS)
    cases = [
        ((0.20, -0.20, 0.), 3, False, True),
        ((0., 0.30, 0.), 3, False, True),
        ((0.15, 0., -0.25), 3, False, not updated),
        ((0.10, 0., -0.20), 3, False, updated),
        ((0., -0.10, 0.), 3, False, updated),
        ((0., 0., 0.25), 3, False, True),
        ((0., 0.19, 0.), 3, False, updated),
        ((0.31, 0.30, 0.), 3, False, False),
        ((0.16, 0., 0.5), 3, False, False),
        ((0., 0., 0.24), 3, False, updated),
        ((0., 0., 0.), 3, False, False),
        ((0., 0.30, 0.), 1, False, True),
        ((0., 0.30, 0.), 2, False, True),
        ((0., 0.30, 0.), 3, True, False),
    ]
    env.num_envs = len(cases)
    env.commands = torch.tensor([cmd for cmd, _, _, _ in cases])
    env.envs_steps_buf = torch.tensor([step for _, step, _, _ in cases]) * env.cfg.control.decimation
    env.high_platform_mask = torch.tensor([platform for _, _, platform, _ in cases])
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
    names = (*regional_costs, "smoothness", "action_rate")
    env.reward_scales = {name: getattr(env.cfg.rewards.scales, name) for name in names}
    env.platform_scales = {name: scale * env.dt for name, scale in env.cfg.rewards.platform_scales.items()
                           if name in names}
    if env.experiment_key in THREE_TASKS:
        # Stair strafing still has the hip cost and uses the ordinary reward table.
        env.stair_course = SimpleNamespace(is_stair=~env.high_platform_mask)
    prepare_ordinary_and_platform_probe(env)

    actions = torch.ones_like(env.actions) * 2.  # clipped to 1 by the real action setter
    env._store_actions(actions)
    if env.experiment_key in THREE_TASKS:
        assert not env.maneuver_active.any()
    env.commands.zero_()  # next command sampled before reward calculation
    env.compute_reward()
    maneuver = torch.tensor([eligible for _, _, _, eligible in cases])
    active = maneuver & torch.tensor([step >= 3 for _, step, _, _ in cases])
    # Second differences per leg are [2, 1.5, 1, 1]: hip cost 4*2², thigh/calf cost 4*(1.5²+1²).
    for term, cost in regional_costs.items():
        torch.testing.assert_close(env.episode_sums[term] / env.dt, active.float() * cost)
    # First differences are 1.5 for the hips and 1 for all other actions.
    action_rate = torch.where(env.high_platform_mask, rate_platform, rate_ordinary)
    smooth_scale = torch.where(env.high_platform_mask, smooth_platform, smooth_ordinary)
    if env.experiment_key == MANEUVER_V1:
        # Ordinary motion costs switch immediately, even before the hip term has three actions.
        torch.testing.assert_close(env.maneuver_active, maneuver)
        action_rate[maneuver] = smooth_scale[maneuver] = -.015
    torch.testing.assert_close(env.episode_sums["action_rate"] / env.dt, 21 * action_rate)
    torch.testing.assert_close(env.episode_sums["smoothness"] / env.dt, 33 * smooth_scale)

    env.commands[:, 1] = 0.30
    # Give just the penalized channels zero second difference; other channels still jerk.
    linear_actions = 2 * env.last_actions - env.last_last_actions
    for term in regional_costs:
        channels = slice(1, 3) if term == "thigh_calf_action_smoothness" else slice(0, 1)
        probe = actions.clone()
        probe.view(-1, 4, 4)[:, :, channels] = linear_actions.view(-1, 4, 4)[:, :, channels]
        env._store_actions(probe)
        torch.testing.assert_close(getattr(env, "_reward_" + term)(), torch.zeros_like(env.rew_buf))


@pytest.mark.parametrize(("mixed", "tilt_term", "turn_tilt", "lateral_tilt", "maneuver_rate"), [
    (MANEUVER_V1, "maneuver_orientation", -.70, -.70, -.18),
    (ARCHIVED_V2, "maneuver_orientation", -.55, -.55, -.13),
    pytest.param("g12_v6", "turn_in_place_orientation", -.6, -.5, -.2, id="archived-v2"),
], indirect=["mixed"])
def test_maneuver_weights_apply_to_body_tilt_and_rates_on_ordinary_terrain(
        mixed, tilt_term, turn_tilt, lateral_tilt, maneuver_rate):
    env = mixed
    env.cfg.terrain.mesh_type = "plane"
    if tilt_term == "turn_in_place_orientation":
        # The previous v2 snapshot extended v6 with these two terms.
        env.cfg.rewards.scales.turn_in_place_orientation = -.1
        env.cfg.rewards.scales.maneuver_ang_vel_xy = -.1
    # Command seen by the policy, platform flag, effective orientation and XY rate coefficients.
    max_speed, min_yaw, min_lateral = (.10, .20, .10) if env.experiment_key == MANEUVER_V1 else (.15, .25, .20)
    cases = [
        ((0., 0., .5), False, turn_tilt, maneuver_rate),
        ((max_speed, 0., -min_yaw), False, turn_tilt, maneuver_rate),
        ((0., -min_lateral, 0.), False, lateral_tilt, maneuver_rate),
        ((0., .3, 0.), False, lateral_tilt, maneuver_rate),
        ((.2, -.2, .6), False, lateral_tilt, maneuver_rate),
        ((.8, 0., 0.), False, -.5, -.1),
        ((0., 0., 0.), False, -.5, -.1),
        ((max_speed + .01, 0., .5), False, -.5, -.1),
        ((0., 0., min_yaw - .01), False, -.5, -.1),
        ((.31, .3, 0.), False, -.5, -.1),
        ((0., min_lateral - .01, 0.), False, -.5, -.1),
        ((0., .4, 0.), True, -.5, 0.),
        ((0., 0., -.5), True, -.5, 0.),
    ]
    n = env.num_envs = len(cases)
    env.commands = torch.tensor([case[0] for case in cases])
    env.high_platform_mask = torch.tensor([case[1] for case in cases])
    env.actions = torch.zeros(n, 16)
    env.projected_gravity = torch.tensor([.3, -.4, -math.sqrt(.75)]).repeat(n, 1)
    env.base_ang_vel = torch.tensor([-.6, .8, 5.]).repeat(n, 1)
    env.base_lin_vel = torch.zeros(n, 3)
    env.rew_buf = torch.zeros(n)
    terms = ("orientation", "ang_vel_xy", tilt_term, "maneuver_ang_vel_xy", "tracking_lin_vel")
    env.reward_scales = {term: getattr(env.cfg.rewards.scales, term) for term in terms}
    env.platform_scales = {term: value * env.dt for term, value in env.cfg.rewards.platform_scales.items()
                           if term in terms}
    env._prepare_reward_function()
    assert env._tilt_rate_state is None
    executed = env.commands.clone()
    env._store_actions(env.actions)
    env.commands.zero_()  # Command resampling before reward must not change which additions apply.
    env.compute_reward()
    sums = env.episode_sums
    tilt_cost = (sums["orientation"] + sums[tilt_term]) / env.dt
    rate_cost = (sums["ang_vel_xy"] + sums["maneuver_ang_vel_xy"]) / env.dt
    torch.testing.assert_close(tilt_cost, .25 * torch.tensor([case[2] for case in cases]))
    torch.testing.assert_close(rate_cost, torch.tensor([case[3] for case in cases]))
    # v1 tracks the executed command. Earlier revisions use the resampled command for tracking.
    tracked = executed if env.experiment_key == MANEUVER_V1 else env.commands
    tracking = 3. * torch.exp(-tracked[:, :2].square().sum(1) / env.cfg.rewards.tracking_sigma)
    torch.testing.assert_close(sums["tracking_lin_vel"] / env.dt, tracking)
    torch.testing.assert_close(env.rew_buf / env.dt, (tracking + tilt_cost + rate_cost).clamp_min(0.))


def prepare_tilt_reward(env, commands):
    env.commands = torch.tensor(commands)
    env.num_envs = len(commands)
    env.actions = torch.zeros(env.num_envs, 16)
    env.base_ang_vel = torch.zeros(env.num_envs, 3)
    env.envs_steps_buf = torch.zeros(env.num_envs, dtype=torch.long)
    env.rew_buf = torch.zeros(env.num_envs)
    env.high_platform_mask = torch.zeros(env.num_envs, dtype=torch.bool)
    env.reward_scales = {"maneuver_tilt_high_freq": env.cfg.rewards.scales.maneuver_tilt_high_freq}
    env.platform_scales = {"tracking_ang_vel": env.cfg.rewards.platform_scales["tracking_ang_vel"] * env.dt}
    env._prepare_reward_function()


@pytest.mark.parametrize("mixed", [ARCHIVED_V7], indirect=True)
def test_tilt_reward_uses_executed_command_ordinary_terrain_and_per_env_resets(mixed):
    env = mixed
    prepare_tilt_reward(env, [
        (.20, -.20, 0.), (.15, 0., -.25), (.8, 0., 0.), (0., 0., 0.),
        (0., .4, 0.), (0., 0., .5), (0., .3, 0.),
    ])
    env.high_platform_mask[-1] = True
    env.cfg.domain_rand.push_robots = env.cfg.domain_rand.disturbance = False
    env._commands_due = lambda: torch.ones(env.num_envs, dtype=torch.bool)
    env._resample_commands = lambda ids: env.commands.zero_()
    env._get_heights = env._get_base_heights = Mock()
    commands = env.commands.clone()

    def step():
        env.envs_steps_buf += env.cfg.control.decimation
        env.commands.copy_(commands)
        env._store_actions(env.actions)
        env._post_physics_step_callback()
        env.compute_reward()

    env.base_ang_vel[:, 0] = 1.
    step()
    assert not env.episode_sums["maneuver_tilt_high_freq"].any()
    env.envs_steps_buf[4] = 0  # Only this environment reset between steps.
    env.base_ang_vel[:, 2] = 3.  # Changing pure yaw in environment 5 adds no cost.
    env.base_ang_vel[[0, 2, 3, 4, 6], 0] += 1.
    env.base_ang_vel[1, 1] = -2.
    step()
    gain = 1 / (1 + math.tan(math.pi * 3 * env.dt))
    expected = -.2 * gain ** 2 * torch.tensor([1., 4., 0., 0., 0., 0., 0.])
    torch.testing.assert_close(env.episode_sums["maneuver_tilt_high_freq"] / env.dt, expected)

    # A steady pitch rate during straight travel must not look like a spike upon switching to a turn.
    env.base_ang_vel[2, 1] = .8
    for _ in range(50):
        step()
    commands[2] = torch.tensor([0., 0., .5])
    step()
    assert abs(env.episode_sums["maneuver_tilt_high_freq"][2]) < 1e-10


@pytest.mark.parametrize("mixed", [ARCHIVED_V7], indirect=True)
def test_tilt_filter_rejects_slow_motion_and_passes_fast_oscillation(mixed):
    env = mixed
    prepare_tilt_reward(env, [(0., .4, 0.)] * 3)
    env._store_actions(env.actions)
    frequency = torch.tensor([1., 3., 10.])
    costs = []
    for t in range(100):
        env.envs_steps_buf += env.cfg.control.decimation
        env.base_ang_vel[:, 0] = torch.sin(2 * math.pi * frequency * t * env.dt)
        env._update_tilt_rate_filter()
        if t >= 50:  # Average over a full second after startup, with equal input power of 0.5.
            costs.append(env._reward_maneuver_tilt_high_freq())
    relative_power = torch.stack(costs).mean(dim=0) / .5
    torch.testing.assert_close(relative_power, torch.tensor([.098, .500, .936]), atol=.001, rtol=0.)
