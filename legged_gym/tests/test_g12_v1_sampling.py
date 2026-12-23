"""Check G12 maneuver sampling on CPU, including the mixed-course command routing."""
from types import SimpleNamespace

import pytest
import torch

from test_cts_experiments import actual_config_module
from legged_gym.terrains.w1w2_stair_course import StairCourse
from test_g12_v2_course import ARCHIVED_V2, GENESIS_V2, MANEUVER_V1, mixed, mixed_map_builder
from test_platform_rewards import robot
from test_cts_runner import cpu_task_registry
from test_w1w2_training import env


RESERVED_CASES = (GENESIS_V2, "g12_v7")
MANEUVER_CASES = (MANEUVER_V1, *RESERVED_CASES, "g12_v8", ARCHIVED_V2)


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


@pytest.mark.parametrize("mixed", MANEUVER_CASES, indirect=True)
@pytest.mark.parametrize("ratio", [0., .10, .50])
def test_final_commands_and_rewards_follow_the_current_surface(map_env, ratio):
    e = map_env
    e.cfg.commands.turn_in_place_ratio = e.cfg.commands.lateral_ratio = ratio
    # Both slope generators at all levels, plus gravel and rubble.
    allowed = (e.terrain_types < 2) | (e.terrain_types == 15) | (e.terrain_types == 16)
    assert allowed.sum() == 80
    torch.testing.assert_close(e._maneuver_terrain_mask(slice(None)), allowed)
    # Fixed commands have no dedicated draw, even when they meet the speed limits.
    for command in ((0., 0., 1.), (0., -.4, 0.)):
        e.commands[:, :3] = torch.tensor(command)
        e._store_actions(e.actions)
        expected = torch.zeros_like(allowed) if e.experiment_key in RESERVED_CASES else allowed
        torch.testing.assert_close(e.maneuver_active, expected)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(25)
        for _ in range(16):
            e._resample_commands(torch.randperm(e.num_envs))
            stairs = e.commands[e.stair_course.is_stair, :3]
            speed = stairs[:, :2].norm(dim=1)
            assert not stairs[speed <= .2, 2].any()
            assert ((speed == 0.) | ((speed >= .3 - 1e-6) & (speed <= .8 + 1e-6))).all()
            assert not e.commands[e.high_platform_mask, 1:3].any()
            e._store_actions(e.actions)
            assert not e.maneuver_active[~allowed].any()
            if ratio == 0. and e.experiment_key in RESERVED_CASES:
                assert not e.maneuver_active.any()
            if ratio == .5:
                assert not e.commands[allowed, 0].any()
                slope = (e.terrain_types < 2) & (e.terrain_levels > 0)
                assert e.commands[slope, 1].any() and e.commands[slope, 2].any()


@pytest.mark.parametrize("mixed", MANEUVER_CASES, indirect=True)
def test_stair_and_platform_draws_match_v3_for_identical_seed(map_env, mixed_map_builder):
    e = map_env
    ids = torch.arange(e.num_envs)
    other = e.stair_course.is_stair | e.high_platform_mask
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(32)
        e._resample_commands(ids)
        current = e.commands.clone()
        e.cfg, e.terrain, _ = mixed_map_builder("g12_v3")
        e.stair_course = StairCourse(e)
        torch.manual_seed(32)
        e._resample_commands(ids)
    assert torch.equal(current[other], e.commands[other])
    assert not torch.equal(current[~other], e.commands[~other])


@pytest.mark.parametrize("mixed", [GENESIS_V2], indirect=True)
def test_v2_and_v7_draw_identical_commands_and_select_the_same_tasks(map_env, mixed_map_builder):
    e = map_env
    ids = torch.arange(e.num_envs)

    def draw():
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(32)
            e.command_ranges = {axis: getattr(e.cfg.commands.ranges, axis) for axis in e.command_ranges}
            e.commands.zero_()
            e._resample_commands(ids)
            return e.commands.clone(), e.get_reward_task_ids()

    v2_commands, v2_tasks = draw()
    e.cfg, e.terrain, _ = mixed_map_builder("g12_v7")
    e.stair_course = StairCourse(e)
    v7_commands, v7_tasks = draw()
    assert v2_tasks.unique().tolist() == [0, 1, 2]
    assert torch.equal(v2_commands, v7_commands)
    assert torch.equal(v2_tasks, v7_tasks)


@pytest.mark.parametrize("mixed", [MANEUVER_V1], indirect=True)
def test_previous_flat_only_checkpoint_restores_its_sampling(map_env, cpu_task_registry):
    e = map_env
    cpu_task_registry.restore_environment_config(e.cfg, {"commands": dict(
        turn_in_place_ratio=.5, lateral_ratio=.5, maneuver_flat_rough_only=True)})
    assert not hasattr(e.cfg.commands, "maneuver_terrain_types")
    e.stair_course = StairCourse(e)
    ids = torch.arange(e.num_envs)
    e._resample_commands(ids)
    assert not e.commands[e.stair_course.is_stair, 1:3].any()
    assert e._maneuver_terrain_mask(ids).sum() == 42
    assert not e.commands[(e.terrain_types < 2) & (e.terrain_levels > 0), 1].any()


@pytest.mark.parametrize("mixed", MANEUVER_CASES, indirect=True)
def test_promotion_demotion_and_leaving_an_eligible_tile(map_env):
    e = map_env
    cfg = e.cfg.commands
    cfg.standing_env_ratio = 0.
    cfg.turn_in_place_ratio, cfg.lateral_ratio = 1., 0.
    ids = torch.tensor([1, 0])
    e.commands[2:] = 12.
    for level in (0, 1, 0):
        # Resampling precedes StairCourse.reset after a curriculum change.
        e.terrain_levels[ids] = level
        e.root_states[ids, 0] = (level + .5) * e.cfg.terrain.terrain_length
        e._resample_commands(ids)
        e._store_actions(e.actions)
        assert e.maneuver_active[ids].all()
        assert (e.commands[2:] == 12.).all()
    # The assigned terrain stays the same. Move onto an incline and adjacent stairs.
    e.root_states[0, 0] += e.cfg.terrain.terrain_length
    e.root_states[1, 1] += e.cfg.terrain.terrain_width
    e._store_actions(e.actions)
    assert e.maneuver_active[:2].tolist() == [True, False]
    e._resample_commands(ids)
    min_yaw = .25 if e.experiment_key == ARCHIVED_V2 else .20
    assert e.commands[0, 0] == 0 and e.commands[0, 2].abs() >= min_yaw
    assert e.commands[1, 0].abs() > .2
    e.root_states[ids, :2] = -1.
    e._resample_commands(ids)
    assert not e.commands[ids, 1].any()
    assert (e.commands[ids, 0].abs() > .2).all()


@pytest.mark.parametrize("mixed", MANEUVER_CASES, indirect=True)
def test_random_commands_without_curriculum_still_respect_terrain(map_env, monkeypatch):
    e = map_env
    e.cfg.commands.curriculum = False
    # Replace the native Gym random helper with deterministic raw lateral, turn and stop draws.
    draws = iter(([0., 0., 0.], [.5, 0., 0.], [0., 1., 0.]))
    def rand_float(lo, hi, shape, device):
        return torch.tensor(next(draws), device=device).repeat(e.num_envs // 3).reshape(shape)
    robot_cls = next(cls for cls in type(e).__mro__ if cls.__name__ == "NezhaRobot")
    monkeypatch.setitem(robot_cls._resample_commands.__globals__, "torch_rand_float", rand_float)
    ids = torch.arange(e.num_envs)
    e._resample_commands(ids)
    allowed = e._maneuver_terrain_mask(ids)
    assert e.commands[allowed, 1].any() and e.commands[allowed, 2].any()
    stairs = e.stair_course.is_stair
    assert (e.commands[stairs & (ids % 3 == 0), 1] == .5).all()
    assert not e.commands[stairs, 2].any()
    assert not e.commands[e.high_platform_mask, 1:3].any()
    assert not e.commands[ids % 3 == 2, :3].any()


@pytest.mark.parametrize("mixed", MANEUVER_CASES, indirect=True)
def test_dedicated_ratios_exclude_stairs_and_platforms_but_preserve_stair_strafing(mixed):
    mixed.num_envs = 32768
    mixed.cfg.terrain.mesh_type = "plane"
    rows = torch.arange(mixed.num_envs)
    ids = rows[rows % 7 != 0].flip(0)
    high = mixed.high_platform_mask = rows % 5 == 0
    stairs = (rows % 5 == 1) | (rows % 5 == 2)
    mixed.stair_course = SimpleNamespace(is_stair=stairs)
    cfg = mixed.cfg.commands
    assert cfg.standing_env_ratio == .15
    mixed.command_ranges.update(ang_vel_yaw=[-1.4, .7], lin_vel_y=[-.4, .8])

    def sample():
        mixed.commands = torch.zeros(mixed.num_envs, 5)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            mixed._resample_commands(ids)
            return mixed.commands, torch.random.get_rng_state()

    assert cfg.turn_in_place_ratio == cfg.lateral_ratio == .1
    sampled, state = sample()
    cfg.turn_in_place_ratio = cfg.lateral_ratio = 0.
    baseline, baseline_state = sample()
    del cfg.turn_in_place_ratio, cfg.lateral_ratio
    legacy, legacy_state = sample()
    assert torch.equal(state, baseline_state) and torch.equal(state, legacy_state)
    assert torch.equal(baseline, legacy)
    assert torch.equal(sampled[:, 3:], baseline[:, 3:])
    ordinary = ~(high | stairs) & (rows % 7 != 0)
    standing = baseline[:, :3].eq(0.).all(dim=1)
    assert standing[ordinary].float().mean().item() == pytest.approx(.15, abs=.012)
    eligible = ordinary & ~standing
    assert torch.equal(sampled[~eligible], baseline[~eligible])
    # The native stair sampler uses cos(pi/2), which is not exactly zero in float32.
    stair = sampled[stairs & (rows % 7 != 0) & ~standing, :3]
    sideways = (stair[:, 0].abs() < 1e-6) & (stair[:, 2] == 0.)
    assert sideways.float().mean().item() == pytest.approx(.25, abs=.02)
    assert (stair[sideways, 1] > 0.).float().mean().item() == pytest.approx(.5, abs=.04)

    # The remaining broad distribution can already yield pure yaw. Count only
    # the dedicated draws by comparing against the same random stream.
    changed = (sampled != baseline).any(dim=1)
    vx, vy, yaw = sampled[changed, :3].unbind(dim=1)
    assert (vx == 0.).all() and ((vy == 0.) ^ (yaw == 0.)).all()
    yaw_min, lateral_min = (.25, .20) if mixed.experiment_key == ARCHIVED_V2 else (.20, .10)
    for axis, floor, lo, hi in ((yaw, yaw_min, -1.4, .7), (vy, lateral_min, -.4, .8)):
        speeds = axis[axis != 0.]
        assert len(speeds) / eligible.sum().item() == pytest.approx(.10, abs=.012)
        assert (speeds.abs() >= floor).all() and (speeds >= lo).all() and (speeds <= hi).all()
        assert speeds.abs().min() < floor + .02
        assert (speeds > 0.).float().mean().item() == pytest.approx(.5, abs=.05)


@pytest.mark.parametrize("mixed", MANEUVER_CASES, indirect=True)
def test_low_speed_random_commands_and_reserved_draws(mixed, monkeypatch):
    e = mixed
    e.cfg.terrain.mesh_type = "plane"
    e.high_platform_mask.zero_()
    e.cfg.commands.standing_env_ratio = 0.
    e.cfg.commands.curriculum = False
    ids = torch.arange(3)
    draws = iter(([0., .15, 0.], [-.10, 0., .099], [0., .25, 0.]))
    robot_cls = next(cls for cls in type(e).__mro__ if cls.__name__ == "NezhaRobot")
    def rand_float(lo, hi, shape, device):
        return torch.tensor(next(draws), device=device).reshape(shape)
    monkeypatch.setitem(robot_cls._resample_commands.__globals__, "torch_rand_float", rand_float)
    e._resample_commands(ids)
    legacy = e.experiment_key == ARCHIVED_V2
    expected = torch.tensor([[0., -.10], [.15, 0.], [0., 0.]])
    torch.testing.assert_close(e.commands[:, :2], torch.zeros_like(expected) if legacy else expected)
    turn, active = e._maneuver_commands()
    assert turn.tolist() == [False, legacy, False]
    assert active.tolist() == [not legacy, legacy, False]
    e.cfg.commands.turn_in_place_ratio = e.cfg.commands.lateral_ratio = .5
    e._sample_maneuver_commands(ids, torch.tensor([.25, .75, 0.]))
    assert e.commands[0, 2].item() == pytest.approx(.25 if legacy else .20)
    assert e.commands[1, 1].item() == pytest.approx(.20 if legacy else .10)
    assert e._maneuver_commands()[1].all()


def test_one_sided_bounds_and_all_standing_without_stair_course(env):
    cfg = env.cfg.commands
    cfg.standing_env_ratio = 0.
    cfg.turn_in_place_ratio = cfg.lateral_ratio = .5
    env.command_ranges.update(ang_vel_yaw=[-.5, .1], lin_vel_y=[0., .2])
    ids = torch.arange(env.num_envs)
    env._sample_maneuver_commands(ids, torch.tensor([0., .25, .5]))
    torch.testing.assert_close(env.commands[:, :3], torch.tensor([
        [0., 0., -.25], [0., 0., -.375], [0., .2, 0.],
    ]))
    cfg.standing_env_ratio = 1.
    env._resample_commands(ids)
    assert not env.commands[:, :3].any()


@pytest.mark.parametrize("turn,lateral,expected", [
    (-.1, .2, "turn_in_place_ratio"), (.5, .6, "lateral_ratio"),
    (1., 0., "ang_vel_yaw"), (0., 1., "lin_vel_y"),
])
def test_impossible_maneuver_settings_are_rejected(env, turn, lateral, expected):
    env.cfg.commands.turn_in_place_ratio = turn
    env.cfg.commands.lateral_ratio = lateral
    env.command_ranges.update(ang_vel_yaw=[-.2, .2], lin_vel_y=[-.1, .1])
    with pytest.raises(ValueError, match=expected):
        env._resample_commands(torch.arange(env.num_envs))
