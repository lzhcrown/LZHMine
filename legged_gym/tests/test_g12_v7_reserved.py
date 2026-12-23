"""G12 v7 and archived Genesis v2 use the sampling source for both rewards and value labels."""

import pytest
import torch

from legged_gym.terrains.w1w2_stair_course import StairCourse
from test_g12_v1_sampling import RESERVED_CASES, map_env, mixed_map_builder
from test_g12_v2_course import GENESIS_V2
from test_g12_v8_tasks import actual_config_module, env, make_course, mixed, prepare, robot, tick


reserved_cases = pytest.mark.parametrize("mixed", RESERVED_CASES, indirect=True)


@pytest.fixture
def course(mixed):
    e = make_course(mixed)
    e.stair_course.is_stair.zero_()
    e.high_platform_mask.zero_()
    e.command_ranges.update(ang_vel_yaw=[.5, .5], lin_vel_y=[.5, .5])
    return e


@reserved_cases
@pytest.mark.parametrize("axis,draw", [(2, .20), (1, .28)])
def test_equal_velocities_follow_draw_and_not_command_shape(course, axis, draw):
    e = course
    e.commands[:, :3] = 0.
    e.commands[:, axis] = .5
    initial = e.commands.clone()
    # Before a training draw, even a fixed playback command uses ordinary rewards.
    assert e.get_critic_task_ids().tolist() == [0, 0, 0]
    ids = torch.tensor([2, 0, 1])
    with torch.inference_mode():
        e._sample_maneuver_commands(ids, torch.tensor([.8, draw, .7]), e._maneuver_terrain_mask(ids))
    assert torch.equal(e.commands, initial)
    assert e.get_critic_task_ids().tolist() == [2, 0, 0]
    e.actions[:, 0] = 1.
    e.base_lin_vel[:, 2] = 1.
    e.base_ang_vel[:, 0] = .4
    e.projected_gravity[:, 0] = .2
    e._store_actions(e.actions)
    # Resample two rows between the action and its reward, preserving every velocity.
    e._sample_maneuver_commands(ids[:2], torch.tensor([draw, .7]), e._maneuver_terrain_mask(ids[:2]))
    assert torch.equal(e.commands, initial)
    assert e.get_critic_task_ids().tolist() == [0, 0, 2]
    e.compute_reward()
    assert e.maneuver_active.tolist() == [True, False, False]
    sums = e.episode_sums
    if e.experiment_key == GENESIS_V2:
        # Genesis replaces the entire score on the reserved row. Ordinary rows
        # retain G12 tracking, rate and vertical-velocity terms at the same command.
        assert e.rew_buf[0] == sums["genesis_total"][0] > .13
        assert e.rew_buf[1] == e.rew_buf[2] <= .13
        assert not sums["genesis_total"][1:].any()
        torch.testing.assert_close(sums["lin_vel_z"], torch.tensor([0., -.5, -.5]) * e.dt)
        torch.testing.assert_close(sums["action_rate"], torch.tensor([0., -.01, -.01]) * e.dt)
        first = e.rew_buf.clone()
        tick(e)
        assert e.maneuver_active.tolist() == [False, False, True]
        torch.testing.assert_close(e.rew_buf, first.flip(0))
        torch.testing.assert_close(sums["genesis_total"], torch.tensor([first[0], 0., first[0]]))
        return
    torch.testing.assert_close(sums["lin_vel_z"], torch.tensor([-.8, -.5, -.5]) * e.dt)
    for name in ("smoothness", "action_rate"):
        torch.testing.assert_close(sums[name], torch.tensor([-.015, -.01, -.01]) * e.dt)
    torch.testing.assert_close(sums["hip_action_smoothness"], torch.full((3,), -.01 * e.dt))
    torch.testing.assert_close(sums["maneuver_orientation"], torch.tensor([-.20, 0., 0.]) * .2**2 * e.dt)
    torch.testing.assert_close(sums["maneuver_ang_vel_xy"], torch.tensor([-.08, 0., 0.]) * .4**2 * e.dt)
    tick(e)
    assert e.maneuver_active.tolist() == [False, False, True]
    torch.testing.assert_close(sums["lin_vel_z"], torch.tensor([-1.3, -1., -1.3]) * e.dt)


@pytest.mark.parametrize("mixed", ["g12_v7"], indirect=True)
def test_landing_and_contact_relief_require_reserved_source(course):
    e = course
    ids = torch.arange(3)
    e._sample_maneuver_commands(ids, torch.tensor([.28, .7, .28]), e._maneuver_terrain_mask(ids))
    tick(e)
    wheel = e.wheel_body_indices[0]
    e.contact_forces[:, wheel, 2] = 0.
    e.feet_pos[:, 0, 2] += .03
    e.stair_course.wheel_clearance[:, 0] = .03
    for _ in range(6):
        tick(e)
    assert e.maneuver_steps.relief.tolist() == [True, False, True]
    e.contact_forces[:, wheel, 2] = 50.
    e.feet_pos[:, 0, 2] -= .03
    e.stair_course.wheel_clearance.zero_()
    e.feet_pos[:, 0, 1] += .04
    tick(e)
    # A pending touchdown cannot pay on an ordinary redraw of the same velocity.
    e._sample_maneuver_commands(ids[2:], torch.tensor([.7]), torch.tensor([True]))
    tick(e)
    torch.testing.assert_close(e.episode_sums["maneuver_step"], torch.tensor([.15, 0., 0.]))
    torch.testing.assert_close(e.episode_sums["wheel_contact_loss"], torch.tensor([-.004, -.02, -.004]))


@reserved_cases
def test_partial_resampling_and_external_commands_clear_only_affected_rows(course, monkeypatch):
    e = course
    ids = torch.arange(3)
    e._sample_maneuver_commands(ids, torch.tensor([.20, .28, .20]), e._maneuver_terrain_mask(ids))
    assert e.get_critic_task_ids().tolist() == [2, 2, 2]
    e.commands[0, 2] *= -1
    assert e.get_critic_task_ids().tolist() == [0, 2, 2]
    e.high_platform_mask[0] = True
    e._resample_commands(ids[:1])
    assert e.get_critic_task_ids().tolist() == [1, 2, 2]
    e.high_platform_mask.zero_()
    e.cfg.commands.standing_env_ratio = 1.
    e._resample_commands(ids[1:2])
    assert not e.commands[1, :3].any()
    e.commands[0, 2] = e.commands[1, 1] = .5
    e.commands[0, 0] = 0.
    assert e.get_critic_task_ids().tolist() == [0, 0, 2]
    e.cfg.commands.curriculum = False
    # The CPU fixture omits Isaac Gym's torch_rand_float import. Make the
    # non-curriculum draw reproduce the prior reserved yaw command exactly.
    robot_cls = next(cls for cls in type(e).__mro__ if cls.__name__ == "NezhaRobot")
    draws = iter((0., 0., .5))
    monkeypatch.setitem(robot_cls._resample_commands.__globals__, "torch_rand_float",
                        lambda lo, hi, shape, device: torch.full(shape, next(draws), device=device))
    e._resample_commands(ids[2:])
    assert e.commands[2, :3].tolist() == [0., 0., .5]
    assert e.get_critic_task_ids().tolist() == [0, 0, 0]


@pytest.mark.parametrize("mixed", ["g12_v7"], indirect=True)
def test_v7_preserves_v8_draws_and_excludes_random_matches(map_env, mixed_map_builder):
    e = map_env
    prepare(e)
    ids = torch.arange(e.num_envs - 1, -1, -1)
    allowed = e._maneuver_terrain_mask(ids).flip(0)

    def sample():
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(52)
            e._resample_commands(ids)
            tasks = e.get_critic_task_ids()
            e._store_actions(e.actions)
            assert torch.equal(tasks == 2, e.maneuver_active)
            return e.commands.clone(), tasks, torch.random.get_rng_state()

    v7, v7_tasks, v7_rng = sample()
    # Replay just the ordinary random stream. Reserved draws overwrite it in v7 and v8.
    e.cfg.commands.turn_in_place_ratio = e.cfg.commands.lateral_ratio = 0.
    baseline, plain_tasks, _ = sample()
    assert not (plain_tasks == 2).any()
    changed = (v7 != baseline).any(1)
    assert torch.equal(v7_tasks == 2, changed)
    assert changed.any() and not changed[~allowed].any()
    assert (v7[changed, 2] != 0.).any() and (v7[changed, 1] != 0.).any()
    e.cfg, e.terrain, _ = mixed_map_builder("g12_v8")
    e.stair_course = StairCourse(e)
    v8, v8_tasks, v8_rng = sample()
    assert torch.equal(v7, v8) and torch.equal(v7_rng, v8_rng)
    assert torch.equal(v7_tasks[~allowed], v8_tasks[~allowed])
    assert (v8_tasks[changed] == 2).all()
    assert ((v8_tasks == 2) & (v7_tasks == 0)).any()


@reserved_cases
def test_reserved_command_is_still_gated_by_current_terrain(map_env):
    e = map_env
    prepare(e)
    ids = torch.arange(e.num_envs)
    e._sample_maneuver_commands(ids, torch.full((e.num_envs,), .28), e._maneuver_terrain_mask(ids))
    assert e.get_critic_task_ids()[:3].tolist() == [2, 2, 0]
    e.root_states[[0, 2], :2] = e.root_states[[2, 0], :2]
    assert e.get_critic_task_ids()[:3].tolist() == [0, 2, 0]
    e._store_actions(e.actions)
    assert e.maneuver_active[:3].tolist() == [False, True, False]
    assert not e.maneuver_active[e.stair_course.is_stair | e.high_platform_mask].any()
