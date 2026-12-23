"""Verify reward and value task selection together on the G12 v8 CPU environment."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from experiments.registry import clone_config
from test_g12_v1_maneuver import tick
from test_g12_v1_sampling import actual_config_module, env, map_env, mixed, mixed_map_builder, robot
from test_g12_v2_course import GENESIS_V2, MANEUVER_V1, configure_course


pytestmark = pytest.mark.parametrize("mixed", ["g12_v8"], indirect=True)


def prepare(e):
    e.rew_buf = torch.zeros(e.num_envs)
    e.dof_pos_limits = torch.tensor([[-2., 2.]] * 16)
    # LeggedRobot._parse_cfg calls class_to_dict, which iterates dir(scales).
    e.reward_scales = dict(sorted(vars(e.cfg.rewards.scales).items()))
    e.platform_scales = {k: v * e.dt for k, v in e.cfg.rewards.platform_scales.items()}
    e._prepare_reward_function()
    assert len(e.reward_names) == len(set(e.reward_names))
    if e.experiment_key == GENESIS_V2:
        assert e.maneuver_steps is None and e.genesis_maneuver is not None
    elif hasattr(e.cfg.rewards, "legbot_scales"):
        assert e.maneuver_steps is None and e.legbot_rewards is not None
    elif e.experiment_key in ("g12_v1", "g12_v2", "g12_v4", "g12_v9", "g12_v11", "g12_v12", "g12_v13"):
        assert e.maneuver_steps is None and e.maneuver_scales is None
    else:
        assert e.maneuver_steps.gait is None


def test_live_tasks_on_all_columns_and_after_leaving_a_tile(map_env):
    e = map_env
    prepare(e)
    allowed = (e.terrain_types < 2) | (e.terrain_types == 15) | (e.terrain_types == 16)
    default = e.high_platform_mask.long()
    for command, ok in [
        ((.10, 0., -.20), True), ((.1001, 0., -.20), False), ((.15, 0., -.25), False),
        ((.06, .08, .20), True), ((.08, .08, .20), False), ((0., 0., .1999), False),
        ((0., -.10, 0.), True), ((0., .0999, 0.), False), ((.10, -.10, 0.), True),
        ((.1001, .10, .30), False), ((0., .10, -.20), True),
        ((.20, -.20, 0.), True), ((.21, -.20, 0.), False), ((0., 0., 0.), False),
    ]:
        e.commands[:, :3] = torch.tensor(command)
        labels = e.get_critic_task_ids()
        torch.testing.assert_close(labels, default.masked_fill(allowed, 2) if ok else default)
        e._store_actions(e.actions)
        torch.testing.assert_close(e.maneuver_active, labels == 2)
        if command == (0., .10, -.20):
            assert e.turning_in_place_command.all()
            assert (e.maneuver_target == -.20).all()
    # Transfer one eligible robot to a stair tile and another in the reverse direction.
    e.commands[:, 1] = .5
    e.root_states[[0, 2], :2] = e.root_states[[2, 0], :2]
    assert e.get_critic_task_ids()[:3].tolist() == [0, 2, 0]
    e._store_actions(e.actions)
    assert e.maneuver_active[:3].tolist() == [False, True, False]


@pytest.mark.parametrize("speed", [.5, .10])
def test_terrain_relief_uses_executed_command_on_stop_frame(map_env, speed):
    e = map_env
    prepare(e)
    n = e.num_envs
    e.num_bodies = 4
    e.wheel_body_indices = torch.arange(4)
    e.contact_forces = torch.zeros(n, 4, 3)
    e.contact_forces[:, :, 2] = 50.
    e.projected_gravity = torch.tensor([0., 0., -1.]).repeat(n, 1)
    e.base_ang_vel = torch.zeros(n, 3)
    e.env_origins = e.root_states[:, :3].clone()
    # One wheel is on a 20 cm rise, all four touch the ground.
    e.cfg.terrain.border_size = 0
    e.height_samples = torch.tensor([[0], [40]])
    e.rigid_body_states = torch.zeros(n, 4, 13)
    e.rigid_body_states[:, 0, 0] = 1.
    e.rigid_body_states[:, :, 2] = torch.tensor([.31, .11, .11, .11])
    e.commands[:, 1] = speed
    e._store_actions(e.actions)
    e.commands.zero_()
    e.stair_course.update()
    expected = torch.ones(n) if speed > .1 else e.maneuver_active.float()
    torch.testing.assert_close(e.stair_course.relief, expected)
    torch.testing.assert_close(e.stair_course.requested_distance, torch.full((n,), speed * e.dt))
    e._store_actions(e.actions)
    e.stair_course.update()
    assert not e.stair_course.relief.any()


@pytest.fixture
def course(mixed):
    return make_course(mixed)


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


@pytest.mark.parametrize("lateral,yaw", [(.5, 1.), (.10, .20)])
def test_dual_control_and_three_values_give_identical_step_rewards(mixed, actual_config_module, lateral, yaw):
    baseline = deepcopy(mixed)
    baseline.cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    baseline.experiment_key = MANEUVER_V1
    configure_course(baseline.cfg, MANEUVER_V1)
    v1, v8 = make_course(baseline), make_course(mixed)
    assert v1.maneuver_scales is None and v8.maneuver_overrides is None
    assert set(v1.reward_names) == set(v8.reward_names)
    with pytest.raises(ValueError, match="Three task values"):
        v1.get_critic_task_ids()

    # Same physical trajectory on maneuver-eligible ground, stairs and a platform.
    # Include ordinary motion, an executed command change, confirmed steps and failure.
    rng = torch.Generator().manual_seed(42)
    for command in ((.6, 0., 0.), (0., lateral, 0.), (0., 0., yaw), (0., 0., 0.)):
        # Switch front wheels for the turn while the strafe wheel is in cooldown.
        wheel = 1 if command[2] else 0
        for frame in range(9):
            actions = torch.randn((3, 16), generator=rng) * .09
            for e in (v1, v8):
                e.commands[:, :3] = torch.tensor(command)
                e.base_lin_vel[:, :2] = e.commands[:, :2]
                e.base_lin_vel[:, 2] = .35
                e.base_ang_vel[:, 2] = command[2]
                e.base_ang_vel[:, 0] = .4
                e.projected_gravity[:, 0] = .2
                e.stair_course.progress_reward[1] = .3
                e.contact_forces[2, e.trunk_body_index, 0] = 3.
                e.contact_forces[2, e.platform_hip_indices[0], 0] = 2.
                e.dof_vel[:, 3] = 1.2
                e.reset_buf = torch.full((3,), command == (0., 0., 0.) and frame == 8)
                airborne = 1 <= frame <= 6
                e.contact_forces[:, e.wheel_body_indices[wheel], 2] = 0. if airborne else 50.
                e.stair_course.wheel_clearance[:, wheel] = .03 if airborne else 0.
                e.feet_pos[:, wheel, 2] = .14 if airborne else .11
                if frame == 7:
                    e.feet_pos[:, wheel, 1] += .04
                e.last_last_actions.copy_(e.last_actions)
                e.last_actions.copy_(e.actions)
                e._store_actions(actions)
                if frame == 8:
                    e.commands[:, :3].zero_()
                e.compute_reward()
            torch.testing.assert_close(v1.rew_buf, v8.rew_buf, atol=0., rtol=0.)
            torch.testing.assert_close(v1.episode_sums, v8.episode_sums, atol=0., rtol=0.)
    torch.testing.assert_close(v1.episode_sums["maneuver_step"], torch.tensor([.30, 0., 0.]))


def test_minimum_lateral_command_counts_as_motion_only_on_eligible_terrain(course):
    e = course
    e.commands[:, 1] = -.10
    e.base_lin_vel.zero_()
    e.dof_pos[:, 0] = .2
    e.dof_vel[:, e.wheel_indices] = torch.tensor([1., -2., 3., -4.])
    e.contact_forces[:, e.wheel_body_indices[0], 2] = 0.
    tick(e)
    tick(e, resample=True)
    sums = e.episode_sums
    assert e.maneuver_active.tolist() == [True, False, False]
    torch.testing.assert_close(sums["wheel_vel_penalty"], torch.tensor([-.03, -.30, 0.]) * (2 * e.dt))
    torch.testing.assert_close(sums["wheel_contact_loss"], torch.tensor([-.2, 0., 0.]) * e.dt)
    torch.testing.assert_close(sums["moving_hip_default"], torch.tensor([-.2, 0., 0.]) * (2 * e.dt))
    torch.testing.assert_close(sums["joint_pos_penalty"][0], torch.tensor(-.5 * .2 * 2 * e.dt))


def test_wheel_penalty_does_not_enable_all_speed_braking(course):
    e = course
    assert e.cfg.rewards.wheel_stop_penalty_all_speeds is False
    e.dof_vel[:, e.wheel_indices] = torch.tensor([1., -2., 3., -4.])
    e.contact_forces[:, e.wheel_body_indices[0], 2] = 0.
    # A moving strafe and a stair command only penalize the airborne wheel.
    tick(e)
    cost = e.episode_sums["wheel_vel_penalty"]
    expected = torch.tensor([-.03, -.03, 0.]) * e.dt
    torch.testing.assert_close(cost, expected)
    # Fast coasting on a stop command still uses the airborne-wheel rule.
    e.commands[:, :3].zero_()
    e.base_lin_vel[:, 1] = .8
    tick(e)
    torch.testing.assert_close(cost, 2 * expected)
    # Once slow, the ordinary stationary rule still penalizes all four wheels.
    e.base_lin_vel.zero_()
    tick(e)
    torch.testing.assert_close(cost, 12 * expected)


def test_one_table_per_action_through_command_resampling(course):
    e = course
    assert e.get_critic_task_ids().tolist() == [2, 0, 1]
    e.base_lin_vel[:, 2] = 1.
    e.base_ang_vel[:, 0] = .4
    e.projected_gravity[:, 0] = .2
    e.actions[:, 0] = 1.
    tick(e, resample=True)
    assert e.get_critic_task_ids().tolist() == [0, 0, 1]
    assert not e.commands.any()
    sums = e.episode_sums
    torch.testing.assert_close(sums["tracking_lin_vel"], torch.full((3,), 3. * e.dt))
    torch.testing.assert_close(sums["lin_vel_z"], torch.tensor([-.8, -.5, -2.]) * e.dt)
    for key in ("smoothness", "action_rate"):
        torch.testing.assert_close(sums[key], torch.tensor([-.015, -.01, -.01]) * e.dt)
    torch.testing.assert_close(sums["hip_action_smoothness"], torch.tensor([-.01, -.01, 0.]) * e.dt)
    torch.testing.assert_close(
        sums["smoothness"] + sums["hip_action_smoothness"], torch.tensor([-.025, -.020, -.010]) * e.dt)
    torch.testing.assert_close(sums["maneuver_orientation"], torch.tensor([-.20, 0., 0.]) * .2**2 * e.dt)
    torch.testing.assert_close(sums["maneuver_ang_vel_xy"], torch.tensor([-.08, 0., 0.]) * .4**2 * e.dt)
    tick(e)
    torch.testing.assert_close(sums["lin_vel_z"], torch.tensor([-1.3, -1., -4.]) * e.dt)
    for key in ("smoothness", "action_rate"):
        torch.testing.assert_close(sums[key], torch.tensor([-.025, -.020, -.020]) * e.dt)


@pytest.mark.parametrize("turn", [False, True])
def test_v1_repositioning_event_gets_new_scale_only_in_maneuver_task(course, turn):
    e = course
    if turn:
        e.commands[:, :3] = torch.tensor([0., 0., 1.])
        e.base_lin_vel.zero_()
        e.base_ang_vel[:, 2] = 1.
    tick(e)
    wheel = e.wheel_body_indices[0]
    e.contact_forces[:, wheel, 2] = 0.
    e.feet_pos[:, 0, 2] = .14
    e.stair_course.wheel_clearance[:, 0] = .03
    for _ in range(6):
        tick(e)
    assert e.maneuver_steps.relief.tolist() == [True, False, False]
    e.stair_course.wheel_clearance.zero_()
    e.contact_forces[:, wheel, 2] = 50.
    e.feet_pos[:, 0, 2] = .11
    e.feet_pos[:, 0, 1] += .04
    tick(e)
    assert not e.episode_sums["maneuver_step"].any()
    tick(e, resample=True)
    torch.testing.assert_close(e.episode_sums["maneuver_step"], torch.tensor([.15, 0., 0.]))
    torch.testing.assert_close(e.episode_sums["wheel_contact_loss"], torch.tensor([-.004, -.02, 0.]))
