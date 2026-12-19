"""Exercise the archived Legbot v9 reward port and terrain routing without Isaac Gym."""

from copy import deepcopy
import math

import pytest
import torch

from experiments.registry import clone_config, get_experiment
from test_g12_v8_tasks import (
    actual_config_module, env, make_course, map_env, mixed, mixed_map_builder, prepare, robot, tick,
)


# The Legbot checkpoint inherited v8's stair and platform configuration.
pytestmark = pytest.mark.parametrize("mixed", [pytest.param("g12_v8", id="archived-legbot")], indirect=True)
LEGACY_TASK_NAMES = ["stairs", "high_platform", "ordinary"]


# Independent pairs of initial weight and unweighted signal. The 16-term test
# includes accelerations, power and torque on both a hip and a wheel.
LEGACY_TERMS = {
    "track_lin_vel_xy_exp": (2., math.exp(-1)),
    "track_ang_vel_z_exp": (1., math.exp(-1)),
    "lin_vel_z_l2": (-2., .6**2),
    "ang_vel_xy_l2": (-.05, .25),
    "joint_acc_l2": (-1.e-7, 250000.),
    "joint_power": (-2.e-5, 26.),
    "joint_torques_l2": (-1.e-4, 25.),
    "base_height_l2": (-1., .22**2),
    "action_rate_l2": (-.01, .75**2),
    "action_smoothness_l2": (-.01, .375**2),
    "undesired_contacts": (-1., 1.),
    "joint_pos_limits": (-2., .6),
    "hip_pos_penalty_l1": (-.08, .8),
    "joint_pos_penalty_l1": (-.01, 4.4),
    "wheel_axis_alignment_l2": (-.6, ((.5 - math.sin(math.radians(2))) / .2)**2),
    "standing_joint_vel_l2": (-.02, 5.),
}


def apply_legbot_snapshot(cfg):
    """Restore the Legbot-specific fields of a legbot_v3_speed_curriculum snapshot on v8."""
    commands = cfg.commands
    del commands.turn_in_place_ratio, commands.lateral_ratio, commands.maneuver_terrain_types
    settings = commands.wf_settings
    platform = settings["terrain_max_command_ranges"]["high_platform"]
    commands.wf_settings = dict(settings, terrain_max_command_ranges={"high_platform": platform},
                                command_range_curriculum=[])
    commands.resampling_time = settings["resampling_time"]
    rewards = cfg.rewards
    del rewards.maneuver_scales, rewards.maneuver_swing_time_s, rewards.maneuver_clearance_m
    del rewards.maneuver_min_swing_distance_m, rewards.maneuver_step_cooldown_s, rewards.maneuver_contact_loss_scale
    rewards.legbot_scales = {name: weight for name, (weight, _) in LEGACY_TERMS.items()}
    rewards.legbot = dict(
        steps_per_iteration=24,
        schedules=dict(lin_vel_z_l2=dict(final_weight=-1., end_it=1500),
                       base_height_l2=dict(final_weight=-10., end_it=5000)),
        tracking_std=.5, contact_threshold=5., contact_history=3, stand_still_scale=2.,
        linear_threshold=.1, yaw_threshold=.1, flatness_std=.03, axle_std=.2,
        deadzone_degrees=2., straight_scale=.25, leg_std=1., wheel_std=5.,
    )


@pytest.fixture
def legbot_env(mixed):
    apply_legbot_snapshot(mixed.cfg)
    return mixed


@pytest.fixture
def legbot_map(map_env):
    apply_legbot_snapshot(map_env.cfg)
    return map_env


@pytest.fixture
def course(legbot_env):
    return make_legbot_course(legbot_env)


def make_legbot_course(mixed):
    e = make_course(mixed)
    e.num_bodies = e.contact_forces.shape[1]
    e.rigid_body_states = torch.zeros(e.num_envs, e.num_bodies, 13)
    e.rigid_body_states[..., 6] = 1.
    e.root_states[:, 2] = .53
    e.dof_acc = torch.zeros_like(e.dof_vel)
    e.time_out_buf = torch.zeros_like(e.reset_buf)
    return e


def test_terrain_selects_one_value_and_reward_table_for_every_command(legbot_map):
    e = legbot_map
    e.platform_thigh_indices = torch.tensor([1, 5, 9, 13])
    e.platform_calf_indices = torch.tensor([3, 7, 11, 15])
    prepare(e)
    assert e.maneuver_scales is e.maneuver_overrides is e.genesis_maneuver is None
    assert not any(name.startswith("maneuver_") for name in e.episode_sums)
    expected = torch.tensor([2, 2] + [0] * 13 + [2, 2] + [1] * 4).repeat(e.cfg.terrain.num_rows)
    for command in ((0., 0., 0.), (.8, 0., 0.), (0., 0., -.2), (0., .1, 0.), (.1, -.4, .6)):
        e.commands[:, :3] = torch.tensor(command)
        torch.testing.assert_close(e.get_critic_task_ids(), expected)
        torch.testing.assert_close(e.get_reward_task_ids(), expected)
        e._store_actions(e.actions)
        torch.testing.assert_close(e.legbot_rewards.active, expected == 2)
    e.stair_course = None
    e.high_platform_mask.zero_()
    assert (e.get_critic_task_ids() == 2).all()


def test_16_legbot_terms_with_signed_total_and_no_extra_termination(course):
    e = course
    e.commands[:, :3] = 0.
    e.base_lin_vel[:] = torch.tensor([.3, -.4, .6])
    e.base_ang_vel[:] = torch.tensor([.3, .4, -.5])
    e.root_states[:, 2] = .75
    e.actions[:, 0], e.last_actions[:, 0], e.last_last_actions[:, 0] = 1., .25, -.125
    e.default_dof_pos = torch.tensor([[0., .8, -1.6, 0.] * 4])
    e.dof_pos[:] = e.default_dof_pos
    e.dof_pos[:, ::4] = -.1
    e.dof_pos[:, 1:4] = torch.tensor([2.2, -2.4, 37.])  # wheel angle has no pose or limit cost
    e.dof_vel.fill_(2.)
    e.dof_vel[:, e.wheel_indices] = -5.
    e.dof_acc[:, [0, 15]] = torch.tensor([300., -400.])
    e.torques[:, [0, 15]] = torch.tensor([3., 4.])
    e.rigid_body_states[:, e.wheel_body_indices, 3:7] = torch.tensor(
        [math.sin(math.pi / 12), 0., 0., math.cos(math.pi / 12)])
    e.contact_forces[:, e.platform_thigh_indices[0], 0] = 6.
    e._after_physics_substep()
    e.reset_buf.fill_(True)
    tick(e)
    terms = LEGACY_TERMS
    for name, (weight, signal) in terms.items():
        expected = torch.tensor([weight * signal * e.dt, 0., 0.])
        torch.testing.assert_close(e.episode_sums["legbot_" + name], expected, atol=1.e-8, rtol=1.e-5)
    assert e.rew_buf[0] < 0.
    assert e.rew_buf[0].item() == pytest.approx(sum(w * s for w, s in terms.values()) * .02)
    assert all(value[0] == 0. for name, value in e.episode_sums.items() if not name.startswith("legbot_"))


def test_local_interpolated_scan_and_upright_weight(course):
    e = course
    e.commands[:, :3] = 0.
    e.root_states[:, 2] = .8
    e.dof_pos[:, 0] = .4
    e.dof_vel.fill_(1.)
    e.projected_gravity[1, 2] = -.35
    scan = e.measured_heights.view(3, 11, 17)
    scan.fill_(99.)  # outside the small scanner
    steps = torch.arange(-2., 3.)
    scan[:, 3:8, 6:11] = .1 + .01 * steps + .02 * steps[:, None]
    scan[2, 5, 8] = float("nan")
    # x offsets {-2, -1, 0, 1, 2}, interpolated y offsets {-1.5, -.5, .5, 1.5}.
    flat = math.exp(-(.01**2 * 2. + .02**2 * 1.25) / .03**2) * torch.tensor([1., .5, 0.])
    terms = e.legbot_rewards.components(e)
    torch.testing.assert_close(terms["base_height_l2"], torch.tensor([.17**2, .17**2, 0.]))
    torch.testing.assert_close(terms["hip_pos_penalty_l1"], .4 * (1. + flat))
    torch.testing.assert_close(terms["standing_joint_vel_l2"], 1.04 * flat)


def test_axles_use_base_heading_and_world_vertical_with_command_gating(course):
    e = course
    s = math.sqrt(.5)
    e.base_quat[:] = torch.tensor([0., 0., s, s])  # base faces world Y
    # One axle points along world Y, one is vertical, one spins about its
    # aligned local Y axis and one has a 1 degree roll within the dead zone.
    h = math.radians(.5)
    e.rigid_body_states[:, e.wheel_body_indices, 3:7] = torch.tensor([
        [0., 0., 0., 1.], [s, 0., 0., s], [-.5, .5, .5, .5],
        [s * math.sin(h), s * math.sin(h), s * math.cos(h), s * math.cos(h)],
    ])
    cost = .5 * ((1. - math.sin(math.radians(2))) / .2)**2
    e.commands[:, :3] = torch.tensor([[0., 0., 0.], [-.3, 0., 0.], [0., -.1, 0.]])
    axle = e.legbot_rewards.components(e)["wheel_axis_alignment_l2"]
    torch.testing.assert_close(axle, cost * torch.tensor([1., .25, 0.]))
    e.commands[:, :3] = torch.tensor([[0., 0., -.1], [.09, .09, 0.], [0., 0., .099]])
    axle = e.legbot_rewards.components(e)["wheel_axis_alignment_l2"]
    torch.testing.assert_close(axle, cost * torch.tensor([0., .25, 1.]))


def test_contacts_are_counted_by_body_over_three_physics_samples(course):
    e = course
    thigh, calf = e.platform_thigh_indices[1], e.platform_calf_indices[3]
    e.contact_forces[:, [e.trunk_body_index, e.platform_hip_indices[1]], 0] = 50.
    e.contact_forces[:, thigh, :2] = torch.tensor([3., 4.])  # exactly 5 N
    e._after_physics_substep()
    assert not e.legbot_rewards.components(e)["undesired_contacts"].any()
    e.contact_forces[:, thigh, 0] = 4.
    e.contact_forces[:, calf, 2] = -6.
    e._after_physics_substep()
    e.contact_forces[:, calf, 2] = 0.
    e._after_physics_substep()
    e.contact_forces[:, thigh] = 0.
    e.legbot_rewards.reset(torch.tensor([1]))
    for count in (2., 1., 0.):
        e._after_physics_substep()
        actual = e.legbot_rewards.components(e)["undesired_contacts"]
        torch.testing.assert_close(actual, torch.tensor([count, 0., count]))


def test_schedules_and_action_history_follow_training_and_physics_clocks(course):
    e = course
    for iteration, vertical, height in [(0, -2., -1.), (750, -1.5, -2.35), (1500, -1., -3.7),
                                        (2500, -1., -5.5), (5000, -1., -10.), (7500, -1., -10.)]:
        weights = e.legbot_rewards.weights(iteration * 24)
        assert weights["lin_vel_z_l2"] == pytest.approx(vertical)
        assert weights["base_height_l2"] == pytest.approx(height)
    e.episode_length_buf = torch.full((3,), 500)
    e.envs_steps_buf[:] = torch.tensor([4, 8, 12])
    e.actions[:, 0] = 1.
    terms = e.legbot_rewards.components(e)
    torch.testing.assert_close(terms["action_smoothness_l2"], torch.tensor([0., 0., 1.]))


def test_v8_stair_and_platform_returns_survive_command_resampling(legbot_env, actual_config_module):
    baseline = deepcopy(legbot_env)
    baseline.cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    baseline.experiment_key = "g12_v8"
    get_experiment("g12_v8").configure_environment(baseline.cfg)
    v8, v9 = make_course(baseline), make_legbot_course(legbot_env)
    v8.root_states.copy_(v9.root_states)
    assert v9.reward_scales == v8.reward_scales and v9.platform_scales == v8.platform_scales
    for command in ((0., .5, 0.), (.6, 0., 0.), (0., 0., -.8), (0., 0., 0.)):
        for e in (v8, v9):
            e.commands[:, :3] = torch.tensor(command)
            e.commands[:, 4] = .53
            e.base_lin_vel[:, :2] = e.commands[:, :2]
            e.base_ang_vel[:, 2] = command[2]
            e.stair_course.progress_reward[1] = .3
            e.contact_forces[1, e.wheel_body_indices[0], 2] = 0.
            e.contact_forces[2, e.trunk_body_index, 0] = 3.
            e.contact_forces[2, e.platform_hip_indices[0], 0] = 2.
            e.dof_vel[:, 3] = 1.2
            e.actions[:, 0] = .2
            e.reset_buf = torch.full((3,), command == (0., 0., 0.))
            tick(e, resample=True)
            assert not e.commands.any()
        assert v9.get_critic_task_ids().tolist() == [2, 0, 1]
        torch.testing.assert_close(v8.rew_buf[1:], v9.rew_buf[1:], atol=0., rtol=0.)
        for name in v9.episode_sums:
            if not name.startswith("legbot_"):
                torch.testing.assert_close(v8.episode_sums[name][1:], v9.episode_sums[name][1:], atol=0., rtol=0.)
    for term, weight in [("track_lin_vel_xy_exp", 2.), ("track_ang_vel_z_exp", 1.)]:
        torch.testing.assert_close(v9.episode_sums["legbot_" + term], torch.tensor([4 * weight * v9.dt, 0., 0.]))


def test_motion_diagnostics_use_executed_ordinary_steps_only(course):
    e = course
    with torch.inference_mode():
        for command, wobble in [((0., 0., -1.), .3), ((.2, -.4, .1), .6), ((.6, 0., 0.), 1.)]:
            e.commands[:, :3] = torch.tensor(command)
            e.base_ang_vel[:, 0] = torch.tensor([wobble, 8., 4.])
            e.base_ang_vel[:, 2] = -.8
            e.base_lin_vel[:, :2] = torch.tensor([.4, -.3])
            tick(e, resample=True)
    assert e.pop_rollout_metrics() == pytest.approx({
        "Legbot/turn_fraction": 1 / 3, "Legbot/lateral_fraction": 1 / 3,
        "Legbot/turn_ang_vel_xy_rms": .3, "Legbot/lateral_ang_vel_xy_rms": .6,
        "Legbot/turn_yaw_mae": .2, "Legbot/turn_xy_speed": .5, "Legbot/lateral_mae": .1,
    })
    assert e.pop_rollout_metrics() == {}
