"""Check Dog27 ordinary rewards, base platform returns and two-task dispatch on CPU."""

from copy import deepcopy
import math

import pytest
import torch

from experiments import g12_base
from experiments.registry import clone_config, get_experiment
from test_g12_course import (
    actual_config_module, env, make_course, map_env, mixed, mixed_map_builder, prepare, robot, tick,
)


pytestmark = pytest.mark.parametrize("mixed", ["g12_v11"], indirect=True)


@pytest.fixture
def course(mixed):
    return make_dog27_course(mixed)


def make_dog27_course(mixed):
    e = make_course(mixed)
    e.stair_course.direction = torch.tensor([0., 1., 0.])
    e.env_origins = torch.zeros(e.num_envs, 3)
    e.root_states[:, 2] = .53
    e.dof_acc = torch.zeros_like(e.dof_vel)
    e.time_out_buf = torch.zeros_like(e.reset_buf)
    return e


def counterpart(mixed, actual_config_module, key=None):
    baseline = deepcopy(mixed)
    baseline.cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    baseline.experiment_key = key
    (g12_base if key is None else get_experiment(key)).configure_environment(baseline.cfg)
    baseline.command_ranges = {key: getattr(baseline.cfg.commands.ranges, key) for key in mixed.command_ranges}
    return baseline


@pytest.mark.parametrize("command", [
    (0., 0., 0.), (.8, 0., 0.), (0., 0., -1.), (0., .5, 0.), (.2, .5, .8), (.8, .2, .5),
])
def test_v9_reweights_all_commands_on_ground_and_stairs_only(mixed, actual_config_module, command):
    v9 = make_dog27_course(counterpart(mixed, actual_config_module, "g12_v9"))
    v11 = make_dog27_course(mixed)
    for e in (v9, v11):
        e.commands[:, :3] = torch.tensor(command)
        e.base_lin_vel[:, :2] = e.commands[:, :2]
        e.base_ang_vel[:, 2] = command[2]
        e.dof_vel[:, e.LEG_JOINT_IDS] = 2.
        tick(e, resample=True)
    active = torch.tensor([1., 1., 0.])
    for term in ("track_linear_velocity", "track_angular_velocity"):
        torch.testing.assert_close(v9.episode_sums["dog27_" + term], active * 2. * v9.dt)
    expected = -.005 * 4. if any(command) else 0.
    torch.testing.assert_close(v9.episode_sums["dog27_leg_motion_penalty"], active * expected * v9.dt)
    torch.testing.assert_close(v9.dog27_rewards.tracking_sum, v11.dog27_rewards.tracking_sum)
    torch.testing.assert_close(v9.rew_buf[2], v11.rew_buf[2], atol=0., rtol=0.)


@pytest.mark.parametrize("other", ["legbot_scales", "maneuver_scales", "maneuver_overrides", "genesis_maneuver"])
def test_dog27_rejects_additional_reward_tables(mixed, other):
    setattr(mixed.cfg.rewards, other, {})
    with pytest.raises(ValueError, match="Dog27"):
        prepare(mixed)


def test_dog27_signed_return_includes_each_term_once_on_ground_and_stairs(course):
    e = course
    # Both the near-stop posture term and the moving leg cost are active.
    e.commands[:, :3] = torch.tensor([0., .075, 0.])
    e.base_lin_vel[:] = torch.tensor([.3, .475, .6])
    e.base_ang_vel[:] = torch.tensor([.3, .4, -.5])
    e.root_states[:, 10:13] = torch.tensor([.6, .8, 3.])  # world, distinct from body rates
    e.projected_gravity[:] = torch.tensor([.19, 0., -math.sqrt(1. - .19**2)])
    e.actions[:, 0], e.last_actions[:, 0], e.actions[:, 3] = 1., .25, -.5
    e.default_dof_pos[:] = torch.tensor([0., .8, -1.6, 0.] * 4)
    e.dof_pos.copy_(e.default_dof_pos)
    e.dof_pos[:, :4] += torch.tensor([.05, .1, -.3, 37.])
    e.dof_vel.fill_(2.)
    e.dof_vel[:, e.wheel_indices] = -4.
    e.dof_acc[:, [0, 14, 15]] = torch.tensor([300., -400., 700.])
    e.contact_forces[:, e.wheel_body_indices[0]] = 0.
    e.stair_course.progress_reward[1] = 50.  # Old W1W2 stair term must not leak in.
    e.reset_buf.fill_(True)
    tick(e, resample=True)

    # The calf is at -1.9 rad, 0.1 beyond the soft limit. The spinning wheel
    # contributes to wheel tracking but never to pose, joint limits or acceleration.
    terms = {
        "track_linear_velocity": (1., math.exp(-1.)),
        "track_angular_velocity": (1., math.exp(-(.5**2 + .05 * .25) / .5)),
        "body_orientation_l2": (-2.5, .19**2),
        "pose": (.5, math.exp(-(1. + 1. + 4.) / 12)),
        "body_ang_vel": (-.1, 1.),
        "is_terminated": (-200., 1.),
        "joint_acc_l2": (-2.5e-7, 250000.),
        "joint_pos_limits": (-10., .1),
        "action_rate_l2": (-.05, .75**2 + .5**2),
        "stand_still": (-1., .05**2 + .1**2 + .3**2),
        "wheel_roll_tracking": (.35, math.exp(-(4. / 8.)**2) * .7),
        "wheel_contact_bonus": (.05, .75),
        "leg_motion_penalty": (-.01, 4. * .6),
        "commanded_uphill_progress": (3., 0.),
    }
    assert vars(e.cfg.rewards.scales) == {name: w for name, (w, _) in terms.items()}
    for name, (weight, value) in terms.items():
        expected = torch.tensor([weight * value * e.dt] * 2 + [0.])
        torch.testing.assert_close(e.episode_sums["dog27_" + name], expected, atol=1.e-8, rtol=1.e-5)
    assert not any(v[:2].any() for name, v in e.episode_sums.items() if not name.startswith("dog27_"))
    assert e.rew_buf[0].item() == pytest.approx(.02 * sum(w * value for w, value in terms.values()))
    assert e.rew_buf[0] < 0.


def test_pose_and_standing_use_distinct_boundaries_and_combined_command(course):
    e = course
    e.dof_pos[:, :3] = torch.tensor([.15, .35, .50])
    e.dof_vel.fill_(1.)
    e.commands[:, :3] = torch.tensor([[0., 0., .05], [.10, 0., 0.], [.06, 0., .06]])
    terms = e.dog27_rewards.components(e)
    stand = math.exp(-(3.0**2 + 3.5**2 + (.50 / .15)**2) / 12.)
    move = math.exp(-3. / 12.)
    # At 0.10 the pose tolerances are relaxed but stand_still still counts.
    torch.testing.assert_close(terms["pose"], torch.tensor([stand, move, move]))
    torch.testing.assert_close(terms["stand_still"], torch.tensor([.395, .395, 0.]))
    torch.testing.assert_close(terms["leg_motion_penalty"], torch.tensor([0., 1., 1.]))
    e.commands[:, 0] = 1.5
    torch.testing.assert_close(e.dog27_rewards.components(e)["pose"], torch.full((3,), move))


def test_joint_limits_sum_both_sides_and_exclude_wheel_angles(course):
    e = course
    # The fixture's [-2, 2] range contracts to [-1.8, 1.8] at 90%.
    e.dof_pos[:, [0, 14, 15]] = torch.tensor([[1.8, -1.8, 37.], [1.9, -1.95, 0.], [2.2, 0., -37.]])
    cost = e.dog27_rewards.components(e)["joint_pos_limits"]
    torch.testing.assert_close(cost, torch.tensor([0., .25, .4]))


def test_wheel_tracking_uses_nezha_axles_and_fades_for_strafing(course):
    e = course
    # FL, FR, RL, RR use +Y axes. The trunk origin is offset from the
    # track midpoint, so a pure turn needs different left and right magnitudes.
    y = torch.tensor([.276896, -.301062, .276896, -.301062])
    e.commands[:, :3] = torch.tensor([[0., 0., 2.], [.55, 0., 0.], [-.55, 0., -1.]])
    e.dof_vel[:, e.wheel_indices] = (e.commands[:, 0:1] - y * e.commands[:, 2:3]) / .11
    torch.testing.assert_close(e.dog27_rewards.components(e)["wheel_roll_tracking"], torch.ones(3))
    e.dof_vel[:, 15] += 8.  # One wheel off by one std, averaged over four wheels.
    e.commands[:, 1] = torch.tensor([.125, -.125, .25])
    score = e.dog27_rewards.components(e)["wheel_roll_tracking"]
    torch.testing.assert_close(score, math.exp(-.25) * torch.tensor([.5, .5, 0.]))


def test_contact_norm_and_tilt_independently_relax_leg_motion(course):
    e = course
    e.dof_vel.fill_(1.)
    e.contact_forces.zero_()
    e.contact_forces[0, e.wheel_body_indices, 2] = 50.
    e.contact_forces[1, e.wheel_body_indices[:2], :2] = torch.tensor([.8, .8])
    e.contact_forces[2, e.wheel_body_indices, 2] = 1.  # strict threshold
    e.projected_gravity[0] = torch.tensor([0., .3, -math.sqrt(1. - .3**2)])
    terms = e.dog27_rewards.components(e)
    torch.testing.assert_close(terms["wheel_contact_bonus"], torch.tensor([1., .5, 0.]))
    expected = torch.tensor([.2, 1. - .8 * (.85 - .5) / .85, .2])
    torch.testing.assert_close(terms["leg_motion_penalty"], expected)


def test_failure_cost_is_signed_and_timeout_is_exempt(course):
    e = course
    e.stair_course.is_stair.zero_()
    e.high_platform_mask.zero_()
    e.commands[:, :3].zero_()
    e.base_lin_vel.zero_()
    e.reset_buf[:] = torch.tensor([True, True, False])
    e.time_out_buf[1] = True
    tick(e)
    terminal = torch.tensor([-4., 0., 0.])
    torch.testing.assert_close(e.episode_sums["dog27_is_terminated"], terminal)
    torch.testing.assert_close(e.rew_buf, terminal + 2.9 * .02)


def test_uphill_uses_world_vertical_speed_and_rotated_outward_command(course):
    e = course
    e.high_platform_mask.zero_()
    e.cfg.terrain.curriculum = True
    e.stair_course.direction[:] = torch.tensor([0., 1., -1.])
    e.stair_course.is_stair[:] = e.stair_course.direction != 0.
    # Body +x points along world +y. World position is negative in both axes
    # but relative displacement from the landing is exactly +y.
    e.base_quat[:] = torch.tensor([0., 0., math.sqrt(.5), math.sqrt(.5)])
    e.env_origins[:, :2] = torch.tensor([-3., -5.])
    e.root_states[:, :2] = torch.tensor([-3., -3.])
    e.root_states[:, 9] = 1.5
    e.commands[:, :3] = torch.tensor([.5, 0., 0.])
    tick(e, resample=True)
    torch.testing.assert_close(e.episode_sums["dog27_commanded_uphill_progress"], torch.tensor([0., .06, 0.]))
    torch.testing.assert_close(e.rew_buf[1] - e.rew_buf[0], torch.tensor(.06))

    e.stair_course.direction.fill_(1.)
    e.stair_course.is_stair.fill_(True)
    e.base_quat[:] = torch.tensor([0., 0., 0., 1.])
    e.commands[:, 1] = torch.tensor([.1, .11, -.6])
    e.root_states[:, 9] = -1.5
    progress = e.dog27_rewards.components(e)["commanded_uphill_progress"]
    torch.testing.assert_close(progress, torch.tensor([0., -1., 0.]))
    e.cfg.terrain.curriculum = False
    assert not e.dog27_rewards.components(e)["commanded_uphill_progress"].any()
    e.cfg.terrain.curriculum = True
    e.stair_course = None
    assert not e.dog27_rewards.components(e)["commanded_uphill_progress"].any()


def test_base_sampler_and_two_task_labels_on_every_tile(map_env, actual_config_module, monkeypatch):
    e = map_env
    base = counterpart(e, actual_config_module)
    # Leave the real mixed-course sampler selection intact.
    monkeypatch.setattr(type(e).__base__, "_init_buffers", lambda self: None)
    e._leg_body_indices = lambda part: torch.arange(4)
    prepare(e)
    e._init_buffers()
    assert e.legbot_commands is e.legbot_rewards is e.genesis_maneuver is None
    assert get_experiment("g12_v11").POLICY["critic_task_count"] == 2
    with pytest.raises(ValueError, match="Three task values"):
        e.get_critic_task_ids()
    ids = torch.arange(e.num_envs)
    with torch.random.fork_rng(devices=[]):
        for variant in (base, e):
            torch.manual_seed(33)
            variant._resample_commands(ids)
    torch.testing.assert_close(e.commands, base.commands, atol=0., rtol=0.)
    # base holds stair commands for the episode, platforms for 5 s and other commands for 10 s.
    e.episode_length_buf = torch.full((e.num_envs,), 250)
    torch.testing.assert_close(e._commands_due(), e.high_platform_mask)
    e.episode_length_buf.fill_(500)
    torch.testing.assert_close(e._commands_due(), ~e.stair_course.is_stair)
    expected = torch.tensor([0] * 17 + [1] * 4).repeat(e.cfg.terrain.num_rows)
    for command in ((0., 0., -1.), (0., .25, 0.), (.5, 0., 0.), (0., 0., 0.)):
        e.commands[:, :3] = torch.tensor(command)
        e._store_actions(e.actions)
        torch.testing.assert_close(e.get_reward_task_ids(), expected)
        torch.testing.assert_close(e.dog27_rewards.active, expected == 0)


@pytest.mark.parametrize("resample", [False, True])
def test_platform_changes_only_base_action_costs_even_at_command_change(mixed, actual_config_module, resample):
    baseline = counterpart(mixed, actual_config_module)
    baseline.cfg.rewards.platform_scales.update(action_rate=-.008, smoothness=-.008)
    base = make_course(baseline)
    v11 = make_dog27_course(mixed)
    assert v11.platform_scales == base.platform_scales
    commands = ((.6, 0., 0.), (0., 0., -.8), (0., .5, 0.), (0., 0., 0.))
    for step, command in enumerate(commands, 1):
        for e in (base, v11):
            e.commands[:, :3] = torch.tensor(command)
            e.commands[:, 4] = .53
            e.root_states[:, 2] = .53
            e.base_lin_vel[:, :2] = e.commands[:, :2]
            e.base_ang_vel[:, 2] = command[2]
            e.dof_pos[:, 0] = .2
            e.dof_vel[:, 3] = 1.2
            e.actions[:, 0] = .2
            e.last_actions[:, 0] = .05
            e.last_last_actions[:, 0] = -.1
            e.last_last_actions[:, 1] = .3
            e.contact_forces[2, e.trunk_body_index, 0] = 3.
            e.reset_buf = torch.full((3,), command == (0., 0., 0.))
            tick(e, resample=resample)
        # First difference is .15 on channel 0, second difference is .30 on channel 1.
        for name, delta in (("action_rate", .15), ("smoothness", .30)):
            expected = torch.tensor([0., 0., -.008 * delta**2 * v11.dt * step])
            torch.testing.assert_close(v11.episode_sums[name], expected, atol=1.e-10, rtol=1.e-5)
        assert not any(value[2] for name, value in v11.episode_sums.items() if name.startswith("dog27_"))
        # V11 appends smoothness after the existing base platform terms.
        torch.testing.assert_close(v11.rew_buf[2], base.rew_buf[2], atol=1.e-8, rtol=1.e-6)
        for name in (*base.platform_scales, "platform_positive_clip"):
            torch.testing.assert_close(v11.episode_sums[name][2], base.episode_sums[name][2], atol=1.e-8, rtol=1.e-6)
    # Dog27 grades the command seen by the policy, even at the switch.
    torch.testing.assert_close(v11.episode_sums["dog27_track_linear_velocity"], torch.tensor([.08, .08, 0.]))
    # The curriculum keeps base's independent tracking scale and resampling timing.
    torch.testing.assert_close(v11.dog27_rewards.tracking_sum[:2], base.episode_sums["tracking_lin_vel"][:2])


def test_speed_curriculum_uses_base_tracking_scale_on_both_ground_and_stairs(course):
    e = course
    e.max_episode_length = 10
    for _ in range(e.max_episode_length):
        tick(e)
    gate = e.dog27_rewards.tracking_sum
    torch.testing.assert_close(gate, torch.tensor([.6, .6, 0.]))
    torch.testing.assert_close(e.episode_sums["dog27_track_linear_velocity"], torch.tensor([.2, .2, 0.]))
    ids = torch.arange(3)
    for index in (0, 1):
        gate[index] = .47
        e.update_command_curriculum(ids)
        assert e.command_ranges["lin_vel_x"] == [-2., 2.]
        gate[index] = .6
    e.update_command_curriculum(ids)
    assert e.command_ranges["lin_vel_x"] == pytest.approx([-2.2, 2.2])
    e.dog27_rewards.reset(ids[:1])
    torch.testing.assert_close(gate, torch.tensor([0., .6, 0.]))


def test_motion_diagnostics_count_stairs_but_not_platforms(course):
    e = course
    e.commands[:, :3] = torch.tensor([[0., 0., -1.], [.2, -.4, .1], [0., 0., 1.]])
    e.base_ang_vel[:, 0] = torch.tensor([.3, .6, 4.])
    e.base_ang_vel[:, 2] = -.8
    e.base_lin_vel[:, :2] = torch.tensor([.4, -.3])
    tick(e, resample=True)
    assert e.pop_rollout_metrics() == pytest.approx({
        "Dog27/turn_fraction": .5, "Dog27/lateral_fraction": .5,
        "Dog27/turn_ang_vel_xy_rms": .3, "Dog27/lateral_ang_vel_xy_rms": .6,
        "Dog27/turn_yaw_mae": .2, "Dog27/turn_xy_speed": .5, "Dog27/lateral_mae": .1,
    })
    assert e.pop_rollout_metrics() == {}
