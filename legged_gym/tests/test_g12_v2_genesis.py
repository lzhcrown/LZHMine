"""Full G12 routing, mixer and sensor checks without the native simulator."""

from copy import deepcopy
import math

import pytest
import torch

from experiments.registry import clone_config, get_experiment
from legged_gym.evaluation.geometry import wheel_geometry_from_cfg
from legged_gym.terrains.genesis_maneuver import _relative_base_position
from test_cts_runner import cpu_task_registry
from test_g12_v1_maneuver import tick
from test_g12_v2_course import GENESIS_V2, course_experiment
from test_g12_v8_tasks import actual_config_module, env, make_course, mixed, robot


pytestmark = pytest.mark.parametrize("mixed", [GENESIS_V2], indirect=True)


@pytest.fixture
def course(mixed):
    return make_course(mixed)


def reserve(e, axis, speed, ids=None):
    """Force the real dedicated sampler to emit the requested pure command."""
    ids = torch.arange(e.num_envs) if ids is None else ids
    name, draw = ("ang_vel_yaw", .20) if axis == 2 else ("lin_vel_y", .28)
    e.command_ranges[name] = [speed, speed]
    e._sample_maneuver_commands(ids, torch.full((len(ids),), draw), e._maneuver_terrain_mask(ids))


def test_v7_and_v2_use_identical_ordinary_and_platform_rewards(mixed, actual_config_module):
    baseline = deepcopy(mixed)
    baseline.experiment_key = "g12_v7"
    baseline.cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    get_experiment("g12_v7").configure_environment(baseline.cfg)
    before_rng = torch.random.get_rng_state()
    v2, v7 = make_course(mixed), make_course(baseline)
    assert v2.reward_scales == v7.reward_scales
    assert v2.platform_scales == v7.platform_scales
    assert len(v2.maneuver_scales) == 25
    assert not set(v2.maneuver_scales) & {"maneuver_step", "termination", "action_rate", "wheel_contact_loss"}
    assert not any(k.startswith("maneuver_") for k in v2.reward_names)
    assert course_experiment(GENESIS_V2).POLICY == get_experiment("g12_v8").POLICY
    # Slot 0 changes tasks, slot 1 is a stair and slot 2 is a platform.
    ids = torch.arange(v2.num_envs)
    for i, (cmd, task) in enumerate([
        ((.5, 0., .2), 0), ((0., .1, 0.), 2), ((0., .1, 0.), 0),
        ((.11, 0., .2), 0), ((0., 0., -.2), 2), ((0., 0., -.2), 0),
        ((0., .2, .4), 0), ((0., 0., 0.), 0),
    ]):
        snapshots = {k: v.clone() for k, v in v2.episode_sums.items()}
        for e in (v2, v7):
            e.commands[:, :3] = torch.tensor(cmd)
            if task:
                axis = 2 if cmd[2] else 1
                reserve(e, axis, cmd[axis])
            else:
                # Ordinary draws can reproduce a previously reserved command exactly.
                e._sample_maneuver_commands(ids, torch.full((3,), .7), e._maneuver_terrain_mask(ids))
            assert e.get_critic_task_ids().tolist() == [task, 0, 1]
            e.root_states[:, 7:9] = e.base_lin_vel[:, :2] = e.commands[:, :2]
            e.base_ang_vel[:, 2] = cmd[2]
            e.base_lin_vel[:, 2] = .15
            e.actions[:, ::4] = .1 * i
            e.dof_vel[:, 3] = -1.
            e.contact_forces[:, e.wheel_body_indices[1], 2] = 0. if i in (1, 2, 3) else 50.
            e.stair_course.progress_reward[1] = .3
            e.contact_forces[2, e.trunk_body_index, 0] = 2.
            e.reset_buf[:] = i == 4
            tick(e, resample=True)
        ordinary = slice(1, None) if task else slice(None)
        torch.testing.assert_close(v2.rew_buf[ordinary], v7.rew_buf[ordinary], atol=0., rtol=0.)
        for key, values in v2.episode_sums.items():
            if key.startswith("genesis_"):
                torch.testing.assert_close(values[ordinary], snapshots[key][ordinary], atol=0., rtol=0.)
            else:
                torch.testing.assert_close(values[1:], v7.episode_sums[key][1:], atol=0., rtol=0.)
                if task:
                    assert values[0] == snapshots[key][0], key
        if task:
            torch.testing.assert_close(v2.rew_buf[0],
                                       (v2.episode_sums["genesis_total"] - snapshots["genesis_total"])[0])
        torch.testing.assert_close(v2.genesis_maneuver.tracking_sum[:2], v7.episode_sums["tracking_lin_vel"][:2])
    assert torch.equal(torch.random.get_rng_state(), before_rng)


def test_command_promotion_uses_v8_signal_but_logs_only_earned_rewards(course):
    e = course
    e.num_envs = 3
    e.max_episode_length = 100
    e.command_ranges["lin_vel_x"] = [-.5, .5]
    e.cfg.commands.max_curriculum = 2.
    e.genesis_maneuver.tracking_sum.fill_(e.reward_scales["tracking_lin_vel"] * 100)
    e.genesis_maneuver.tracking_sum[2] = 0.
    sums = e.episode_sums
    e.update_command_curriculum(torch.arange(3))
    assert e.episode_sums is sums
    assert not sums["tracking_lin_vel"].any()
    assert e.command_ranges["lin_vel_x"] == pytest.approx([-.7, .7])


def restore_normalized(cfg):
    """Rebuild the previous v8_genesis_nezha snapshot for replay checks."""
    del cfg.commands.maneuver_reserved_only
    params = cfg.rewards.genesis_maneuver
    for key in ("output_scale", "survival_bonus", "gait_height_sigma", "gait_contact_sigma",
                "gait_same_sigma", "gait_anti_sigma", "obstacle_thr", "obstacle_kappa", "stumble_sigma"):
        del params[key]
    params.update(adapter="nezha", reward_rate=6.5, termination_rate=-.5, tracking_xy_sigma=.25,
                  symmetry_sigma=.25, gait_lift_amp=.04, gait_height_sigma_m=.015)


def restore_reference(cfg):
    # Parameters saved in the unscaled v8_genesis_maneuver snapshots.
    del cfg.commands.maneuver_reserved_only
    params = cfg.rewards.genesis_maneuver
    cfg.rewards.genesis_maneuver = dict(
        **{k: params[k] for k in ("source_revision", "layers", "mix_weights", "middle_weights")},
        tracking_linx_sigma=.2, tracking_liny_sigma=.1, tracking_ang_sigma=.6,
        upright_sigma=.25, tracking_leg_length_sigma=.1, symmetry_sigma=1.,
        stance_width=.4, stance_length=.4, stance_sigma=.1,
        target_contact_time=.25, target_air_time=.25,
        gait_freq=1.5, gait_lift_amp=.05, gait_height_sigma=.25, gait_contact_sigma=.5,
        gait_same_sigma=.15, gait_anti_sigma=.15, obstacle_thr=.04, obstacle_kappa=.02,
        lin_vel_z_sigma=.2, ang_vel_xy_sigma=.5, collision_sigma=10., dof_acc_sigma=5.,
        dof_force_sigma=20., expected_contact_num=2, stumble_sigma=4., gravity_gate_ceil=.7,
        # Preserve the upstream leg-length proxy indices, including its non-thigh channels.
        leg_target_indices=[1, 4, 7, 10], leg_length_range=[0., 1.], resampling_time_s=3.,
        base_range=.8, episode_length_s=20.,
    )


@pytest.fixture
def reference(mixed):
    restore_reference(mixed.cfg)
    return make_course(mixed)


@pytest.mark.parametrize("first,progress,air,style", [
    (True, 0., .20, .85), (False, .19, 0., 0.), (False, .20, .10, .42),
    (False, .499, .10, .42), (False, .50, .20, .85),
])
def test_genesis_episode_progress_schedule(reference, first, progress, air, style):
    g = reference.genesis_maneuver
    g.progress.fill_(progress)
    g.first_step = first
    components = {key: torch.full((3,), float(key in g.cfg["middle_weights"])) for key in g.weights}
    score, layers = g.mix(components)
    torch.testing.assert_close(layers["task"], torch.full((3,), air))
    torch.testing.assert_close(layers["style"], torch.full((3,), style))
    expected = 3. * (air + .6 * (.5 + .5 * progress) * style) + .02
    torch.testing.assert_close(score, torch.full((3,), expected))


def test_group_caps_energy_sign_and_two_survival_terms(reference):
    g = reference.genesis_maneuver
    g.first_step = False
    g.progress.fill_(.6)
    vals = {key: torch.tensor([1., float(key == "survive"), 0.]) for key in g.weights}
    vals["joint_action_rate"][2] = 100.
    vals["wheel_action_rate"][2] = 50.
    score, parts = g.mix(vals)
    for layer in ("task", "style", "safety"):
        assert parts[layer][0] == 1.
    expected = [3 * (1. + .8 * (.6 + .8 - .3 * .1)) + .02, .08, .02 - 3 * .8 * .3 * 7.5]
    torch.testing.assert_close(score, torch.tensor(expected))
    # The actual environment must neither integrate a second time nor discard negative scores.
    reference.actions.fill_(10.)
    tick(reference)
    assert reference.rew_buf[0] < -10.
    assert reference.rew_buf[0] == reference.episode_sums["genesis_total"][0]


def test_motion_gate_contacts_and_exact_phase(reference):
    e, g = reference, reference.genesis_maneuver
    e.base_lin_vel[:, 1] = torch.tensor([.1, .1001, 0.])
    e.base_ang_vel[:, 2] = torch.tensor([.2, 0., -.2001])
    e.contact_forces[:, e.wheel_body_indices] = torch.tensor([
        [0., 0., 0.], [2., 0., 0.], [0., 0., 50.], [0., 0., 0.],
    ])
    forces, contact = g._advance(e)
    assert contact[0].tolist() == [False, True, True, False]
    torch.testing.assert_close(g.phase, torch.full((3,), 2 * math.pi * 1.5 * e.dt))
    torch.testing.assert_close(g.air_time, (~contact).float() * e.dt)
    torch.testing.assert_close(g.contact_time, contact.float() * e.dt)
    values = g.components(e, forces, contact)
    assert set(values) == set(g.weights)
    for key in ("sinusoid_contact_timing", "sinusoid_foot_height", "feet_air_time", "air_time_adjusted"):
        assert values[key][0] == 1.
    torch.testing.assert_close(values["sinusoid_contact_timing"], torch.tensor([1., .5, .5]))
    torch.testing.assert_close(values["feet_stumble"], torch.full((3,), math.exp(-1 / 16)))
    torch.testing.assert_close(values["anti_phase_diagonal"], torch.ones(3))
    e.obstacle_clearance_needed = torch.full((3,), .04)
    torch.testing.assert_close(g.components(e, forces, contact)["sinusoid_contact_timing"],
                               torch.tensor([1., .75, .75]))


def test_terrain_position_is_bilinear_and_does_not_mutate_simulator(reference):
    e = reference
    e.cfg.terrain.mesh_type = "trimesh"
    e.cfg.terrain.border_size, e.cfg.terrain.horizontal_scale, e.cfg.terrain.vertical_scale = 1., .5, .01
    e.height_samples = torch.tensor([[0, 10], [20, 30]])
    e.root_states[:, :3] = torch.tensor([-.75, -.875, .8])
    previous = e.root_states.clone()
    pos = _relative_base_position(e)
    torch.testing.assert_close(pos[:, 2], torch.full((3,), .675))
    assert torch.equal(e.root_states, previous)


def test_private_targets_clock_and_partial_reset(reference):
    e, g = reference, reference.genesis_maneuver
    e.root_states[:, 7:9] = e.commands[:, :2]
    e.commands[:, 4] = .53
    commands = e.commands.clone()
    with torch.inference_mode():
        tick(e)
        initial = g.leg_targets.clone()
        assert g.progress.item() == pytest.approx(.4505)
        assert (initial >= 0.).all() and (initial <= 1.).all()
        for _ in range(g.period - 1):
            g._advance(e)
        assert torch.equal(g.leg_targets, initial)
        g._advance(e)
        assert not torch.equal(g.leg_targets, initial)
    assert torch.equal(e.commands, commands)
    snapshot = g.leg_targets.clone()
    episode = {}
    g.reset(torch.tensor([0, 2]), episode)
    assert not g.age[[0, 2]].any() and not g.phase[[0, 2]].any()
    assert not g.contact_time[[0, 2]].any() and not g.air_time[[0, 2]].any()
    assert not g.tracking_sum[[0, 2]].any()
    assert (g.leg_targets[1] == snapshot[1]).all()
    assert episode["lateral_fraction"] == .5


@pytest.mark.parametrize("key,expected", [
    (GENESIS_V2, [6.38, 5.4980483, 5.642]),
    ("g12_v8", [.11109169, .13, .122]),
])
def test_historical_stationary_vs_following_the_same_yaw_command(mixed, actual_config_module, key, expected):
    """Reference example in the README. All three samples use the same yaw command."""
    mixed.experiment_key = key
    mixed.cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    course_experiment(key).configure_environment(mixed.cfg)
    if key == GENESIS_V2:
        restore_reference(mixed.cfg)
    e = make_course(mixed)
    e.high_platform_mask.zero_()
    e.stair_course.is_stair.zero_()
    e.root_states[:, 2] = .53
    e.feet_pos[:] = torch.tensor(wheel_geometry_from_cfg(e.cfg)["center_offsets"]) + e.root_states[:, None, :3]
    e.default_dof_pos[:] = e.dof_pos[:] = torch.tensor([0., .8, -1.6, 0.] * 4)
    e.commands[:, :3] = torch.tensor([0., 0., .4])
    e.base_lin_vel.zero_()
    e.base_ang_vel[:, 2] = torch.tensor([0., .4, .4])
    e.contact_forces[2, e.wheel_body_indices[[0, 3]], 2] = 0.
    e.last_contacts[2, [0, 3]] = False
    g = e.genesis_maneuver
    if g is not None:
        g.age.fill_(601)
        g.leg_targets.fill_(.5)
        g.progress.fill_(.6)
        g.first_step = False
        g.phase.fill_(math.pi / 2 - 2 * math.pi * 1.5 * e.dt)
        g.contact_time.fill_(.1)
    tick(e)
    torch.testing.assert_close(e.rew_buf, torch.tensor(expected))


@pytest.fixture
def nezha(course):
    e = setup_nezha(course)
    reserve(e, 2, .4)
    return e


@pytest.fixture
def normalized(mixed):
    restore_normalized(mixed.cfg)
    return setup_nezha(make_course(mixed))


def setup_nezha(e):
    e.high_platform_mask.zero_()
    e.stair_course.is_stair.zero_()
    e.common_step_counter = 48000
    e.time_out_buf = torch.zeros_like(e.reset_buf)
    e.root_states[:, 2] = .53
    e.feet_pos[:] = torch.tensor(wheel_geometry_from_cfg(e.cfg)["center_offsets"]) + e.root_states[:, None, :3]
    e.feet_pos[:, :, 2] = .11
    e.default_dof_pos[:] = e.dof_pos[:] = torch.tensor([0., .8, -1.6, 0.] * 4)
    e.commands[:, :3] = torch.tensor([0., 0., .4])
    e.base_lin_vel.zero_()
    e.base_ang_vel[:, 2] = .4
    return e


def test_match_ordinary_and_platform_scale_with_stair_event(nezha):
    e = nezha
    e.high_platform_mask[2] = True
    e.stair_course.is_stair[1] = True
    e.commands[:, :3] = torch.tensor([.6, 0., 0.])
    e.base_ang_vel.zero_()
    tick(e)
    stopped = e.rew_buf.clone()
    e.base_lin_vel[:, 0] = .6
    e.stair_course.progress_reward[1] = .25 / e.dt
    tick(e)
    torch.testing.assert_close(e.rew_buf, torch.tensor([.13, .255, .09]))
    gain = 3 * e.dt * (1 - math.exp(-.6 ** 2 / .25))
    torch.testing.assert_close(e.rew_buf[[0, 2]] - stopped[[0, 2]], torch.full((2,), gain))
    e.stair_course.progress_reward.zero_()
    e.contact_forces[:, e.platform_hip_indices[0], 2] = 20.
    tick(e)
    torch.testing.assert_close(e.rew_buf, torch.tensor([.12, .12, .054]))


@pytest.mark.parametrize("progress", [0., .1999, .2, .4999, .5, 1.])
def test_archived_normalized_budget_and_stage_weights(normalized, progress):
    e, g = normalized, normalized.genesis_maneuver
    values = {key: torch.ones(3) for key in g.weights}
    for key in g.cfg["layers"]["energy"]:
        values[key] = torch.zeros(3)
    total, layers = g.mix(values, progress)
    torch.testing.assert_close(total, torch.full((3,), .13))
    values["tracking_ang_vel"][1] = 0.
    values["joint_action_rate"][2] = 1000.
    after, _ = g.mix(values, progress)
    assert after[0] > after[1] > after[2] == 0.
    for key in g.cfg["middle_weights"]:
        values[key].zero_()
    _, layers = g.mix(values, progress)
    style = 0. if progress < .2 else (.42 if progress < .5 else .85)
    k = .5 + .5 * progress
    expected = .13 * .6 * k / (1. + 1.4 * k) * .3 / (.3 + style)
    assert layers["style"][0].item() == pytest.approx(expected)
    e.common_step_counter = round(g.cfg["ramp_steps"] * progress)
    tick(e)
    assert g.progress.item() == pytest.approx(e.common_step_counter / g.cfg["ramp_steps"])


@pytest.mark.parametrize("step,style,air", [
    (0, .3, 0.), (9599, .3, 0.), (9600, .72, .1), (23999, .72, .1),
    (24000, 1., .2), (48000, 1., .2), (72000, 1., .2),
])
def test_raw_genesis_group_caps_survival_and_stage_boundaries(nezha, step, style, air):
    e, g = nezha, nezha.genesis_maneuver
    assert g.cfg["adapter"] == "nezha_raw"
    assert "reward_rate" not in g.cfg and "termination_rate" not in g.cfg
    e.common_step_counter = step
    tick(e)
    progress = min(step / 48000, 1.)
    assert g.progress.item() == pytest.approx(progress)
    # All-positive components, only the two survival contributions, and
    # only touchdown plus a large action change. Neither dt nor a floor applies.
    vals = {key: torch.tensor([float(key not in g.cfg["layers"]["energy"]),
                               float(key == "survive"), float(key == "feet_air_time")]) for key in g.weights}
    vals["joint_action_rate"][2] = 100.
    vals["wheel_action_rate"][2] = 50.
    total, parts = g.mix(vals, progress)
    k = .5 + .5 * progress
    expected = [3. * (1. + k * (.6 * style + .8)) + .02, .08, 3. * (air - .3 * k * 7.5)]
    torch.testing.assert_close(total, torch.tensor(expected))
    torch.testing.assert_close(sum(parts.values()), total)
    torch.testing.assert_close(parts["survival_bonus"], torch.tensor([.02, .02, 0.]))
    assert parts["energy"][2] < 0.


@pytest.mark.parametrize("axis,target", [(2, .4), (2, -.2), (1, .1), (1, -.5)])
def test_correct_motion_beats_stalling_and_reversing(nezha, axis, target):
    e = nezha
    reserve(e, axis, target)
    e.base_ang_vel.zero_()
    actual = torch.tensor([0., target, -target])
    if axis == 2:
        e.base_ang_vel[:, 2] = actual
    else:
        e.base_lin_vel[:, 1] = e.root_states[:, 8] = actual
    for step in (1, 12000, 28800, 48000):
        e.common_step_counter = step
        tick(e)
        assert e.get_critic_task_ids().tolist() == [2, 2, 2]
        # At 0.5 m/s the two lateral kernels already give exp(-25) at rest.
        # Neither this nor exp(-100) in reverse changes a float32 total.
        assert 7.22 >= e.rew_buf[1] > e.rew_buf[0] >= e.rew_buf[2] > .13
        if axis == 2 or abs(target) <= .1:
            assert e.rew_buf[0] > e.rew_buf[2]
    # Stationary and reverse motion cannot earn gait points, even with sensor changes.
    e.contact_forces[:, e.wheel_body_indices[[0, 3]], 2] = 0.
    e.feet_pos[:, [0, 3], 2] += .03
    e.stair_course.wheel_clearance[:, [0, 3]] = .03
    features = e.genesis_maneuver.components(e)
    assert set(features) == set(e.genesis_maneuver.weights)
    tracked_axis = features["tracking_ang_vel" if axis == 2 else "tracking_lin_y_vel"]
    assert tracked_axis[1] > tracked_axis[0] > tracked_axis[2]
    for key in (*e.genesis_maneuver.cfg["middle_weights"], "feet_contact"):
        assert not features[key][[0, 2]].any()


def test_sensor_frames_geometry_limits_and_no_wheel_angle_dependency(nezha):
    e, g = nezha, nezha.genesis_maneuver
    assert not hasattr(g, "leg_targets")
    assert g.stance[0, 0] - g.stance[2, 0] == pytest.approx(.862, abs=1e-4)
    assert g.stance[0, 1] - g.stance[1, 1] == pytest.approx(.578, abs=1e-4)
    torch.testing.assert_close(g.gait.radii, torch.full((4,), .11))
    e.base_quat[:, 2:] = 2 ** -.5
    e.root_states[:, :2] = torch.tensor([25., -17.])
    e.feet_pos[:, :, 0] = 25. - g.stance[:, 1]
    e.feet_pos[:, :, 1] = -17. + g.stance[:, 0]
    reserve(e, 1, .5)
    e.base_ang_vel.zero_()
    e.base_lin_vel[:, 1] = .5
    e.root_states[:, 7] = -.5
    e.dof_pos[1, 3::4] = 10000.
    e.base_height[2] += .05
    e.torques[2] = .35 * e.torque_limits
    e.dof_vel[2] = .25 * e.dof_vel_limits
    e._store_actions(e.actions)
    values = g.components(e)
    for key in ("feet_distance_xy_exp", "tracking_lin_xy_yaw_frame", "tracking_lin_y_vel"):
        torch.testing.assert_close(values[key], torch.ones(3))
    for key in ("tracking_leg_length", "dof_acc", "dof_force"):
        torch.testing.assert_close(values[key], torch.tensor([1., 1., math.exp(-1)]))
    for value in values.values():
        assert value[0] == value[1]


def test_rollout_tracks_errors_even_when_genesis_task_is_capped(nezha):
    e = nezha
    e.base_ang_vel[:, 2] = torch.tensor([.4, .8, 1.4])
    tick(e)
    # Ideal stance and zero action changes can hide a yaw overshoot in the total.
    assert e.rew_buf[0] == e.rew_buf[1] > e.rew_buf[2]
    torch.testing.assert_close(e.rew_buf[:2], torch.full((2,), 5.96))
    e.genesis_maneuver.reset(torch.tensor([0, 1]), {})
    reserve(e, 1, -.5)
    e.high_platform_mask[2] = True
    e.stair_course.is_stair[1] = True
    e.base_lin_vel[0, 1] = -.25
    e.base_ang_vel[:, :2] = torch.tensor([[.3, .4], [2., 1.], [1., 2.]])
    e.base_ang_vel[:, 2] = 0.
    tick(e, resample=True)
    assert e.pop_rollout_metrics() == pytest.approx({
        "Maneuver/turn_yaw_mae": 1.4 / 3, "Maneuver/lateral_mae": .25,
        "Maneuver/ang_vel_xy_rms": .25, "Maneuver/task_cap_fraction": .5,
    })
    assert e.pop_rollout_metrics() == {}
    reserve(e, 2, -.4, torch.tensor([0]))
    tick(e)
    metrics = e.pop_rollout_metrics()
    assert "Maneuver/lateral_mae" not in metrics
    assert metrics["Maneuver/turn_yaw_mae"] == pytest.approx(.4)


def test_raw_lateral_progress_on_a_banked_surface(nezha):
    e = nezha
    reserve(e, 1, .5)
    e.base_ang_vel.zero_()
    # Rotate a horizontal 0.5 m/s velocity into a body rolled by 30 degrees.
    a = math.pi / 6
    e.base_quat[:] = torch.tensor([math.sin(a / 2), 0., 0., math.cos(a / 2)])
    e.base_lin_vel[:] = torch.tensor([0., .5 * math.cos(a), -.5 * math.sin(a)])
    e.projected_gravity[:] = torch.tensor([0., -math.sin(a), -math.cos(a)])
    e._store_actions(e.actions)
    values = e.genesis_maneuver.components(e)
    torch.testing.assert_close(values["tracking_lin_y_vel"], torch.ones(3))
    torch.testing.assert_close(values["tracking_lin_xy_yaw_frame"], torch.ones(3))


def test_archived_floor_before_failure_cost_and_timeout_exemption(normalized):
    e = normalized
    e.actions.fill_(10.)
    e.reset_buf[1:] = True
    e.time_out_buf[2] = True
    tick(e)
    torch.testing.assert_close(e.rew_buf, torch.tensor([0., -.01, 0.]))
    torch.testing.assert_close(e.episode_sums["genesis_total"], e.rew_buf)
    assert not e.episode_sums["termination"].any()
    parts = [v for key, v in e.episode_sums.items() if key.startswith("genesis_") and key != "genesis_total"]
    torch.testing.assert_close(sum(parts), e.rew_buf)
    assert (e.episode_sums["genesis_energy_pen"] < 0).all()


def test_raw_energy_and_no_extra_failure_reward(nezha):
    e = nezha
    e.actions.fill_(10.)
    e.reset_buf[1:] = True
    e.time_out_buf[2] = True
    tick(e)
    # Each leg channel maps a 10-unit action to 5 reference units, each wheel to 10.
    energy = .05 * (12 * 5**2 + 4 * 10**2)
    expected = 3. * (1. + .6 * .2 + .8 - .3 * energy) + .02
    torch.testing.assert_close(e.rew_buf, torch.full((3,), expected))
    assert not e.episode_sums["termination"].any()
    parts = [v for key, v in e.episode_sums.items() if key.startswith("genesis_") and key != "genesis_total"]
    torch.testing.assert_close(sum(parts), e.rew_buf)
    torch.testing.assert_close(e.episode_sums["genesis_total"], e.rew_buf)
    assert (e.rew_buf < 0).all()


def test_raw_nezha_mirror_and_stance_across_all_wheels(nezha):
    e, g = nezha, nezha.genesis_maneuver
    e.dof_pos[:, 0] = .2
    e.dof_pos[:, 4] = torch.tensor([-.2, .2, -.2])
    e.dof_pos[2, 5] += .1
    e.feet_pos[:, :, 0] += .05
    e._store_actions(e.actions)
    parts = g.components(e)
    torch.testing.assert_close(parts["symmetry"], torch.exp(-torch.tensor([0., .16, .01])))
    torch.testing.assert_close(parts["feet_distance_xy_exp"], torch.full((3,), math.exp(-1)))
    assert g.gait.height_sigma == pytest.approx(.0125)


@pytest.mark.parametrize("target", [.4, -.4])
def test_real_diagonal_swing_and_confirmed_landing(nezha, target):
    e, g = nezha, nezha.genesis_maneuver
    reserve(e, 2, target)
    e.base_ang_vel[:, 2] = target
    tick(e)
    flat = e.rew_buf.clone()
    pair = [0, 3]
    direction = (g.stance[pair, 0] * target).sign()
    e.contact_forces[:2, e.wheel_body_indices[pair], 2] = 0.
    start = e.feet_pos[0, pair, 1].clone()
    # Rows: real swing, falling terrain edge without lift, all wheels down.
    for i in range(10):
        lift = .04 * math.sin(math.pi * (i + .5) / 10)
        e.feet_pos[:2, pair, 1] = start + .04 * (i + 1) / 10 * direction
        e.feet_pos[0, pair, 2] = .11 + lift
        e.stair_course.wheel_clearance[:2, pair] = lift
        tick(e)
        if i == 5:
            assert e.rew_buf[0] > flat[0] and e.rew_buf[0] > e.rew_buf[1]
            assert g.gait.clock[0] > 0 and g.gait.clock[1] < 0
    e.contact_forces[:, e.wheel_body_indices, 2] = 50.
    e.feet_pos[:, :, 2] = .11
    e.stair_course.wheel_clearance.zero_()
    tick(e)
    assert not g.gait.touchdowns.any()
    tick(e)
    assert g.gait.touchdowns.tolist() == [2, 0, 0]
    assert e.rew_buf[0] > e.rew_buf[1]
    tick(e)
    assert g.gait.touchdowns.tolist() == [2, 0, 0]
    assert e.rew_buf[0] == e.rew_buf[1]


def test_phase_contact_and_history_reset_independently(nezha):
    e, g = nezha, nezha.genesis_maneuver
    with torch.inference_mode():
        tick(e)
        e.contact_forces[:, e.wheel_body_indices[0], 2] = 0.
        e.feet_pos[:, 0, 2] += .02
        e.stair_course.wheel_clearance[:, 0] = .02
        tick(e)
        assert (g.gait.clock >= 0.).all()
        reserve(e, 2, -.4, torch.tensor([0]))
        e.commands[1, 2] = 0.
        tick(e)
        assert g.gait.frames[:, 0].tolist() == [0, 0, 2]
        assert (g.gait.clock[:2] < 0.).all()
    g.reset(torch.tensor([1, 2]), {})
    assert (g.gait.clock < 0.).all()
    assert not g.gait.frames.any() and not g.gait.pending.any()
    assert not g.counts[1:].any() and g.counts[0].sum() > 0


@pytest.mark.parametrize("axis,speed,expected", [
    (2, .4, (4.964265, 5.96, 6.318283)), (1, -.5, (4.37, 5.96, 6.318283)),
])
def test_mean_step_reward_over_one_diagonal_lift(nezha, axis, speed, expected):
    """Synthetic 13-frame check of the ordering reported in the experiment notes."""
    e = nezha
    reserve(e, axis, speed)
    e.base_ang_vel.zero_()
    actual = e.base_ang_vel if axis == 2 else e.base_lin_vel
    actual[1:, axis] = speed
    tick(e)
    trace = [e.rew_buf.clone()]
    pair = [0, 3]
    e.contact_forces[2, e.wheel_body_indices[pair], 2] = 0.
    start = e.feet_pos[2, pair, 1].clone()
    direction = (speed * (e.genesis_maneuver.stance[pair, 0] if axis == 2 else torch.ones(2))).sign()
    for i in range(10):
        lift = .04 * math.sin(math.pi * (i + .5) / 10)
        e.feet_pos[2, pair, 1] = start + .004 * (i + 1) * direction
        e.feet_pos[2, pair, 2] = .11 + lift
        e.stair_course.wheel_clearance[2, pair] = lift
        tick(e)
        trace.append(e.rew_buf.clone())
    e.contact_forces[2, e.wheel_body_indices[pair], 2] = 50.
    e.feet_pos[2, pair, 2] = .11
    e.stair_course.wheel_clearance.zero_()
    for _ in range(2):
        tick(e)
        trace.append(e.rew_buf.clone())
    mean = torch.stack(trace).mean(0)
    torch.testing.assert_close(mean, torch.tensor(expected), atol=2e-6, rtol=0.)
    torch.testing.assert_close(e.episode_sums["genesis_total"], torch.stack(trace).sum(0))
    episode = {}
    e.genesis_maneuver.reset(torch.tensor([2]), episode)
    assert episode["genesis_landings_per_active_s"].item() == pytest.approx(2 / (.02 * 13))


def test_invalid_swings_do_not_count_as_steps(nezha):
    e = nezha
    tick(e)
    # Flicker, excessive lift, no support. Re-establish support for two frames.
    e.contact_forces[:2, e.wheel_body_indices[0], 2] = 0.
    e.contact_forces[2, e.wheel_body_indices, 2] = 0.
    e.feet_pos[:, 0, 1] += .04
    e.feet_pos[:, 0, 2] += torch.tensor([.03, .08, .03])
    e.stair_course.wheel_clearance[:, 0] = torch.tensor([.03, .08, .03])
    for i in range(10):
        if i == 1:
            e.contact_forces[0, e.wheel_body_indices, 2] = 50.
        tick(e)
    e.contact_forces[:, e.wheel_body_indices, 2] = 50.
    tick(e)
    tick(e)
    assert not e.genesis_maneuver.gait.touchdowns.any()


def test_snapshot_replays_previous_three_head_mixer(mixed, cpu_task_registry):
    from test_cts_experiments import config_dict

    old = deepcopy(mixed.cfg)
    restore_reference(old)
    saved = config_dict(cpu_task_registry, old)
    cpu_task_registry.restore_environment_config(mixed.cfg, saved)
    assert "adapter" not in mixed.cfg.rewards.genesis_maneuver
    e = make_course(mixed)
    tick(e)
    assert e.rew_buf[0] > 1.
