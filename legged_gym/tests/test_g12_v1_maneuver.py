"""Exercise maneuver touchdown, relief and terrain selection without Isaac Gym."""
from types import SimpleNamespace

import pytest
import torch

from legged_gym.terrains.w1w2_stair_course import StairCourse
from test_cts_experiments import actual_config_module
from test_g12_v2_course import ARCHIVED_V2, MANEUVER_V1, mixed, mixed_map_builder
from test_platform_rewards import robot
from test_w1w2_training import env


pytestmark = pytest.mark.parametrize("mixed", [MANEUVER_V1, ARCHIVED_V2], indirect=True)
STEP_REWARD = {MANEUVER_V1: .15, ARCHIVED_V2: .04}
SWING_CONTACT_SCALE = {MANEUVER_V1: .20, ARCHIVED_V2: .25}


@pytest.fixture
def course(mixed):
    e = mixed
    e.cfg.terrain.mesh_type = "plane"
    e.commands[:, :3] = torch.tensor([[0., 0., 1.], [0., -.5, 0.], [0., 0., -1.]])
    e.actions = torch.zeros(3, 16)
    e.high_platform_mask.zero_()
    e.base_lin_vel = torch.zeros(3, 3)
    e.base_lin_vel[1, 1] = -.5
    e.base_ang_vel = torch.zeros(3, 3)
    e.base_ang_vel[:, 2] = torch.tensor([1., 0., -.5])
    e.wheel_body_indices = torch.arange(4)
    e.contact_forces = torch.zeros(3, 4, 3)
    e.contact_forces[:, :, 2] = 50.
    e.last_contacts = torch.zeros(3, 4, dtype=torch.bool)
    e.feet_pos = torch.zeros(3, 4, 3)
    e.feet_pos[:, :, 2] = .11
    e.reset_buf = torch.zeros(3, dtype=torch.bool)
    e.rew_buf = torch.zeros(3)
    terms = ("maneuver_step", "wheel_contact_loss", "maneuver_ang_vel_xy", "maneuver_orientation")
    if e.experiment_key == ARCHIVED_V2:
        terms += ("maneuver_foot_height", "maneuver_contact_timing")
    e.reward_scales = {key: getattr(e.cfg.rewards.scales, key) for key in terms}
    e.platform_scales = {"tracking_lin_vel": 3. * e.dt}
    e._prepare_reward_function()
    return e


def tick(e, *, resample=False):
    e._store_actions(e.actions)
    if resample:
        e.commands.zero_()
    e.compute_reward()


def swing(e, n=6, wheel=0, height=.03):
    e.contact_forces[:, wheel, 2] = 0.
    e.feet_pos[:, wheel, 2] = .11 + height
    for _ in range(n):
        tick(e)


def land(e, wheel=0, shift=(.04, -.04, -.04)):
    e.contact_forces[:, wheel, 2] = 50.
    e.feet_pos[:, wheel, 2] = .11
    e.feet_pos[:, wheel, 1] += torch.tensor(shift)
    tick(e)


@pytest.mark.parametrize("wheel,shift", [(0, (.04, -.04, -.04)), (3, (-.04, -.04, .04))])
def test_direction_contact_confirmation_tracking_and_cooldown(course, wheel, shift):
    e = course
    tick(e)
    swing(e, wheel=wheel)
    assert e.maneuver_steps.relief.all()
    # The first airborne frame is filtered. Only the five qualified frames get relief.
    contact_cost = -.2 * SWING_CONTACT_SCALE[e.experiment_key] * 5 * e.dt
    torch.testing.assert_close(e.episode_sums["wheel_contact_loss"], torch.full((3,), contact_cost))
    land(e, wheel, shift)
    assert not e.maneuver_steps.score.any()
    tick(e, resample=True)
    # A full-speed turn, full-speed strafe and half-speed turn. Event scale is independent of dt.
    expected = STEP_REWARD[e.experiment_key] * torch.tensor([1., 1., .5])
    torch.testing.assert_close(e.rew_buf, expected)
    assert not e.maneuver_steps.relief.any()
    e.commands[:, :3] = torch.tensor([[0., 0., 1.], [0., -.5, 0.], [0., 0., -1.]])
    tick(e)
    swing(e, wheel=wheel)
    assert not e.maneuver_steps.relief.any()
    # A second swing during cooldown incurs the full contact cost.
    torch.testing.assert_close(e.episode_sums["wheel_contact_loss"], torch.full((3,), contact_cost - .02))
    land(e, wheel, shift)
    tick(e)
    torch.testing.assert_close(e.episode_sums["maneuver_step"], expected)


@pytest.mark.parametrize("frames,clearance", [(5, .02), (12, .05)])
def test_inclusive_bounds_and_body_frame_on_native_map(course, frames, clearance):
    e = course
    # A 90 degree yaw maps the robot's left side to world -X.
    e.base_quat[:, 2:] = 2 ** -.5
    e.feet_pos[:, :, 0] = e.root_states[:, None, 0] = 145.
    e.stair_course = SimpleNamespace(is_stair=torch.zeros(3, dtype=torch.bool), relief=torch.zeros(3),
                                     wheel_clearance=torch.zeros(3, 4))
    tick(e)
    e.stair_course.wheel_clearance[:, 0] = clearance
    swing(e, n=frames, height=clearance)
    e.stair_course.wheel_clearance.zero_()
    e.feet_pos[:, 0, 0] += torch.tensor([-.02, .02, .02])
    land(e, shift=(0., 0., 0.))
    tick(e)
    expected = STEP_REWARD[e.experiment_key] * torch.tensor([1., 1., .5])
    torch.testing.assert_close(e.episode_sums["maneuver_step"], expected)


def test_identical_strafing_step_gets_ordinary_stair_cost_and_slope_maneuver_rewards(course, mixed_map_builder):
    e = course
    e.cfg, e.terrain, _ = mixed_map_builder(e.experiment_key)
    # A smooth slope, ascending stairs, and a rough slope at nonzero grade.
    e.terrain_types = torch.tensor([0, 2, 1])
    e.terrain_levels = torch.full((3,), 4)
    e.root_states[:, :2] = torch.as_tensor(e.terrain.env_origins[4, [0, 2, 1], :2])
    e.feet_pos[:, :, :2] = e.root_states[:, None, :2]
    e.stair_course = StairCourse(e)
    e.stair_course.wheel_clearance = torch.zeros(3, 4)
    e.commands[:, :3] = torch.tensor([0., .5, 0.])
    e.base_lin_vel[:, 1] = .5
    e.base_ang_vel[:, 0] = .4
    e.projected_gravity[:, 0] = .2
    tick(e)
    assert e.maneuver_command.all()
    assert e.maneuver_active.tolist() == [True, False, True]
    e.stair_course.wheel_clearance[:, 0] = .03
    swing(e)
    assert e.maneuver_steps.relief.tolist() == [True, False, True]
    e.stair_course.wheel_clearance.zero_()
    land(e, shift=(.04, .04, .04))
    tick(e)
    sums = e.episode_sums
    expected = STEP_REWARD[e.experiment_key] * torch.tensor([1., 0., 1.])
    torch.testing.assert_close(sums["maneuver_step"], expected)
    scale = SWING_CONTACT_SCALE[e.experiment_key]
    torch.testing.assert_close(sums["wheel_contact_loss"], -.02 * torch.tensor([scale, 1., scale]))
    for name in ("maneuver_orientation", "maneuver_ang_vel_xy"):
        assert sums[name][0] < 0 and sums[name][1] == 0 and sums[name][2] < 0
    if e.experiment_key == ARCHIVED_V2:
        assert sums["maneuver_foot_height"][0] > 0 and sums["maneuver_foot_height"][2] > 0
        assert sums["maneuver_foot_height"][1] == sums["maneuver_contact_timing"][1] == 0


def test_no_bonus_or_relief_on_stairs_platform_or_forward_commands(course):
    e = course
    e.high_platform_mask[0] = True
    e.stair_course = SimpleNamespace(is_stair=torch.tensor([False, True, False]), relief=torch.zeros(3))
    e.commands[2, :3] = torch.tensor([.5, 0., 0.])
    e.base_ang_vel[:, 0] = .4
    e.projected_gravity[:, 0] = .2
    tick(e)
    swing(e)
    assert not e.maneuver_steps.relief.any()
    assert not e.maneuver_active.any()
    land(e)
    tick(e)
    for key in e.episode_sums:
        if key.startswith("maneuver_"):
            assert not e.episode_sums[key].any()
    torch.testing.assert_close(e.episode_sums["wheel_contact_loss"], torch.tensor([0., -.02, -.02]))


@pytest.mark.parametrize("invalid", [
    "already_airborne", "second_wheel", "overlong", "too_short", "too_low", "too_high",
    "no_shift", "wrong_direction", "no_progress", "reversed", "stop", "reset", "contact_flicker",
    "height_drop_only", "unstable",
])
def test_invalid_swing_never_pays(course, invalid):
    e = course
    if invalid != "already_airborne":
        tick(e)
    if invalid == "second_wheel":
        e.contact_forces[:, 1, 2] = 0.
    if invalid == "no_progress":
        e.base_ang_vel.zero_()
        e.base_lin_vel.zero_()
    if invalid == "height_drop_only":
        # The ground drops under the wheel. The wheel did not actually lift.
        e.stair_course = SimpleNamespace(is_stair=torch.zeros(3, dtype=torch.bool), relief=torch.zeros(3),
                                         wheel_clearance=torch.full((3, 4), .03))
    if invalid == "unstable":
        e.projected_gravity[:, 2] = -.8
    height = {"too_low": .01, "too_high": .07, "height_drop_only": 0.}.get(invalid, .03)
    n = {"overlong": 13, "too_short": 4}.get(invalid, 6)
    swing(e, n=n, height=height)
    if invalid in ("second_wheel", "already_airborne", "overlong", "too_low", "too_high",
                   "height_drop_only", "unstable"):
        assert not e.maneuver_steps.relief.any()
    if invalid in ("too_low", "too_high", "height_drop_only", "unstable"):
        torch.testing.assert_close(e.episode_sums["wheel_contact_loss"], torch.full((3,), -.02))
    if invalid == "second_wheel":
        torch.testing.assert_close(e.episode_sums["wheel_contact_loss"], torch.full((3,), -.04))
        e.contact_forces[:, 1, 2] = 50.
        swing(e)
    if invalid == "reversed":
        e.commands.neg_()
    if invalid == "stop":
        e.commands.zero_()
    if invalid == "reset":
        e.reset_buf.fill_(True)
    shift = {"no_shift": (0., 0., 0.), "wrong_direction": (-.04, .04, .04)}.get(invalid, (.04, -.04, -.04))
    land(e, shift=shift)
    if invalid == "contact_flicker":
        swing(e, n=1)
    tick(e)
    assert not e.episode_sums["maneuver_step"].any()


def test_partial_reset_after_inference_separates_environments(course):
    e = course
    with torch.inference_mode():
        tick(e)
        swing(e)
        land(e)
    episode = {}
    e.maneuver_steps.reset(torch.tensor([0, 1]), episode)
    assert episode["turn_in_place_fraction"] == episode["lateral_fraction"] == .5
    assert not e.maneuver_steps.counts[:2].any()
    with torch.inference_mode():
        tick(e)
    expected = STEP_REWARD[e.experiment_key] * torch.tensor([0., 0., .5])
    torch.testing.assert_close(e.episode_sums["maneuver_step"], expected)


def test_ordinary_contact_cost_uses_command_at_action_time(course):
    e = course
    tick(e)
    swing(e, n=5)
    tick(e, resample=True)
    expected = torch.full((3,), -.02 * SWING_CONTACT_SCALE[e.experiment_key])
    torch.testing.assert_close(e.episode_sums["wheel_contact_loss"], expected)
    tick(e)
    assert not e.maneuver_steps.relief.any()
    torch.testing.assert_close(e.episode_sums["wheel_contact_loss"], expected)
