"""Replay CPU trajectories using the archived v2 four-beat gait and touchdown rewards."""
import math
from types import SimpleNamespace

import pytest
import torch

from legged_gym.terrains.maneuver_gait import ManeuverGait
from test_g12_v1_maneuver import actual_config_module, course, env, mixed, robot, tick
from test_g12_v2_course import ARCHIVED_V2


pytestmark = pytest.mark.parametrize("mixed", [ARCHIVED_V2], indirect=True)
HEIGHT = "maneuver_foot_height"
TIMING = "maneuver_contact_timing"


def beat(e, wheel, *, height=.035, shift=.032, flat=False):
    # The fixture executes a left turn, right strafe and half-speed right turn.
    sign = 1 if wheel in (0, 1) else -1
    direction = torch.tensor([sign, -1, -sign])
    e.contact_forces[:, wheel, 2] = 0.
    for frame in range(8):
        h = height if flat else height * math.sin(math.pi * (frame + .5) / 8)
        e.feet_pos[:, wheel, 2] = .11 + h
        e.feet_pos[:, wheel, 1] += direction * (shift / 8)
        tick(e)
    e.contact_forces[:, wheel, 2] = 50.
    e.feet_pos[:, wheel, 2] = .11
    tick(e)
    tick(e)


@pytest.mark.parametrize("step,scale", [(0, .5), (12000, .75), (24000, 1.), (240000, 1.)])
def test_gait_rates_and_touchdown_units_through_a_complete_stride(course, step, scale):
    e = course
    e.common_step_counter = step
    tick(e)
    for wheel in (0, 3, 1, 2, 0):
        beat(e, wheel)
    # At 50 Hz one beat consists of eight swing frames and two planted frames.
    # Compute the expected sums directly from physical inputs, including the fifth
    # beat after clock wrap. The v1 touchdown event is independent of the ramp.
    gain = torch.tensor([1., 1., .5])
    lift = [.035 * math.sin(math.pi * (i + .5) / 8) for i in range(8)]
    weight = [min(h / .02, 1.) for h in lift]
    timing = sum(w * min(.004 * (i + 1) / .02, 1.) for i, w in enumerate(weight))
    sums = e.episode_sums
    torch.testing.assert_close(sums[HEIGHT], 5 * .12 * .02 * scale * sum(weight) * gain)
    torch.testing.assert_close(sums[TIMING], 5 * .08 * .02 * scale * timing * gain)
    torch.testing.assert_close(sums["maneuver_step"], 5 * .04 * gain)
    assert not e.maneuver_steps.gait.height_score.any()
    assert not e.maneuver_steps.gait.timing_score.any()


def test_clock_anchors_to_any_first_leg_and_rewards_only_the_scheduled_contact(course):
    e = course
    tick(e)
    beat(e, 1)  # FR is free to start. RL is due next.
    sums = e.episode_sums
    first_height, first_timing = sums[HEIGHT].clone(), sums[TIMING].clone()
    assert (first_timing > 0).all()
    beat(e, 3)  # RR is out of phase. Its lift still follows the correct arc.
    torch.testing.assert_close(sums[TIMING], first_timing)
    torch.testing.assert_close(sums[HEIGHT], 2 * first_height)
    beat(e, 0, flat=True)  # FL is on time but follows a rectangular height trace.
    assert (sums[TIMING] > first_timing).all()
    assert (sums[HEIGHT] < 3 * first_height).all()


@pytest.mark.parametrize("case", [
    "stationary", "no_tracking", "reverse_speed", "wrong_shift", "ground_drop",
    "two_airborne", "unstable", "reset", "straight", "stop", "stairs", "platform",
])
def test_ineligible_traces_do_not_earn_gait_rewards(course, case):
    e = course
    if case == "stairs":
        e.stair_course = SimpleNamespace(is_stair=torch.ones(3, dtype=torch.bool), relief=torch.zeros(3))
    if case == "platform":
        e.high_platform_mask.fill_(True)
    if case in ("straight", "stop"):
        e.commands[:, :3] = torch.tensor([.6 if case == "straight" else 0., 0., 0.])
    tick(e)
    if case == "stationary":
        for _ in range(50):
            tick(e)
    else:
        if case in ("no_tracking", "reverse_speed"):
            factor = 0. if case == "no_tracking" else -1.
            e.base_lin_vel.mul_(factor)
            e.base_ang_vel.mul_(factor)
        if case == "two_airborne":
            e.contact_forces[:, 1, 2] = 0.
        if case == "ground_drop":
            e.stair_course = SimpleNamespace(is_stair=torch.zeros(3, dtype=torch.bool), relief=torch.zeros(3),
                                             wheel_clearance=torch.full((3, 4), .035))
        if case == "unstable":
            e.projected_gravity[:, 2] = -.75
        if case == "reset":
            e.reset_buf.fill_(True)
        beat(e, 0, height=0. if case == "ground_drop" else .035, shift=-.032 if case == "wrong_shift" else .032)
    for key in (HEIGHT, TIMING, "maneuver_step"):
        assert not e.episode_sums[key].any()


def test_contact_flicker_cannot_start_clock_and_slow_takeoff_is_backdated(course):
    e = course
    tick(e)
    e.contact_forces[:, 0, 2] = 0.
    tick(e)
    assert (e.maneuver_steps.gait.clock == -1).all()
    e.contact_forces[:, 0, 2] = 50.
    tick(e)
    e.contact_forces[:, 3, 2] = 0.
    e.feet_pos[:, 3, 2] += .002
    tick(e)
    assert (e.maneuver_steps.gait.clock == -1).all()
    e.feet_pos[:, 3, 2] += .018
    tick(e)
    assert (e.maneuver_steps.gait.clock == 11).all()  # RR starts at 10, now on its second frame.


def test_phase_uses_executed_command_and_clears_only_interrupted_environments(course):
    e = course
    gait = e.maneuver_steps.gait
    with torch.inference_mode():
        tick(e)
        e.contact_forces[:, 0, 2] = 0.
        e.feet_pos[:, 0, 2] += .02
        e.feet_pos[:, 0, 1] += torch.tensor([.02, -.02, -.02])
        tick(e, resample=True)
        assert (gait.timing_score > 0).all()
    e.maneuver_steps.reset(torch.tensor([1]), {})
    assert gait.clock.tolist() == [0, -1, 0]
    assert gait.height_score[1] == gait.timing_score[1] == 0.
    e.commands[:, :3] = torch.tensor([[0., 0., -1.], [0., -.5, 0.], [0., 0., -1.]])
    tick(e)
    assert gait.clock.tolist() == [-1, -1, 1]
    e.commands[2, :3] = torch.tensor([0., -.5, 0.])
    tick(e)
    assert (gait.clock == -1).all()
    assert not gait.height_score.any() and not gait.timing_score.any()


@pytest.mark.parametrize("field,value", [
    ("frequency_hz", 2.), ("swing_time_s", .08), ("height_m", .07), ("height_sigma_m", 0.),
    ("initial_scale", 1.2), ("ramp_steps", -1),
])
def test_invalid_gait_settings_are_rejected(course, field, value):
    course.cfg.rewards.maneuver_gait[field] = value
    with pytest.raises(ValueError, match="[Mm]aneuver gait"):
        ManeuverGait(course, course.maneuver_steps)
