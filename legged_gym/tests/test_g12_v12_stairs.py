"""Compare v12 against v9 on the same wheel contacts and body motion."""

import numpy as np
import pytest
import torch

from legged_gym.terrains.w1w2_stair_course import StairCourse
from test_g12_v11_dog27 import actual_config_module, counterpart, env, make_dog27_course, mixed, robot, tick


pytestmark = pytest.mark.parametrize("mixed", ["g12_v12", "g12_v13"], indirect=True)


def stair_scene(e, direction):
    e = make_dog27_course(e)
    e.cfg.terrain.border_size = 0.
    e.terrain.tile_types = np.array([["gravel", direction, "platform_block"]])
    e.terrain.stair_heights = np.full((1, 3), .10)
    e.terrain_types = torch.arange(3)
    e.terrain_levels = torch.zeros(3, dtype=torch.long)
    e.stair_course = StairCourse(e)
    e.num_bodies = e.contact_forces.shape[1]
    e.rigid_body_states = torch.zeros(3, e.num_bodies, 13)
    # First tread is 10 cm above/below the landing and starts 1.30 m from its centre.
    sign = 1 if direction == "stairs_up" else -1
    e.height_samples = torch.full((32, 32), sign * 20, dtype=torch.int16)
    e.rigid_body_states[:, :, 0] = e.root_states[:, 0] = 1.45
    e.rigid_body_states[:, :, 2] = .11 + sign * .10
    e.root_states[:, 2] = .53 + sign * .10
    e.root_states[:, 9] = sign * .2
    e.commands[:, :3] = torch.tensor([.5, 0., 0.])
    e.base_lin_vel.zero_()
    return e


@pytest.mark.parametrize("direction", ["stairs_up", "stairs_down"])
def test_only_new_landings_and_stalls_change_v9_returns(mixed, actual_config_module, direction):
    v9 = stair_scene(counterpart(mixed, actual_config_module, "g12_v9"), direction)
    v12 = stair_scene(mixed, direction)
    stairs = torch.tensor([0., 1., 0.])
    # Only one wheel lands, repeats contact, then the other three catch up.
    # Once stalled, half the requested speed is enough to clear the penalty.
    for wheels, moving_time, vx, change in (
        (1, .1, 0., .0625), (1, .2, 0., 0.), (4, .3, 0., .1875),
        (4, 1.2, 0., -.125 * v12.dt), (4, 1.3, .25, 0.),
    ):
        for e in (v9, v12):
            e.contact_forces.zero_()
            e.contact_forces[:, e.wheel_body_indices[:wheels], 2] = 10.
            e.base_lin_vel[:, 0] = vx
            e.stair_course.moving_time.fill_(moving_time)
            e.stair_course.update()
            tick(e)
        torch.testing.assert_close(v12.rew_buf - v9.rew_buf, stairs * change, atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(v12.dog27_rewards.tracking_sum, v9.dog27_rewards.tracking_sum)

    sums = v12.episode_sums
    torch.testing.assert_close(sums["dog27_supported_stair_progress"], stairs * .25)
    torch.testing.assert_close(sums["dog27_stair_stall"], stairs * (-.125 * v12.dt))
    uphill = 5 * 3. * .2 * v12.dt if direction == "stairs_up" else 0.
    torch.testing.assert_close(sums["dog27_commanded_uphill_progress"], stairs * uphill)
    assert set(sums) - set(v9.episode_sums) == {"dog27_supported_stair_progress", "dog27_stair_stall"}
    for name, value in v9.episode_sums.items():
        torch.testing.assert_close(sums[name], value)


def test_v12_plane_replay_has_no_stair_terms(mixed):
    e = make_dog27_course(mixed)
    e.stair_course = None
    tick(e)
    for name in ("supported_stair_progress", "stair_stall", "commanded_uphill_progress"):
        assert not e.episode_sums["dog27_" + name].any()
