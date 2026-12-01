"""Geometry and episode boundary regressions for the Nezha landed-stair course."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from legged_gym.terrains.w1w2 import configure_terrain, populate_terrain
from legged_gym.terrains.w1w2_stair_course import StairCourse


def test_native_map_distribution_heights_and_textures():
    cfg = SimpleNamespace()
    configure_terrain(cfg)
    sdk = Mock()
    sdk.SubTerrain.side_effect = lambda _, **kwargs: SimpleNamespace(
        **kwargs, height_field_raw=np.zeros((kwargs["width"], kwargs["length"]), dtype=np.int16))
    terrain = SimpleNamespace(cfg=cfg, length_per_env_pixels=80, width_per_env_pixels=80,
                              add_terrain_to_map=Mock())
    populate_terrain(terrain, sdk)
    assert terrain.column_types == (["smooth_slope", "rough_slope"] + ["stairs_up"] * 7
                                   + ["stairs_down"] * 6 + ["obstacles"] * 3 + ["gravel", "rubble"])
    np.testing.assert_array_equal(terrain.tile_types, np.tile(terrain.column_types, (11, 1)))
    heights = np.array([5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5, 25, 27.5, 30]) / 100
    np.testing.assert_allclose(terrain.stair_heights[:, 2], heights)
    risers = [c.kwargs["step_height"] for c in sdk.pyramid_stairs_terrain.call_args_list]
    np.testing.assert_allclose(risers, np.concatenate([np.tile(-heights, 7), np.tile(heights, 6)]), atol=2e-8)
    assert all(c.kwargs["step_width"] == .31 for c in sdk.pyramid_stairs_terrain.call_args_list)
    for call in terrain.add_terrain_to_map.call_args_list:
        tile, row, col = call.args
        if col >= 18:
            h = tile.height_field_raw
            assert h[15:65, 15:65].std() > 2
            assert h[15:65, 15:65].mean() == pytest.approx(-20, abs=2)
            assert np.all(h[:15] == 0) and np.all(h[:, 65:] == 0)


def test_per_wheel_landing_and_directional_progress():
    # Two native stair columns ascending and descending plus one ordinary tile.
    n = 3
    cfg = SimpleNamespace()
    configure_terrain(cfg)
    cfg.border_size = 0
    asset = SimpleNamespace(file="{LEGGED_GYM_ROOT_DIR}/resources/robots/urdf2.1/urdf/nezha3_description.urdf",
                            feet_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"])
    env = SimpleNamespace(num_envs=n, num_bodies=4, device="cpu", dt=.02,
                          max_episode_length_s=20, max_terrain_level=cfg.num_rows,
                          cfg=SimpleNamespace(terrain=cfg, asset=asset, init_state=SimpleNamespace(default_joint_angles={}),
                                              rewards=SimpleNamespace(reward_command_threshold=.1)),
                          terrain=SimpleNamespace(tile_types=np.tile(["stairs_up", "stairs_down", "gravel"], (cfg.num_rows, 1)),
                                                  stair_heights=np.tile(np.linspace(.05, .30, cfg.num_rows)[:, None], (1, 3))),
                          terrain_types=torch.arange(n), terrain_levels=torch.full((n,), 2),
                          env_origins=torch.tensor([[2., 1., 0.], [2., 4., 0.], [2., 7., 0.]]),
                          root_states=torch.zeros(n, 13), rigid_body_states=torch.zeros(n, 4, 13),
                          contact_forces=torch.zeros(n, 4, 3), wheel_body_indices=torch.arange(4),
                          projected_gravity=torch.tensor([[0., 0., -1.]]).repeat(n, 1),
                          base_ang_vel=torch.zeros(n, 3), base_lin_vel=torch.zeros(n, 3),
                          episode_length_buf=torch.full((n,), 801),
                          commands=torch.tensor([[.5, 0., 0., 0., .45]]).repeat(n, 1),
                          height_samples=torch.zeros(100, 100, dtype=torch.int16))
    course = StairCourse(env)
    assert course.risers == 9
    np.testing.assert_allclose(course.radii.numpy(), [.11] * 4)
    # First riser begins 1.30 m from the central landing. Put four wheels
    # on its real surface; initially only the front-left one supports load.
    env.root_states[:, :2] = env.env_origins[:, :2] + torch.tensor([1.45, 0.])
    env.rigid_body_states[:, :, :2] = env.root_states[:, None, :2]
    env.height_samples[:, :30] = 20
    env.height_samples[:, 30:60] = -20
    env.rigid_body_states[:, :, 2] = torch.tensor([.21, .01, .11])[:, None]
    env.root_states[:, 2] = torch.tensor([.55, .35, .45])
    env.contact_forces[:, 0, 2] = 10.
    course.update()
    torch.testing.assert_close(course.progress_reward * .5 * env.dt, torch.tensor([.125, .125, 0.]))
    assert not course.best.any()
    course.update()
    assert not course.progress_reward.any()  # repeated contact
    env.contact_forces[:, :, 2] = 10.
    course.update()
    torch.testing.assert_close(course.progress_reward * .5 * env.dt, torch.tensor([.375, .375, 0.]))
    torch.testing.assert_close(course.best, torch.tensor([1., 1., 0.]))
    course.moving_time[:] = 1.2
    torch.testing.assert_close(course.stall_penalty(), torch.tensor([.5, .5, 0.]))
    # Grade practiced completion vs. partial support and failure.
    course.requested_distance[:] = 2.
    course.best[:] = torch.tensor([6., 1., 0.])
    ids = torch.arange(n)
    next_levels = course.stair_levels(ids, torch.tensor([False, False, True]))
    assert next_levels.tolist() == [3, 2, 1]
    env.terrain_levels[:] = next_levels
    course.reset(ids)
    assert not course.best.any() and not course.wheel_best.any()
    torch.testing.assert_close(course.height, torch.tensor([.125, .10, .075]))

    # Eight risers hold level 9. A full flight promotes to 10 and stays there on repeat.
    ids = torch.tensor([0, 1])
    env.terrain_levels[ids] = 9
    course.reset(ids)
    course.requested_distance[ids] = 2.
    course.best[ids] = torch.tensor([8., 9.])
    failed = torch.zeros(2, dtype=torch.bool)
    env.terrain_levels[ids] = course.stair_levels(ids, failed)
    assert env.terrain_levels[ids].tolist() == [9, 10]
    course.reset(ids)
    torch.testing.assert_close(course.height[ids], torch.tensor([.275, .30]))
    course.requested_distance[ids] = 2.
    course.best[ids] = 9.
    assert course.stair_levels(ids, failed).tolist() == [10, 10]
    assert course.last_promoted[ids].tolist() == [True, False]
