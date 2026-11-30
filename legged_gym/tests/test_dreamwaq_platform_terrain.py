"""Dreamwaq/1144ec1 geometry and raster regressions independent of Isaac Gym."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from experiments.g7_platform2.config import configure_environment
from experiments.registry import clone_config
from legged_gym.scripts._platform_play import configure_fixed_platform
from legged_gym.terrains.dreamwaq_highplatform import configure_terrain
from legged_gym.terrains.wf import WFTerrain
from test_cts_experiments import actual_config_module
from test_platform_rewards import robot


@pytest.fixture
def gym_map(monkeypatch, actual_config_module):
    def new_tile(name, width, length, vertical_scale, horizontal_scale):
        return SimpleNamespace(width=width, length=length, vertical_scale=vertical_scale,
                               horizontal_scale=horizontal_scale,
                               height_field_raw=np.zeros((width, length), dtype=np.int16))

    # Record the actual SDK primitive arguments while exercising the project's
    # real pit geometry, tile placement, spawn-height sampler and mesh inputs.
    sdk = Mock(SubTerrain=new_tile)
    sdk.convert_heightfield_to_trimesh.return_value = (np.zeros((3, 3)), np.array([[0, 1, 2]]))
    monkeypatch.setitem(sys.modules, "isaacgym", SimpleNamespace(terrain_utils=sdk))
    path = Path(__file__).resolve().parents[1] / "utils" / "terrain.py"
    spec = importlib.util.spec_from_file_location("test_dreamwaq_terrain_factory", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Terrain, sdk


@pytest.mark.parametrize("mesh_type", ["heightfield", "trimesh"])
def test_native_map_matches_m20_all_levels_and_spawn_heights(gym_map, mesh_type):
    factory, sdk = gym_map
    cfg = SimpleNamespace()
    configure_terrain(cfg)
    cfg.mesh_type = mesh_type
    terrain = factory(cfg, 4096)
    assert cfg.max_init_terrain_level == 20
    assert terrain.column_types == (["smooth_slope"] * 2 + ["rough_slope"] * 3 + ["stairs_down"] * 5
                                    + ["stairs_up"] * 5 + ["obstacles"] * 2 + ["platform_pit"] * 3)
    np.testing.assert_array_equal(terrain.tile_types, np.tile(terrain.column_types, (40, 1)))
    np.testing.assert_array_equal(terrain.difficulties, np.tile(np.arange(40)[:, None] / 40, (1, 20)))
    for row in range(40):
        depth_units = int((.20 + .80 * (row / 40)) / .005)
        expected = np.zeros((80, 80), dtype=np.int16)
        expected[20:60, 20:60] = -depth_units
        for col in (17, 18, 19):
            x, y = terrain.border + row * 80, terrain.border + col * 80
            np.testing.assert_array_equal(terrain.height_field_raw[x:x+80, y:y+80], expected)
            np.testing.assert_allclose(terrain.env_origins[row, col],
                                       [(row + .5) * 8, (col + .5) * 8, -depth_units * .005])
    assert terrain.height_field_raw.shape == (3700, 2100)
    assert terrain.heightsamples is terrain.height_field_raw
    assert sdk.pyramid_sloped_terrain.call_count == 5 * 40
    assert sdk.random_uniform_terrain.call_count == 3 * 40
    assert sdk.pyramid_stairs_terrain.call_count == 10 * 40
    assert sdk.discrete_obstacles_terrain.call_count == 2 * 40
    assert sdk.pyramid_sloped_terrain.call_args_list[0].kwargs == {"slope": -.1, "platform_size": 3.}
    assert sdk.random_uniform_terrain.call_args.kwargs == {
        "min_height": -.05, "max_height": .05, "step": .005, "downsampled_scale": .2,
    }
    assert sdk.pyramid_stairs_terrain.call_args_list[0].kwargs["step_height"] == -.05
    assert sdk.pyramid_stairs_terrain.call_args.kwargs == {"step_width": .31,
                                                          "step_height": .05 + .20 * (39 / 40),
                                                          "platform_size": 3.}
    assert sdk.discrete_obstacles_terrain.call_args.args[1:] == (.05 + .25 * (39 / 40), 1., 2., 20)
    if mesh_type == "trimesh":
        sdk.convert_heightfield_to_trimesh.assert_called_once_with(terrain.height_field_raw, .1, .005, .75)
    else:
        sdk.convert_heightfield_to_trimesh.assert_not_called()


def test_platform2_generates_and_assigns_only_pits(gym_map, actual_config_module, robot):
    factory, _ = gym_map
    cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    configure_environment(cfg)
    terrain = factory(cfg.terrain, 4096)
    assert terrain.tile_types.shape == (40, 20)
    assert terrain.column_types == ["platform_pit"] * 20
    assert np.all(terrain.tile_types == "platform_pit")
    # Check the full raster so a correctly labelled but flat column fails.
    for row in range(40):
        depth_units = int((.20 + .80 * (row / 40)) / .005)
        expected = np.zeros((80, 80), dtype=np.int16)
        expected[20:60, 20:60] = -depth_units
        x = terrain.border + row * 80
        row_raster = terrain.height_field_raw[x:x + 80, terrain.border:terrain.border + 20 * 80]
        np.testing.assert_array_equal(row_raster, np.tile(expected, (1, 20)))
        np.testing.assert_allclose(terrain.env_origins[row, :, 2], -.005 * depth_units)

    robot.cfg, robot.terrain = cfg, terrain
    with torch.random.fork_rng(devices=[]):
        for num_envs in (1, 4096):
            robot.num_envs = num_envs
            robot._get_env_origins()
            robot._init_platform_terrain_mask()
            assert robot.high_platform_mask.all()
            assert (robot.env_origins[:, 2] < 0.).all()
            assert robot.terrain_levels.min() >= 0 and robot.terrain_levels.max() <= 20


@pytest.mark.parametrize("shape", ["pit", "block"])
def test_explicit_fixed_height_play_keeps_the_shared_benchmark(shape):
    cfg = SimpleNamespace()
    configure_terrain(cfg)
    assert configure_fixed_platform(cfg, None, None, 3) is None
    assert cfg.generator_profile == "dreamwaq_highplatform"
    assert configure_fixed_platform(cfg, shape, .98, 3) == pytest.approx(.98)
    assert cfg.generator_profile == "legbot_wf"
    cfg.mesh_type = "heightfield"
    terrain = WFTerrain(cfg, 3, None)
    assert set(terrain.column_types) == {"platform_" + shape}
    assert set(np.unique(terrain.heightsamples)) == {0, -196 if shape == "pit" else 196}
    assert cfg.wf_sub_terrains["platform_" + shape]["platform_width"] == 4.
