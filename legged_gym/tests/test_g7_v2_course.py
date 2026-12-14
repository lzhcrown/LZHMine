"""Exercise the platform-only training map and command sampler without a simulator."""

import numpy as np
import pytest
import torch

from experiments.wf_platform import configure_environment as configure_wf_platform
from experiments.registry import clone_config, get_experiment
from legged_gym.terrains.wf import PLATFORM_TYPES, WFTerrain
from rsl_rl.utils.wf_curriculum import WFCurriculum
from test_cts_experiments import actual_config_module
from test_wf_curriculum import make_env


def test_course_uses_only_original_wf_platforms_at_every_level(actual_config_module):
    base = actual_config_module.NezhaMoECTSCfg()
    cfg, mixed = clone_config(base), clone_config(base)
    platform = get_experiment("g7_v2")
    platform.configure_environment(cfg)
    configure_wf_platform(mixed)

    assert platform.POLICY == get_experiment("g7_all_moe").POLICY
    assert (cfg.env.num_one_step_observations, cfg.env.num_observations, cfg.env.num_privileged_obs) == (57, 228, 295)
    assert cfg.terrain.curriculum_rule == mixed.terrain.curriculum_rule == "dreamwaq"
    assert (cfg.terrain.num_rows, cfg.terrain.num_cols, cfg.terrain.difficulty_reference_rows) == (20, 20, 10)
    assert cfg.terrain.max_init_terrain_level == mixed.terrain.max_init_terrain_level == 5
    assert set(cfg.terrain.wf_sub_terrains) == set(PLATFORM_TYPES)
    assert cfg.terrain.terrain_proportions == [0.5, 0.5]
    for kind in PLATFORM_TYPES:
        assert cfg.terrain.wf_sub_terrains[kind] == dict(mixed.terrain.wf_sub_terrains[kind], proportion=0.5)
    # Generate the actual collision raster for every training row.
    cfg.terrain.mesh_type = "heightfield"
    cfg.terrain.seed = 10
    terrain = WFTerrain(cfg.terrain, 40, mesh_converter=None)
    assert terrain.column_types == ["platform_pit"] * 10 + ["platform_block"] * 10
    signs = np.where(terrain.tile_types == "platform_block", 1, -1)
    for row in range(20):
        d = terrain.difficulties[row]
        assert np.all((d >= row / 10) & (d < (row + 1) / 10))
        center_x = terrain.border + row * terrain.length_per_env_pixels + terrain.length_per_env_pixels // 2
        center_y = terrain.border + (np.arange(20) + 0.5) * terrain.width_per_env_pixels
        expected_cells = np.rint((0.20 + 0.50 * d) / cfg.terrain.vertical_scale) * signs[row]
        np.testing.assert_array_equal(terrain.height_field_raw[center_x, center_y.astype(int)], expected_cells)


@pytest.mark.parametrize("key, expected_standing", [("g7_v2", 0.1), ("original_wf", 0.0)])
def test_platform_commands_sample_both_posture_branches_only_in_v2(actual_config_module, key, expected_standing):
    cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    configure = configure_wf_platform if key == "original_wf" else get_experiment(key).configure_environment
    configure(cfg)
    env = make_env(PLATFORM_TYPES * 32)
    env.cfg.commands = cfg.commands
    env.high_platform_mask = torch.ones(env.num_envs, dtype=torch.bool)
    env.wf = WFCurriculum(env)
    ids = torch.arange(env.num_envs)
    torch.manual_seed(10)
    samples = []
    for _ in range(64):
        env.wf.resample(ids)
        samples.append(env.commands[:, :3].clone())
    commands = torch.stack(samples)
    speed = commands[:, :, 0]
    assert torch.all(commands[:, :, 1:] == 0)
    assert torch.all((speed == 0) | ((speed >= 0.5) & (speed <= 1.0)))
    for column_start in (0, 1):
        standing = (speed[:, column_start::2] == 0).float().mean().item()
        assert standing == pytest.approx(expected_standing, abs=0.025 if expected_standing else 0.0)
    torch.testing.assert_close(env.wf.commands_xy_accumulation, commands[:, :, :2].sum(dim=0))
    assert torch.all(env.wf.time_left == 5.0)
