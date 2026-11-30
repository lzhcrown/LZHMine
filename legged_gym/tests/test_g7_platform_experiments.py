"""The two G7 platform training environments retain the same G7 policy."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from experiments.registry import clone_config, get_experiment, validate_archived_checkpoint, validate_experiment_revision
from legged_gym.terrains.platform_rewards import dreamwaq_highplatform_reward_scales
from legged_gym.terrains.wf import WFTerrain, column_types
from rsl_rl.runners.on_policy_runner_cts import MoECTSOnPolicyRunner
from test_cts_checkpoint_restoration import restore_args
from test_cts_experiments import actual_config_module, config_dict, cpu_task_registry, training_config
from test_high_platform_training import CpuPlatformEnv
from test_platform_rewards import robot


@pytest.fixture(params=["g7_platform1", "g7_platform2"])
def comparison(request, actual_config_module):
    key = request.param
    cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    get_experiment(key).configure_environment(cfg)
    assert get_experiment(key).POLICY == get_experiment("g7_all_moe").POLICY
    return key, cfg


@pytest.fixture
def platform1(actual_config_module, cpu_task_registry):
    cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    reference = clone_config(cfg)
    get_experiment("g7_platform1").configure_environment(cfg)
    get_experiment("g12_v1").configure_environment(reference)
    expected = config_dict(cpu_task_registry, reference)
    actual = config_dict(cpu_task_registry, cfg)
    for section in (expected, actual):
        for field in ("wf_sub_terrains", "terrain_proportions"):
            del section["terrain"][field]
    assert actual == expected
    return cfg


def test_curriculum_tiles_and_platform_heights(platform1):
    cfg = platform1
    # Use the native heightfield interface to inspect the generated physics raster on CPU.
    terrain_cfg = cfg.terrain
    terrain_cfg.mesh_type = "heightfield"
    terrain_cfg.seed = 10
    terrain = WFTerrain(terrain_cfg, 32, None)
    assert Counter(terrain.column_types) == {"flat": 8, "platform_block": 6, "platform_pit": 6}
    assert terrain.tile_types.shape == (20, 20)
    np.testing.assert_array_equal(terrain.tile_types, np.tile(terrain.column_types, (20, 1)))
    rows = np.arange(20)[:, None]
    assert np.all(terrain.difficulties >= rows / 10)
    assert np.all(terrain.difficulties < (rows + 1) / 10)
    # Compare the central surface sample of every tile, including level 19.
    ix = terrain.border + (np.arange(20) * terrain.length_per_env_pixels + terrain.length_per_env_pixels // 2)
    iy = terrain.border + (np.arange(20) * terrain.width_per_env_pixels + terrain.width_per_env_pixels // 2)
    sign = np.where(terrain.tile_types == "platform_block", 1, np.where(terrain.tile_types == "platform_pit", -1, 0))
    expected = sign * np.rint((.20 + .50 * terrain.difficulties) / terrain_cfg.vertical_scale)
    np.testing.assert_array_equal(terrain.height_field_raw[np.ix_(ix, iy)], expected)


def test_rewards_route_by_terrain_on_the_same_pitch_motion(platform1, robot):
    cfg = platform1
    robot.cfg = cfg
    names = column_types(cfg.terrain)
    robot.terrain = SimpleNamespace(column_types=names)
    robot.terrain_types = torch.tensor([names.index(kind) for kind in ("flat", "platform_pit", "platform_block")])
    robot.terrain_levels = torch.tensor([0, 9, 19])
    robot._init_platform_terrain_mask()
    assert robot.high_platform_mask.tolist() == [False, True, True]
    robot.platform_scales = {k: v * robot.dt for k, v in cfg.rewards.platform_scales.items()}
    robot.reward_scales = {"ang_vel_xy": cfg.rewards.scales.ang_vel_xy * robot.dt}
    robot.reward_names = ["ang_vel_xy"]
    robot.reward_functions = [robot._reward_ang_vel_xy]
    robot.base_ang_vel = torch.tensor([[0., 2., 0.]] * 3)
    robot.rew_buf = torch.zeros(3)
    robot.reset_buf = robot.time_out_buf = torch.zeros(3, dtype=torch.bool)
    robot.episode_sums = {k: torch.zeros(3) for k in ("ang_vel_xy", "termination", "platform_positive_clip")}
    robot.compute_reward()
    torch.testing.assert_close(robot.rew_buf, robot.dt * torch.tensor([-.2 * 4, 0., 0.]))


def test_platform2_native_reward_config_and_archived_checkpoint(actual_config_module, robot):
    cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    get_experiment("g7_platform2").configure_environment(cfg)
    assert cfg.terrain.generator_profile == "dreamwaq_highplatform"
    assert cfg.terrain.terrain_proportions == [0., 0., 0., 0., 0., 1.]
    assert cfg.rewards.platform_scales == vars(cfg.rewards.scales) == dreamwaq_highplatform_reward_scales()
    assert cfg.rewards.platform_base_height_target == cfg.rewards.base_height_target == .53
    robot.cfg = cfg
    robot.high_platform_mask.fill_(True)
    robot.base_height = torch.tensor([.51, .53, .55])
    torch.testing.assert_close(cfg.rewards.scales.base_height * robot._reward_base_height(),
                               torch.tensor([-.002, 0., -.002]))
    assert not cfg.rewards.only_positive_rewards
    saved = {"experiment_key": "g7_platform2", "experiment_name": "nezha_moe_cts/g7_platform2"}
    legacy = {"environment_config": {"terrain": {}}, "train_config": {"runner": saved}}
    validate_archived_checkpoint("g7_platform2_legacy", legacy)
    with pytest.raises(ValueError, match="g7_platform2"):
        validate_experiment_revision("g7_platform2", legacy)


def test_scalar_g7_critic_logs_returns_for_active_terrain_groups(comparison, cpu_task_registry, tmp_path):
    key, cfg = comparison
    env = CpuPlatformEnv(cfg)
    if key == "g7_platform2":
        env.high_platform_mask.fill_(True)
    settings = config_dict(cpu_task_registry, training_config(key))
    runner = MoECTSOnPolicyRunner(env, settings, log_dir=str(tmp_path))
    assert runner.policy_config["critic_task_count"] == 1
    assert runner.alg.storage.platform_mask is None
    runner.learn(1)
    assert runner.current_learning_iteration == 1
    events = EventAccumulator(str(tmp_path)).Reload()
    actions = torch.stack(env.action_batches)
    returns = (1 - .05 * actions.square().mean(dim=-1)).sum(dim=0)
    for group, selected in (("ordinary", ~env.high_platform_mask), ("high_platform", env.high_platform_mask)):
        if not selected.any():
            assert f"Train/{group}_length" not in events.Tags()["scalars"]
            assert f"Train/{group}_reward" not in events.Tags()["scalars"]
            continue
        assert events.Scalars(f"Train/{group}_length")[-1].value == env.max_episode_length
        assert events.Scalars(f"Train/{group}_reward")[-1].value == pytest.approx(returns[selected].mean().item())


def test_checkpoint_group_identity_for_evaluation_and_resume(comparison, cpu_task_registry, tmp_path):
    key, cfg = comparison
    env = CpuPlatformEnv(cfg)
    path = tmp_path / "model.pt"
    group = get_experiment(key)
    train_cfg = training_config(key, str(path))
    cpu_task_registry.register(group.TASK_NAME, CpuPlatformEnv, cfg, train_cfg)

    for source in ("g7_all_moe", "g7_platform1", "g7_platform2"):
        settings = config_dict(cpu_task_registry, training_config(source))
        MoECTSOnPolicyRunner(env, settings).save(path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if source == key:
            validate_experiment_revision(key, checkpoint)
            restored, _ = cpu_task_registry.make_alg_runner(
                env, group.TASK_NAME, args=restore_args("resume", path), log_root=None,
            )
            assert restored.cfg["experiment_key"] == key
        else:
            with pytest.raises(ValueError, match=key):
                validate_experiment_revision(key, checkpoint)
            with pytest.raises(ValueError, match="same experiment_key"):
                cpu_task_registry.make_env(group.TASK_NAME, args=restore_args("resume", path))
