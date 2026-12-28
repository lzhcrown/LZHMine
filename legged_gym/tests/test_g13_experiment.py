"""The G13 batch boundary, configuration, and exported student control interface."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from experiments.g13_v1 import config
from experiments.g13_v1.env import JointNezhaEnv
from experiments.registry import clone_config, configure_experiment, get_experiment, validate_experiment_revision
from legged_gym.scripts import export_nezha_moe_cts as exporter
from rsl_rl.runners.on_policy_runner_cts import MoECTSOnPolicyRunner
from rsl_rl.utils.cts_checkpoint import load_cts_checkpoint, policy_from_checkpoint
from rsl_rl.utils.cts_observations import observation_dimensions
from rsl_rl.utils.recovery_observations import LEG_INDICES, WHEEL_INDICES
from test_cts_experiments import actual_config_module, config_dict
from test_cts_runner import cpu_task_registry, runner_config
from test_g13_learning import JointBatch


def test_original_training_pools_are_independent_and_preserve_the_two_baselines(
        actual_config_module, cpu_task_registry):
    def make(key):
        cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
        get_experiment(key).configure_environment(cfg)
        return cfg

    cfg = make("g13_v1")
    recovery = cfg.joint_recovery
    assert cfg.env.observation_config == recovery.env.observation_config
    assert observation_dimensions(cfg.env.observation_config) == (70, 350, 328)
    assert cfg.env.critic_frame_stack == recovery.env.critic_frame_stack == 1
    assert (cfg.env.num_actions, recovery.env.num_actions) == (16, 12)
    assert (cfg.terrain.ordinary_num_cols, cfg.terrain.num_cols) == (17, 21)
    motion_count, recovery_count = config.split_env_counts(cfg.env.num_envs)
    assert (motion_count, recovery_count) == (3276, 820)
    assert config.split_env_counts(64) == (51, 13)
    with pytest.raises(ValueError):
        config.split_env_counts(2)
    v4 = make("g7_v4")
    v4.env.num_envs = recovery_count
    del cfg.joint_recovery
    assert config_dict(cpu_task_registry, cfg) == config_dict(cpu_task_registry, make("g12_v14"))
    assert config_dict(cpu_task_registry, recovery) == config_dict(cpu_task_registry, v4)
    recovery.env.observation_config["height_command"]["default_m"] = 1.
    assert cfg.env.observation_config["height_command"]["default_m"] == .53
    train = configure_experiment(actual_config_module.NezhaMoECTSCfgPPO(), config.KEY)
    assert (train.runner.max_iterations, train.runner.save_interval, train.seed) == (20000, 1000, 10)
    assert train.runner.critic_task_names == ["ordinary", "high_platform", "recovery"]
    assert train.policy.recovery_conditioned and train.policy.critic_task_count == 3
    with pytest.raises(ValueError, match="from_scratch"):
        cpu_task_registry._initialization_path(train, SimpleNamespace(init_from="g12_v14.pt"))
    with pytest.raises(ValueError, match="g13_v1"):
        validate_experiment_revision(config.KEY, {"train_config": {"runner": {"experiment_key": config.KEY}}})


def test_joint_batch_keeps_dones_timeout_terminal_observations_and_episode_ids_separate():
    env = JointNezhaEnv.__new__(JointNezhaEnv)
    env.num_envs, env.num_actions, env.motion_count = 5, 16, 3
    env.device = "cpu"
    env.recovery_mask = torch.tensor([False, False, False, True, True])
    env.motion, env.recovery = Mock(), Mock()
    env.motion.high_platform_mask = torch.tensor([False, False, True])
    env.motion.get_reward_task_ids.return_value = env.motion.high_platform_mask.long()
    env.motion.time_out_buf = torch.tensor([False, False, True])
    env.motion.episode_length_buf = torch.zeros(3, dtype=torch.long)
    env.motion.max_episode_length = 100
    env.recovery.episode_length_buf = torch.zeros(2, dtype=torch.long)
    env.motion.reset.return_value = torch.zeros(3, 350), torch.zeros(3, 328)
    env.recovery.reset.return_value = torch.ones(2, 350), torch.ones(2, 328)
    env.common_step_counter = 408
    env.reset()
    env.recovery.reset.assert_called_once_with(408)
    assert env.get_observations().shape == (5, 350)
    assert env.get_privileged_observations().shape == (5, 328)
    assert env.episode_length_buf[-2:].tolist() == [0, 0]
    assert env.get_critic_task_ids().tolist() == [0, 0, 1, 2, 2]
    env.motion.step.return_value = (*env.motion.reset.return_value, torch.tensor([1., 2., 3.]),
                                    torch.tensor([1, 0, 1]), {"episode": {"rew_effort": 1.}},
                                    torch.tensor([0, 2]), torch.ones(2, 328))
    outcome = {"env_ids": torch.tensor([1]), "success": torch.tensor([True])}
    env.recovery.step_wait.return_value = (
        *env.recovery.reset.return_value, torch.tensor([4., 5.]), torch.tensor([0, 1]),
        {"episode": {"rew_effort": 2.}, "recovery_outcomes": outcome, "time_outs": torch.tensor([False, True])},
        torch.tensor([1]), torch.full((1, 328), 2.))
    actions = torch.arange(80.).reshape(5, 16)
    obs, priv, rewards, dones, info, ids, terminal = env.step(actions)
    torch.testing.assert_close(env.motion.step.call_args.args[0], actions[:3])
    torch.testing.assert_close(env.recovery.step_async.call_args.args[0], actions[3:, LEG_INDICES])
    assert obs[:, 0].tolist() == priv[:, 0].tolist() == [0., 0., 0., 1., 1.]
    assert rewards.tolist() == [1., 2., 3., 4., 5.]
    assert dones.tolist() == [1, 0, 1, 0, 1]
    assert info["time_outs"].tolist() == [False, False, True, False, True]
    assert info["episode"] == {"rew_effort": 1., "recovery_rew_effort": 2.}
    assert ids.tolist() == [0, 2, 4] and terminal[:, 0].tolist() == [1., 1., 2.]
    assert info["recovery_outcomes"]["env_ids"].tolist() == [4] and outcome["env_ids"].tolist() == [1]
    assert env.get_reward_task_ids().tolist() == [0, 0, 1, 2, 2]


def test_joint_export_preserves_mode_and_both_decoder_contracts(tmp_path):
    cfg = runner_config()
    cfg["policy"].update(config.POLICY, latent_dim=32)
    cfg["runner"].update(config.RUNNER)
    env = JointBatch()
    env.cfg.joint_recovery.recovery.leg_limits = [[-1., 1.]] * 12
    runner = MoECTSOnPolicyRunner(env, cfg)
    path = tmp_path / "model_0.pt"
    runner.save(path)
    ckpt = load_cts_checkpoint(path)
    assert ckpt["model_state_dict"]["actor.moe.experts.backbone.network.0.weight"].shape[1] == 103
    assert ckpt["model_state_dict"]["critic.moe.experts.backbone.network.0.weight"].shape[1] == 360
    policy = policy_from_checkpoint(ckpt)
    args = SimpleNamespace(checkpoint=path, run=None, output=tmp_path / "g13_v1.pt")
    exporter.export(args, expected_policy=config.POLICY, experiment_key=config.KEY)
    scripted = torch.jit.load(str(args.output))
    history = torch.randn(4, 350)
    mode = torch.tensor([False, True, True, False])
    with torch.inference_mode():
        expected = policy.act_inference(history, recovery_active=mode)
        assert expected[~mode][:, WHEEL_INDICES].abs().sum() > 0
        assert not expected[mode][:, WHEEL_INDICES].any()
        torch.testing.assert_close(scripted(history, mode), expected)
        torch.testing.assert_close(scripted(history, mode[:, None]), expected)
        with pytest.raises((RuntimeError, torch.jit.Error), match="recovery_active"):
            scripted(history)
        with pytest.raises((RuntimeError, torch.jit.Error), match="recovery_active"):
            scripted(history, mode.float())
    meta = json.loads(args.output.with_suffix(".json").read_text())
    assert scripted.get_recovery_conditioned() and meta["recovery_conditioned"]
    assert meta["control_config"]["joint_recovery"]["leg_limits"] == [[-1., 1.]] * 12
    assert meta["control_config"] == json.loads(scripted.get_control_config_json())
