"""Check task-wise rollout diagnostics for shared Critic output shapes."""

from types import SimpleNamespace

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from experiments.g12_v9.config import RUNNER as V9_RUNNER
from rsl_rl.runners.on_policy_runner_cts import MoECTSOnPolicyRunner
from rsl_rl.utils.wf_curriculum import WFCurriculum
from test_cts_runner import CurriculumVectorEnv, FakeVectorEnv, runner_config


@pytest.mark.parametrize("task_count,dual_control,split_stairs", [
    (1, False, False), (2, False, False), (2, True, False), (3, False, False), (3, False, True),
])
def test_pre_update_task_value_statistics_use_pre_step_terrain_and_environment_order(
        tmp_path, task_count, dual_control, split_stairs):
    class MixedEnv(FakeVectorEnv):
        def __init__(self):
            super().__init__()
            self.env_ids = torch.arange(self.num_envs)
            self.ids = self.env_ids % 3
            self.high_platform_mask = self.ids == 1
            if dual_control:
                self.maneuver_overrides = {"lin_vel_z": -.8}
            self.labels = []
            self.targets = []
            self.calls = 0

        def get_critic_task_ids(self):
            assert task_count == 3
            self.calls += 1
            return self.ids

        def get_reward_task_ids(self):
            assert dual_control
            return self.ids

        def step(self, actions):
            labels = (self.ids if task_count == 3 or dual_control else self.high_platform_mask).clone()
            result = super().step(actions)
            rewards = self.env_ids.float() + self.common_step_counter + labels * 10
            rewards[self.env_ids % 4 == 0] = 0.
            rewards[self.env_ids == 1] = -.016
            self.labels.append(labels)
            self.targets.append(rewards)
            if split_stairs:
                # Terrain changes only at reset. The completed episode belongs to the old ID.
                self.ids[result[3]] = (self.ids[result[3]] + 1) % 3
            else:
                self.ids.copy_((self.env_ids + self.common_step_counter) % 3)
            self.high_platform_mask.copy_(self.ids == 1)
            return (*result[:2], rewards, *result[3:])

    cfg = runner_config("moe")
    cfg["policy"].update(critic_task_count=task_count, critic_type="moe", critic_expert_num=8)
    cfg["algorithm"]["gamma"] = 0.0  # GAE targets equal the sampled rewards.
    if split_stairs:
        cfg["runner"]["critic_task_names"] = V9_RUNNER["critic_task_names"]
        cfg["algorithm"]["num_mini_batches"] = 1  # All value errors use the zero critic.
    env = MixedEnv()
    runner = MoECTSOnPolicyRunner(env, cfg, log_dir=str(tmp_path), log_task_value_diagnostics=True)
    with torch.no_grad():
        for parameter in runner.alg.actor_critic.critic.parameters():
            parameter.zero_()
    runner.learn(1)

    # Diagnostics must not introduce task routing into the single-value PPO minibatches.
    assert (runner.alg.storage.platform_mask is not None) == (task_count == 2)
    events = EventAccumulator(str(tmp_path)).Reload()
    labels = torch.stack(env.labels)
    targets = torch.stack(env.targets)
    names = ["ordinary", "high_platform"]
    if split_stairs:
        names = ["stairs", "high_platform", "ordinary"]
        assert not any("maneuver" in tag for tag in events.Tags()["scalars"])
    elif task_count == 3 or dual_control:
        names.append("maneuver")
    if dual_control:
        assert runner.alg.storage.task_ids is None
        torch.testing.assert_close(runner.alg.storage.platform_mask, labels[:, runner.alg.env_order] == 1)
    if task_count == 3:
        assert env.calls == runner.num_steps_per_env + 1
        torch.testing.assert_close(runner.alg.storage.task_ids, labels[:, runner.alg.env_order])
    for i, name in enumerate(names):
        y = targets[labels == i]
        std = y.std(unbiased=False).item()
        if split_stairs:
            total = targets[:, labels[0] == i].sum(dim=0).mean().item()
            assert events.Scalars(f"Train/{name}_reward")[0].value == pytest.approx(total)
            assert events.Scalars(f"Train/{name}_length")[0].value == env.max_episode_length
            assert events.Scalars(f"Loss/value_{name}")[0].value == pytest.approx(y.square().mean().item())
        if task_count == 3 or dual_control:
            assert events.Scalars(f"Reward/{name}/step_mean")[0].value == pytest.approx(y.mean().item())
            assert events.Scalars(f"Reward/{name}/step_std")[0].value == pytest.approx(std)
            zeros = (y == 0).float().mean().item()
            assert events.Scalars(f"Reward/{name}/zero_fraction")[0].value == pytest.approx(zeros)
        else:
            assert not any(tag.startswith(f"Reward/{name}/") for tag in events.Tags()["scalars"])
        for metric, expected in {
            "samples": y.numel(), "return_mean": y.mean().item(), "return_std": std,
            "raw_advantage_mean": y.mean().item(), "raw_advantage_std": std,
            "explained_variance": 0.0, "normalized_rmse": y.square().mean().sqrt().item() / std,
        }.items():
            assert events.Scalars(f"Value/{name}/{metric}")[0].value == pytest.approx(expected)


def test_task_value_statistics_omit_undefined_ratios_and_absent_tasks():
    runner = MoECTSOnPolicyRunner(FakeVectorEnv(), runner_config(), log_task_value_diagnostics=True)
    storage = runner.alg.storage
    storage.returns.fill_(1.0)
    storage.values.fill_(0.25)
    labels = torch.zeros_like(storage.returns[..., 0], dtype=torch.bool)
    metrics = runner._task_value_metrics(labels, torch.zeros_like(storage.returns[..., 0]))
    assert metrics["Reward/ordinary/step_std"] == 0.
    assert metrics["Reward/ordinary/zero_fraction"] == 1.
    assert not any(key.startswith("Reward/high_platform/") for key in metrics)
    assert metrics["Value/ordinary/raw_advantage_mean"] == 0.75
    assert metrics["Value/ordinary/return_std"] == 0.0
    assert "Value/ordinary/explained_variance" not in metrics
    assert "Value/ordinary/normalized_rmse" not in metrics
    assert metrics["Value/high_platform/samples"] == 0
    assert "Value/high_platform/return_mean" not in metrics


@pytest.mark.parametrize("source_v9", [False, True])
def test_terrain_critic_initialization_only_replaces_legacy_maneuver_output(tmp_path, source_v9):
    cfg = runner_config("moe")
    cfg["policy"].update(critic_task_count=3, critic_type="moe", critic_expert_num=8)
    if source_v9:
        cfg["runner"]["critic_task_names"] = V9_RUNNER["critic_task_names"]
    source = MoECTSOnPolicyRunner(FakeVectorEnv(), cfg)
    path = tmp_path / "source.pt"
    source.save(path)

    cfg["runner"]["critic_task_names"] = V9_RUNNER["critic_task_names"]
    target = MoECTSOnPolicyRunner(FakeVectorEnv(), cfg)
    info = target.initialize_from(path)
    if source_v9:
        assert "critic_source_indices" not in info
    else:
        assert info["critic_source_indices"] == [0, 1, 0]
    state = target.alg.actor_critic.state_dict()
    for name, tensor in source.alg.actor_critic.state_dict().items():
        if not source_v9 and name.startswith("critic.moe.experts.experts."):
            tensor = tensor.unflatten(0, (8, 3))[:, [0, 1, 0]].flatten(0, 1)
        torch.testing.assert_close(state[name], tensor, rtol=0, atol=0)
    if source_v9:
        resumed = MoECTSOnPolicyRunner(FakeVectorEnv(), cfg, resume_path=path)
        torch.testing.assert_close(resumed.alg.actor_critic.state_dict(), state, rtol=0, atol=0)
    else:
        with pytest.raises(ValueError, match="Critic task order"):
            target.load(path)


@pytest.mark.parametrize("eager_sampler", [False, True])
def test_terrain_reward_and_command_schedules_share_the_runner_clock(eager_sampler):
    class TerrainEnv(CurriculumVectorEnv):
        def reset(self):
            if self.legbot_commands is None:
                self.legbot_commands = WFCurriculum(self)
            return FakeVectorEnv.reset(self)

    env = TerrainEnv(range_profile="iteration")
    env.legbot_commands = env.wf_curriculum if eager_sampler else None
    env.wf_curriculum = None
    env.cfg.rewards = SimpleNamespace(legbot={"steps_per_iteration": 24})
    env.legbot_rewards = SimpleNamespace(cfg=env.cfg.rewards.legbot)
    cfg = runner_config("moe")
    cfg["policy"].update(critic_task_count=3, critic_type="moe", critic_expert_num=8)
    cfg["runner"]["critic_task_names"] = V9_RUNNER["critic_task_names"]
    runner = MoECTSOnPolicyRunner(env, cfg)
    assert env.cfg.commands.wf_settings["num_steps_per_iter"] == runner.num_steps_per_env
    assert env.legbot_commands.cfg["num_steps_per_iter"] == runner.num_steps_per_env
    assert env.legbot_rewards.cfg["steps_per_iteration"] == runner.num_steps_per_env
    env.common_step_counter = 5 * runner.num_steps_per_env
    assert env.legbot_commands.iteration == 5
