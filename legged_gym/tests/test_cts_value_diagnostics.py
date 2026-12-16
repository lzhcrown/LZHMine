"""Check task-wise rollout diagnostics for shared Critic output shapes."""

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from rsl_rl.runners.on_policy_runner_cts import MoECTSOnPolicyRunner
from test_cts_runner import FakeVectorEnv, runner_config


@pytest.mark.parametrize("task_count,dual_control", [(1, False), (2, False), (2, True), (3, False)])
def test_pre_update_task_value_statistics_use_pre_step_terrain_and_environment_order(tmp_path, task_count, dual_control):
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
            self.ids.copy_((self.env_ids + self.common_step_counter) % 3)
            self.high_platform_mask.copy_(self.ids == 1)
            return (*result[:2], rewards, *result[3:])

    cfg = runner_config("moe")
    cfg["policy"].update(critic_task_count=task_count, critic_type="moe", critic_expert_num=8)
    cfg["algorithm"]["gamma"] = 0.0  # GAE targets equal the sampled rewards.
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
    if task_count == 3 or dual_control:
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
