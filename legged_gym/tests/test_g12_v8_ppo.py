"""Task switching and selected-value targets through a three-task CTS rollout."""

import pytest
import torch

from rsl_rl.algorithms.moe_cts import MoECTS
from rsl_rl.modules.actor_critic_moe_cts import ActorCriticMoECTS


def make_algorithm(task_count=3, **kwargs):
    policy = ActorCriticMoECTS(
        24, 11, 6, 3, history_length=4, observation_dims=[2, 1, 3],
        actor_hidden_dims=[12], critic_hidden_dims=[12], latent_dim=8,
        teacher_encoder_hidden_dims=[12], student_encoder_hidden_dims=[12],
        actor_type="moe", critic_type="moe", critic_task_count=task_count,
        expert_num=4, actor_expert_num=4, critic_expert_num=4,
    )
    return MoECTS(policy, 8, schedule="fixed", num_learning_epochs=1, **kwargs)


def test_three_task_rollout_uses_current_command_for_values_and_next_command_for_bootstrap():
    torch.manual_seed(38)
    # Freeze PPO to check each reported loss against the original targets.
    alg = make_algorithm(num_mini_batches=3, learning_rate=0.)
    alg.init_storage(8, 2, [24], [11], [3])
    values = torch.tensor([1., 4., 9.])
    with torch.no_grad():
        heads = alg.actor_critic.critic.moe.experts.experts
        heads.weight.zero_()
        heads.bias.view(-1, 3).copy_(values)
    obs, privileged = torch.randn(8, 24), torch.randn(8, 11)
    # Environments 0 and 4 are students. Switch commands in both role groups.
    tasks = torch.tensor([[0, 2, 1, 0, 1, 2, 2, 1],
                          [2, 0, 1, 2, 1, 2, 0, 1],
                          [0, 2, 1, 2, 1, 0, 2, 1]])
    labels = tasks[0].clone()
    rewards = torch.arange(16).view(2, 8).float() / 10.
    timeout = torch.arange(8) == 0
    failed = torch.arange(8) == 1
    alg.act(obs, privileged, task_ids=labels)
    means = alg.transition.action_mean.clone()
    labels.copy_(tasks[1])  # The simulator may reuse the same tensor at reset.
    alg.process_env_step(rewards[0], timeout | failed, {"time_outs": timeout})
    alg.act(obs, privileged, task_ids=labels)
    torch.testing.assert_close(alg.transition.action_mean, means)
    labels.copy_(tasks[2])
    alg.process_env_step(rewards[1], torch.zeros(8, dtype=torch.bool), {})
    alg.compute_returns(obs, privileged, task_ids=labels)

    storage = alg.storage
    assert storage.platform_mask is None
    assert torch.equal(storage.task_ids, tasks[:2, alg.env_order])
    torch.testing.assert_close(storage.values[..., 0], values[storage.task_ids])
    last = rewards[1] + alg.gamma * values[tasks[2]]
    first = rewards[0] + alg.gamma * ((1 - alg.lam) * values[tasks[1]] + alg.lam * last)
    first[timeout] = rewards[0, timeout] + alg.gamma * values[tasks[0, timeout]]
    first[failed] = rewards[0, failed]
    expected = torch.stack((first, last))[:, alg.env_order]
    torch.testing.assert_close(storage.returns[..., 0], expected)
    errors = expected - values[storage.task_ids]
    torch.testing.assert_close(storage.advantages[..., 0], (errors - errors.mean()) / errors.std())

    for batch in storage.mini_batch_generator(3):
        assert "platform_mask" not in batch
        log_probs, replay_values, action_means, *_ = alg._batch_results(batch)
        torch.testing.assert_close(replay_values[:, 0], values[batch["task_ids"]])
        torch.testing.assert_close(replay_values, batch["values"])
        torch.testing.assert_close(action_means, batch["mu"])
        torch.testing.assert_close(log_probs, batch["actions_log_prob"][:, 0])
    metrics = alg.update()
    for index, name in enumerate(("ordinary", "high_platform", "maneuver")):
        expected_loss = errors[storage.task_ids == index].square().mean()
        assert metrics["value_" + name] == pytest.approx(expected_loss.item())


def test_ppo_does_not_update_or_report_missing_value_outputs_on_first_step():
    alg = make_algorithm(num_mini_batches=1)
    alg.init_storage(8, 1, [24], [11], [3])
    obs, privileged = torch.randn(8, 24), torch.randn(8, 11)
    tasks = torch.full((8,), 2)
    bias = alg.actor_critic.critic.moe.experts.experts.bias.view(-1, 3)
    before = bias.detach().clone()
    alg.act(obs, privileged, task_ids=tasks)
    alg.process_env_step(torch.full((8,), 5.), torch.ones(8, dtype=torch.bool), {})
    alg.compute_returns(obs, privileged, task_ids=tasks)
    losses = alg.update()
    assert "value_ordinary" not in losses and "value_high_platform" not in losses
    assert losses["value_maneuver"] == pytest.approx(losses["value"])
    assert torch.equal(before[:, :2], bias[:, :2])
    assert not torch.equal(before[:, 2], bias[:, 2])


@pytest.mark.parametrize("tasks", [None, torch.zeros(8, dtype=torch.bool), torch.zeros(9, dtype=torch.long),
                                    torch.zeros(8, 1, dtype=torch.long)])
def test_three_task_rollout_requires_one_integer_task_per_environment(tasks):
    alg = make_algorithm()
    obs, privileged = torch.randn(8, 24), torch.randn(8, 11)
    for method in (alg.act, alg.compute_returns):
        with pytest.raises(ValueError, match="task ID"):
            method(obs, privileged, task_ids=tasks)
        with pytest.raises(ValueError, match="platform mask"):
            method(obs, privileged, platform_mask=torch.zeros(8, dtype=torch.bool),
                   task_ids=torch.zeros(8, dtype=torch.long))


@pytest.mark.parametrize("count", [1, 2])
def test_legacy_critics_reject_three_task_labels(count):
    alg = make_algorithm(task_count=count)
    with pytest.raises(ValueError, match="task IDs"):
        alg.act(torch.randn(8, 24), torch.randn(8, 11), task_ids=torch.zeros(8, dtype=torch.long))
