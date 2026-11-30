"""Verify the teacher's named action heads and the student's learned routing in PPO."""

import pytest
import torch

from rsl_rl.algorithms.moe_cts import MoECTS
from rsl_rl.modules.actor_critic_moe_cts import ActorCriticMoECTS
from rsl_rl.utils.cts_observations import add_skill_id, default_observation_config


def test_rollout_and_ppo_use_the_same_task_routes_and_supervise_only_the_student_gate():
    torch.manual_seed(31)
    policy = ActorCriticMoECTS(
        228, 296, 57, 16, actor_type="task_moe", actor_expert_num=2,
        critic_type="task_mlp", critic_expert_num=0, critic_task_count=2,
        actor_hidden_dims=[12], critic_hidden_dims=[12], teacher_encoder_hidden_dims=[12],
        student_encoder_hidden_dims=[12], observation_config=add_skill_id(
            default_observation_config(), privileged_only=True),
    )
    alg = MoECTS(policy, 8, num_learning_epochs=1, num_mini_batches=1, teacher_env_ratio=.5,
                 schedule="fixed", task_gate_supervision_coef=.1, student_encoder_learning_rate=0.)
    alg.init_storage(8, 1, [228], [296], [16])
    history = torch.randn(8, 228)
    privileged = torch.randn(8, 296)
    platform = torch.tensor([True, False, True, True, True, True, True, False])
    privileged[:, -1] = platform.float()
    alg.act(history, privileged, platform)
    alg.process_env_step(torch.ones(8), torch.ones(8, dtype=torch.bool), {})
    alg.compute_returns(history, privileged, platform)

    batch, = alg.storage.mini_batch_generator(1)
    log_probs, values, means, _, _, routes, *_ = alg._batch_results(batch)
    torch.testing.assert_close(log_probs, batch["actions_log_prob"].flatten())
    torch.testing.assert_close(means, batch["mu"])
    torch.testing.assert_close(values, batch["values"])
    split = batch["teacher_count"]
    torch.testing.assert_close(routes[:split, 1], batch["platform_mask"][:split].float())
    deploy_mean, _, deploy_routes, _, _ = policy.act_inference_with_diagnostics(batch["observations"][split:])
    torch.testing.assert_close(routes[split:], deploy_routes)
    torch.testing.assert_close(means[split:], deploy_mean)

    # The student rows are all platforms. Eliminate the policy advantage and
    # freeze its encoder to isolate learning from the supervised router loss.
    assert batch["platform_mask"][split:].all()
    before = routes[split:, 1].detach()
    alg.storage.advantages.zero_()
    metrics = alg.update()
    assert metrics["actor_student_task_gate_nll"] == pytest.approx(-before.log().mean().item())
    assert metrics["actor_student_high_platform_platform_weight"] == pytest.approx(before.mean().item())
    assert "actor_student_ordinary_platform_weight" not in metrics
    _, _, after, _, _ = policy.act_inference_with_diagnostics(batch["observations"][split:])
    assert after[:, 1].log().mean() > before.log().mean()
