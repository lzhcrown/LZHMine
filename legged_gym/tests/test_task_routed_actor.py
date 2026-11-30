"""Verify how the two terrain action heads learn and how the student blends them."""

import pytest
import torch

from rsl_rl.modules.actor_critic_moe_cts import ActorCriticMoECTS
from rsl_rl.utils.cts_checkpoint import validate_cts_checkpoint, policy_from_checkpoint
from rsl_rl.utils.cts_export import CTSStudentExporter
from rsl_rl.utils.cts_observations import add_skill_id, default_observation_config


@pytest.fixture
def task_model():
    schema = add_skill_id(default_observation_config(), privileged_only=True)
    config = dict(num_actor_obs=228, num_one_step_obs=57, num_critic_obs=296, num_actions=16,
                  observation_dims=[3, 3, 3, 16, 16, 16], history_length=4,
                  actor_type="task_moe", actor_expert_num=2, critic_type="task_mlp",
                  critic_expert_num=0, critic_task_count=2, actor_hidden_dims=[16],
                  critic_hidden_dims=[16], teacher_encoder_hidden_dims=[16],
                  student_encoder_hidden_dims=[16, 8])
    return ActorCriticMoECTS(**config, observation_config=schema), config, schema


@pytest.mark.parametrize("task", [0, 1])
def test_teacher_updates_only_its_selected_action_head(task_model, task):
    model, _, _ = task_model
    history, privileged = torch.randn(4, 228), torch.randn(4, 296)
    mask = torch.full((4,), bool(task))
    privileged[:, -1] = mask
    model.act(history, privileged, is_teacher=True, platform_mask=mask)
    actor_inputs = torch.cat((model.teacher_encoder(privileged), model.get_current_observations(history)), dim=-1)
    torch.testing.assert_close(model.action_mean, model.actor.heads[task](actor_inputs))
    assert torch.all(model.actor_gate_weights[:, task] == 1)
    model.action_mean.sum().backward()
    assert all(p.grad is not None for p in model.actor.heads[task].parameters())
    assert all(p.grad is None for p in model.actor.heads[1 - task].parameters())
    assert all(p.grad is None for p in model.actor.gate.parameters())
    with pytest.raises(ValueError, match="boolean platform label"):
        model.act(history, privileged, is_teacher=True)


def test_student_action_is_unlabelled_mixture_and_ppo_updates_only_its_gate(task_model):
    model, _, _ = task_model
    history, privileged = torch.randn(3, 228), torch.randn(3, 296)
    mask = torch.tensor([True, False, False])
    latent, _ = model.student_moe_encoder(history)
    inputs = torch.cat((latent, model.get_current_observations(history)), dim=-1)
    w = model.actor.get_expert_probabilities(inputs)
    expected = w[:, :1] * model.actor.heads[0](inputs) + w[:, 1:] * model.actor.heads[1](inputs)
    for label in (mask, ~mask):
        privileged[:, -1] = label
        model.act(history, privileged, is_teacher=False, platform_mask=label)
        torch.testing.assert_close(model.action_mean, expected)
        torch.testing.assert_close(model.actor_gate_weights, w)
    torch.testing.assert_close(model.act_inference(history), expected)
    model.action_mean.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.actor.gate.parameters())
    assert all(p.grad is None for p in model.actor.heads.parameters())
    assert all(p.grad is None for p in model.student_moe_encoder.parameters())


def test_task_actor_checkpoint_validates_experts_and_restores_inference(task_model):
    model, policy, schema = task_model
    checkpoint = dict(architecture="nezha_moe_cts", format_version=1, policy_config=policy,
                      observation_config=schema, model_state_dict=model.state_dict())
    history = torch.randn(3, 228)
    restored = policy_from_checkpoint(checkpoint)
    exported = torch.jit.script(CTSStudentExporter(restored, schema))
    expected = model.act_inference_with_diagnostics(history)
    torch.testing.assert_close(exported.forward_with_diagnostics(history), expected)
    torch.testing.assert_close(exported.get_actor_expert_probabilities(history), expected[2])
    assert exported.get_actor_type() == "task_moe" and exported.get_num_actor_experts() == 2
    assert exported.get_residual_action_scales().numel() == 0
    checkpoint["model_state_dict"] = {k: v for k, v in model.state_dict().items() if not k.startswith("actor.heads.0.")}
    with pytest.raises(ValueError, match="task action heads"):
        validate_cts_checkpoint(checkpoint)
