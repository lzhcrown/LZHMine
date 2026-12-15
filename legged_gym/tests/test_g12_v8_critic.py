"""G12 v8 shares a MoE critic but selects one task value per transition."""

import pytest
import torch

from rsl_rl.modules.actor_critic_moe_cts import ActorCriticMoECTS
from rsl_rl.utils.cts_checkpoint import (
    ARCHITECTURE, FORMAT_VERSION, normalize_policy_config, policy_from_checkpoint, validate_cts_checkpoint,
)
from rsl_rl.utils.cts_initialization import expand_critic_outputs
from rsl_rl.utils.cts_observations import default_observation_config
from test_cts_initialization import all_moe_config


def policy_config(tasks):
    return dict(all_moe_config()["policy"], num_actor_obs=228, num_critic_obs=295,
                num_one_step_obs=57, num_actions=16, history_length=4,
                observation_dims=[3, 3, 3, 16, 16, 16], critic_task_count=tasks)


@pytest.mark.parametrize("is_teacher", [True, False])
def test_mixed_batch_routes_values_and_only_selected_output_gradients(is_teacher):
    policy = ActorCriticMoECTS(**policy_config(3))
    heads = policy.critic.moe.experts.experts
    scores = torch.tensor([1., 5., 9.])
    with torch.no_grad():
        heads.weight.zero_()
        heads.bias.view(-1, 3).copy_(scores)
    tasks = torch.tensor([2, 1, 0, 2])
    values = policy.evaluate(torch.randn(4, 228), torch.randn(4, 295), is_teacher, task_ids=tasks)
    torch.testing.assert_close(values, scores[tasks, None])
    values[tasks == 2].sum().backward()
    grads = heads.bias.grad.view(-1, 3)
    assert torch.all(grads[:, 2] > 0) and not grads[:, :2].any()
    assert all(p.grad is None for name, p in policy.named_parameters() if not name.startswith("critic."))


def test_three_task_labels_are_required_unambiguous_and_in_range():
    policy = ActorCriticMoECTS(**policy_config(3))
    history, privileged = torch.randn(2, 228), torch.randn(2, 295)
    ids = torch.tensor([0, 2])
    for invalid in (None, [0, 2], ids.bool(), ids[:, None], ids[:1]):
        with pytest.raises(ValueError, match="task ID"):
            policy.evaluate(history, privileged, task_ids=invalid)
    with pytest.raises(ValueError, match="platform mask"):
        policy.evaluate(history, privileged, platform_mask=ids.bool(), task_ids=ids)
    for invalid in (-1, 3):
        with pytest.raises(RuntimeError, match="out of bounds"):
            policy.evaluate(history, privileged, task_ids=torch.tensor([0, invalid]))
    for tasks in (1, 2):
        legacy = ActorCriticMoECTS(**policy_config(tasks))
        with pytest.raises(ValueError, match="critic_task_count"):
            legacy.evaluate(history, privileged, task_ids=ids)


@pytest.mark.parametrize("critic_type", ["mlp", "task_mlp"])
def test_three_tasks_require_moe_critic(critic_type):
    config = dict(policy_config(3), critic_type=critic_type, critic_expert_num=0)
    with pytest.raises(ValueError, match="MoE critic"):
        normalize_policy_config(config)
    with pytest.raises(ValueError, match="MoE critic"):
        ActorCriticMoECTS(**config)


@pytest.mark.parametrize("old,new,indices", [(1, 2, [0, 0]), (1, 3, [0, 0, 0]), (2, 3, [0, 1, 0])])
def test_warm_start_retains_each_expert_and_appends_ordinary_value(old, new, indices):
    source_cfg, target_cfg = policy_config(old), policy_config(new)
    source = ActorCriticMoECTS(**source_cfg)
    state = source.state_dict().copy()
    expand_critic_outputs(state, source_cfg, target_cfg)
    checkpoint = dict(architecture=ARCHITECTURE, format_version=FORMAT_VERSION,
                      policy_config=target_cfg, observation_config=default_observation_config(),
                      model_state_dict=state)
    target = policy_from_checkpoint(checkpoint)
    x = torch.randn(5, source.num_critic_obs + source.latent_dim)
    torch.testing.assert_close(target.critic.moe.experts(x), source.critic.moe.experts(x)[:, :, indices])
    history = torch.randn(5, source.num_actor_obs)
    torch.testing.assert_close(target.act_inference(history), source.act_inference(history))
    checkpoint["policy_config"]["critic_task_count"] = old
    with pytest.raises(ValueError, match="critic_task_count"):
        validate_cts_checkpoint(checkpoint)
