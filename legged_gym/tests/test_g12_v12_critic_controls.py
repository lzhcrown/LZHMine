"""Check the five real G12 v12 critic configurations without loading Isaac Gym."""

import pytest
import torch

from deploy.deploy_mujoco.runtime import NezhaCTSPolicyRuntime
from experiments.registry import (
    MIXED_COURSE_EXPERIMENT_KEYS, clone_config, configure_experiment, export_path, get_experiment,
)
from rsl_rl.modules.actor_critic_moe_cts import ActorCriticMoECTS
from rsl_rl.utils.cts_checkpoint import normalize_policy_config
from rsl_rl.utils.cts_export import CTSStudentExporter
from test_cts_experiments import actual_config_module, config_dict, cpu_task_registry, small_cpu_thread_pool


@pytest.fixture
def configs(actual_config_module, cpu_task_registry):
    def load(key):
        env = clone_config(actual_config_module.NezhaMoECTSCfg())
        get_experiment(key).configure_environment(env)
        train = configure_experiment(actual_config_module.NezhaMoECTSCfgPPO(), key)
        return config_dict(cpu_task_registry, env), config_dict(cpu_task_registry, train)

    return load


@pytest.mark.parametrize("key", ["g12_v12_single", "g12_v12_label_single", "g12_v12_random_dual", "g12_v12_label_dual"])
def test_only_critic_and_run_identity_change(configs, key):
    assert key in MIXED_COURSE_EXPERIMENT_KEYS
    assert get_experiment(key).TASK_NAME == "nezha_cts_" + key
    assert export_path(key).endswith("/nezha/policy/" + key + ".pt")
    base_env, base = configs("g12_v12")
    env, train = configs(key)
    assert env == base_env
    assert train["runner"]["experiment_key"] == key
    assert train["runner"]["experiment_name"] == "nezha_moe_cts/" + key
    for cfg in (base, train):
        for field in ("experiment_key", "experiment_revision", "experiment_name", "run_name",
                      "wandb_group", "wandb_tags", "wandb_notes"):
            cfg["runner"].pop(field)
        for field in ("critic_task_count", "critic_label_input", "critic_random_routing"):
            cfg["policy"].pop(field, None)
    assert train == base


@pytest.mark.parametrize("key,width,outputs,parameters", [
    ("g12_v12_single", 328, 1, 897680),
    ("g12_v12_label_single", 329, 1, 898704),
    ("g12_v12", 328, 2, 898712),
    ("g12_v12_random_dual", 328, 2, 898712),
    ("g12_v12_label_dual", 329, 2, 899736),
])
@torch.no_grad()
def test_value_inputs_and_label_free_student_export(configs, tmp_path, key, width, outputs, parameters):
    env, train = configs(key)
    obs = env["env"]["observation_config"]
    policy = ActorCriticMoECTS(
        **normalize_policy_config(train["policy"]), num_actor_obs=232, num_critic_obs=296,
        num_actions=16, num_one_step_obs=58, history_length=obs["history_length"],
        observation_dims=[term["dim"] for term in obs["proprioceptive_terms"]],
    )
    assert policy.critic_random_routing == (key == "g12_v12_random_dual")
    assert sum(p.numel() for p in policy.critic.parameters()) == parameters
    history, privileged = torch.randn(4, 232), torch.randn(4, 296)
    # The runner supplies the episode routing bit for D and the true terrain bit otherwise.
    mask = torch.tensor([True, False, False, True])
    if width == 329 or outputs == 2:
        with pytest.raises(ValueError, match="platform"):
            policy.evaluate(history, privileged)
    else:
        mask = None
    for teacher in (False, True):
        latent = policy.teacher_encoder(privileged) if teacher else policy.student_moe_encoder(history)[0]
        features = [latent, privileged]
        if width == 329:
            features.append(mask[:, None].float())
        values, weights = policy.critic.moe(torch.cat(features, dim=1))
        assert values.shape == (4, outputs)
        expected = values if outputs == 1 else values.gather(1, mask[:, None].long())
        actual = policy.evaluate(history, privileged, is_teacher=teacher, platform_mask=mask)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(policy.critic_gate_weights, weights)

    path = CTSStudentExporter(policy, obs).export(tmp_path / (key + ".pt"))
    runtime = NezhaCTSPolicyRuntime(
        path, [0.] * 16, [10.] * 16, [2.] * 16, expected_policy=get_experiment(key).POLICY,
    )
    assert runtime.policy_config["critic_label_input"] == (width == 329)
    assert runtime.policy_config["critic_random_routing"] == (key == "g12_v12_random_dual")
    assert runtime.policy_config["critic_task_count"] == outputs
    actions = runtime.policy(history)
    assert actions.shape == (4, 16)
    torch.testing.assert_close(actions, policy.act_inference(history))
