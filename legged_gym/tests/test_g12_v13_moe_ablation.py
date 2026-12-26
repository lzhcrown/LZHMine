"""Check the eight v13 networks with their real Nezha observation and action dimensions."""

import csv
from itertools import product

import pytest
import torch
from torch.utils.tensorboard import SummaryWriter

from experiments.registry import (
    G12_V13_MOE_GROUPS, MIXED_COURSE_EXPERIMENT_KEYS, clone_config, configure_experiment, get_experiment,
)
from legged_gym.scripts.export_training_curves import export
from rsl_rl.modules.actor_critic_moe_cts import ActorCriticMoECTS
from rsl_rl.utils.cts_checkpoint import normalize_policy_config
from rsl_rl.utils.cts_observations import observation_dimensions
from test_cts_experiments import actual_config_module, config_dict, cpu_task_registry, small_cpu_thread_pool


def test_all_three_module_combinations_have_the_expected_suffix():
    for bits in product("01", repeat=3):
        modules = [name for bit, name in zip(bits, ("student", "actor", "critic")) if bit == "1"]
        suffix = "_".join(modules) + "_moe" if modules else "mlp"
        key = "g12_v13" if len(modules) == 3 else "g12_v13_" + suffix
        assert G12_V13_MOE_GROUPS[key] == "M" + "".join(bits)
        assert key in MIXED_COURSE_EXPERIMENT_KEYS
    assert len(G12_V13_MOE_GROUPS) == 8


@pytest.mark.parametrize("key,code", G12_V13_MOE_GROUPS.items())
@torch.no_grad()
def test_matched_networks_preserve_v13_environment_budget_and_value_selection(
        key, code, actual_config_module, cpu_task_registry):
    def configs(name):
        env = clone_config(actual_config_module.NezhaMoECTSCfg())
        get_experiment(name).configure_environment(env)
        train = configure_experiment(actual_config_module.NezhaMoECTSCfgPPO(), name)
        return config_dict(cpu_task_registry, env), config_dict(cpu_task_registry, train)

    base_env, base = configs("g12_v13")
    env, train = configs(key)
    assert env == base_env
    schema = env["env"]["observation_config"]
    assert observation_dimensions(schema) == (58, 232, 316)
    assert train["runner"]["experiment_key"] == key
    assert train["runner"]["experiment_name"] == "nezha_moe_cts/" + key
    config = normalize_policy_config(train["policy"])
    for settings in (train, base):
        for name in ("experiment_key", "experiment_revision", "experiment_name", "run_name",
                     "wandb_group", "wandb_tags", "wandb_notes"):
            settings["runner"].pop(name)
        for name in ("student_encoder_type", "actor_type", "critic_type", "expert_num",
                     "actor_expert_num", "critic_expert_num", "student_encoder_hidden_dims",
                     "actor_hidden_dims", "critic_hidden_dims"):
            settings["policy"].pop(name)
    assert train == base

    policy = ActorCriticMoECTS(
        **config, num_actor_obs=232, num_critic_obs=316, num_one_step_obs=58, num_actions=16,
        history_length=schema["history_length"],
        observation_dims=[term["dim"] for term in schema["proprioceptive_terms"]],
    )
    assert (policy.student_encoder_type, policy.actor_type, policy.critic_type) == tuple(
        "moe" if bit == "1" else "mlp" for bit in code[1:])
    modules = (policy.student_moe_encoder, policy.actor, policy.critic, policy.teacher_encoder, policy)
    assert [sum(p.numel() for p in m.parameters() if p.requires_grad) for m in modules] == [
        1161224, 669448, 919192, 301856, 3051736,
    ]
    assert not policy.critic_label_input and not policy.critic_random_routing
    history, privileged = torch.randn(4, 232), torch.randn(4, 316)
    mask = torch.tensor([False, True, True, False])
    actions, student_gate, actor_gate, _, _ = policy.act_inference_with_diagnostics(history)
    assert actions.shape == (4, 16)
    for teacher in (False, True):
        z = policy.teacher_encoder(privileged) if teacher else policy.student_moe_encoder(history)[0]
        values = policy.critic(torch.cat((z, privileged), dim=1))
        assert values.shape == (4, 2)
        selected = policy.evaluate(history, privileged, is_teacher=teacher, platform_mask=mask)
        torch.testing.assert_close(selected, values.gather(1, mask.long()[:, None]))
    for bit, gate in zip(code[1:], (student_gate, actor_gate, policy.critic_gate_weights)):
        assert gate.shape == (4, 8 if bit == "1" else 0)


def test_v13_csv_separates_all_eight_groups_from_v12(tmp_path):
    tag = "Value/high_platform/normalized_rmse"
    for key in (*G12_V13_MOE_GROUPS, "g12_v12"):
        with SummaryWriter(str(tmp_path / "logs" / key / "trial")) as writer:
            writer.add_scalar(tag, 0.5, 0)
    for suite, expected in (("v13", set(G12_V13_MOE_GROUPS.values())), ("v12", {"C"})):
        output = tmp_path / suite
        export(tmp_path / "logs", output, [tag], suite=suite)
        with (output / "runs.csv").open(encoding="utf-8-sig") as index:
            assert {row["group"] for row in csv.DictReader(index)} == expected
