"""Exercise task-routed heads through the runner, checkpoint, and student deployment."""

import sys
from argparse import Namespace

import torch

from deploy.deploy_mujoco.runtime import NezhaCTSPolicyRuntime
from legged_gym.scripts.export_nezha_moe_cts import export
from rsl_rl.utils.cts_observations import flatten_history
from test_cts_checkpoint_restoration import restore_args, train_namespace
from test_cts_experiments import actual_config_module
from test_cts_initialization import all_moe_config
from test_cts_runner import assert_nested_equal, cpu_task_registry
from test_high_platform_training import CpuPlatformEnv, teacher_skill_environment


class TaskEnv(CpuPlatformEnv):
    def reset(self):
        obs, privileged = super().reset()
        privileged[:, -1] = self.high_platform_mask.float()
        return obs, privileged

    def step(self, actions):
        result = super().step(actions)
        self.privileged[:, -1] = self.high_platform_mask.float()
        return result


def test_registered_task_heads_train_resume_and_export(tmp_path, monkeypatch, actual_config_module, cpu_task_registry):
    torch.manual_seed(31)
    task = "task_heads_fixture"
    cfg = teacher_skill_environment(actual_config_module)
    settings = all_moe_config()
    policy_config = dict(settings["policy"], actor_type="task_moe", actor_expert_num=2, critic_type="task_mlp",
                         critic_expert_num=0, critic_task_count=2, num_critic_obs=296,
                         observation_dims=[3, 3, 3, 16, 16, 16])
    settings["policy"].update(policy_config)
    settings["algorithm"]["task_gate_supervision_coef"] = .1
    settings["runner"]["experiment_key"] = task
    cpu_task_registry.register(task, TaskEnv, cfg, train_namespace(settings, "unused.pt"))
    registry_module = sys.modules[type(cpu_task_registry).__module__]
    monkeypatch.setattr(registry_module, "parse_sim_params", lambda *args: None)
    args = restore_args("fresh", None)
    args.from_scratch = True
    env, _ = cpu_task_registry.make_env(task, args=args)
    runner, _ = cpu_task_registry.make_alg_runner(env, task, args=args, log_root=None)
    policy = runner.alg.actor_critic
    before = {name: p.detach().clone() for name, p in policy.named_parameters()}
    runner.learn(1)
    updated = {name for name, p in policy.named_parameters() if not torch.equal(p, before[name])}
    for part in ("actor.heads.0.", "actor.heads.1.", "actor.gate.", "critic.heads.0.", "critic.heads.1."):
        assert any(name.startswith(part) for name in updated), part
    saved = tmp_path / "model_1.pt"
    runner.save(saved)

    cfg_train = train_namespace(settings, saved)
    cpu_task_registry.register(task, TaskEnv, cfg, cfg_train)
    args = restore_args("resume", saved)
    env, _ = cpu_task_registry.make_env(task, args=args)
    resumed, _ = cpu_task_registry.make_alg_runner(env, task, args=args, log_root=None)
    assert resumed.current_learning_iteration == 1
    assert_nested_equal(policy.state_dict(), resumed.alg.actor_critic.state_dict())
    assert_nested_equal(runner.alg.optimizer.state_dict(), resumed.alg.optimizer.state_dict())
    resumed.learn(1)
    continued = tmp_path / "model_2.pt"
    resumed.save(continued)
    output = tmp_path / "policy.pt"
    assert export(Namespace(checkpoint=continued, output=output, run=None), expected_policy=policy_config) == str(output)
    runtime = NezhaCTSPolicyRuntime(str(output), [0.] * 16, [10.] * 16, [2.] * 16, expected_policy=policy_config)
    model = resumed.alg.actor_critic
    with torch.inference_mode():
        for vx in (.8, .2):
            actions, _ = runtime.step([0.] * 3, [0., 0., -1.], [vx, 0., 0.], [0.] * 16, [0.] * 16)
            history = flatten_history(runtime.observations.buffer, model.observation_dims)
            mean, _, weights, _, _ = model.act_inference_with_diagnostics(history)
            assert weights.shape == (1, 2) and (weights > 0).all()
            torch.testing.assert_close(actions, mean[0])
            torch.testing.assert_close(runtime.policy.get_actor_expert_probabilities(history), weights)
