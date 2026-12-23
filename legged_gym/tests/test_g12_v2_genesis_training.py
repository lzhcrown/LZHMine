"""Exercise the optional Genesis training profile with the real CPU CTS learner."""

import sys

import pytest
import torch

from experiments.registry import clone_config, configure_experiment, get_experiment
from test_cts_checkpoint_restoration import restore_args
from test_cts_experiments import actual_config_module, config_dict
from test_cts_runner import assert_nested_equal, cpu_task_registry
from test_high_platform_training import CpuPlatformEnv


@pytest.fixture
def launch(actual_config_module, cpu_task_registry, monkeypatch):
    registry = cpu_task_registry
    monkeypatch.setattr(sys.modules[type(registry).__module__], "parse_sim_params", lambda *_: None)

    def start(key="g12_v2", *, genesis=False, mode="from_scratch", path=None):
        group = get_experiment(key)
        env_cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
        group.configure_environment(env_cfg)
        train_cfg = configure_experiment(actual_config_module.NezhaMoECTSCfgPPO(), key)
        # Only shrink the hidden layers. Keep the real rollout, CTS split and PPO.
        for name in ("actor", "critic", "teacher_encoder", "student_encoder"):
            setattr(train_cfg.policy, name + "_hidden_dims", [16, 8])
        if mode == "resume":
            train_cfg.runner.resume_path = str(path)
        registry.register(group.TASK_NAME, CpuPlatformEnv, env_cfg, train_cfg)
        args = restore_args(mode, path)
        args.from_scratch = mode == "from_scratch"
        args.num_envs = 8
        args.genesis_training = genesis
        env, _ = registry.make_env(group.TASK_NAME, args=args)
        runner, _ = registry.make_alg_runner(env, group.TASK_NAME, args=args, log_root=None)
        return runner

    return start


def test_genesis_training_changes_only_the_selected_settings(launch, cpu_task_registry):
    new = launch(genesis=True)
    default = launch()
    assert not default.cfg.get("genesis_training")
    assert default.alg.learning_rate == 1e-3 and default.alg.value_loss_coef == 1.
    assert (default.alg.actor_critic.std == 1.).all()
    assert new.cfg["genesis_training"] and "genesis_training" in new.cfg["wandb_tags"]
    assert new.train_cfg["seed"] == 10
    assert new.num_steps_per_env == 24 and new.num_steps_per_env * new.env.dt == .48
    assert (new.alg.actor_critic.std == .5).all()
    assert new.train_cfg["algorithm"] == dict(default.train_cfg["algorithm"],
                                              learning_rate=1e-4, value_loss_coef=.5)
    baseline = config_dict(cpu_task_registry, default.env.cfg)
    baseline["domain_rand"].update(friction_range=[.2, 1.6], payload_mass_range=[-1.5, 1.5],
                                   com_displacement_range=[-.025, .025], kp_range=[.8, 1.2],
                                   kd_range=[.8, 1.2])
    assert baseline == config_dict(cpu_task_registry, new.env.cfg)
    with pytest.raises(ValueError, match="only supported by g12_v2"):
        launch("g12_v8", genesis=True)


def test_genesis_warm_start_keeps_the_policy_and_uses_fresh_target_optimizers(launch, tmp_path):
    source = launch("g12_v12")
    source.learn(1)
    first = tmp_path / "v12.pt"
    source.save(first)
    target = launch(genesis=True, mode="init_from", path=first)
    assert target.current_learning_iteration == 1
    assert_nested_equal(source.alg.actor_critic.state_dict(), target.alg.actor_critic.state_dict())
    assert not target.alg.optimizer.state and not target.alg.optimizer_stu_enc.state
    assert target.alg.optimizer.param_groups[0]["lr"] == 1e-4
    assert target.alg.optimizer_stu_enc.param_groups[0]["lr"] == 1e-3
    assert target.alg.value_loss_coef == .5
    assert target.env.cfg.domain_rand.friction_range == [.2, 1.6]
    second = tmp_path / "v2.pt"
    target.save(second)
    standard = launch(mode="init_from", path=second)
    assert not standard.cfg.get("genesis_training")
    assert standard.alg.learning_rate == 1e-3 and standard.alg.value_loss_coef == 1.
    assert standard.env.cfg.domain_rand.friction_range == [.2, 1.25]
    torch.testing.assert_close(standard.alg.actor_critic.std, source.alg.actor_critic.std)


def test_resume_uses_saved_profile_and_cannot_relabel_a_default_run(launch, tmp_path):
    source = launch(genesis=True)
    source.learn(1)
    # Distinguish the saved settings from a reapplication of profile defaults.
    source.env.cfg.domain_rand.kd_range = [.82, 1.18]
    source.train_cfg["algorithm"]["value_loss_coef"] = .42
    path = tmp_path / "active.pt"
    source.save(path)
    for flag in (False, True):
        restored = launch(mode="resume", path=path, genesis=flag)
        assert restored.cfg["genesis_training"]
        assert restored.cfg["wandb_tags"].count("genesis_training") == 1
        assert restored.alg.value_loss_coef == .42
        assert restored.env.cfg.domain_rand.kd_range == [.82, 1.18]
        assert_nested_equal(restored.alg.optimizer.state_dict(), source.alg.optimizer.state_dict())
        assert_nested_equal(restored.alg.optimizer_stu_enc.state_dict(), source.alg.optimizer_stu_enc.state_dict())
    default = tmp_path / "standard.pt"
    launch().save(default)
    with pytest.raises(ValueError, match="--init_from"):
        launch(mode="resume", path=default, genesis=True)
