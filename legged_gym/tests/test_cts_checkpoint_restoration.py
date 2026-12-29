"""Portable checkpoint assets and unambiguous comparison-group resumes."""

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments import g12_base
from experiments.registry import clone_config, get_experiment
from legged_gym.terrains.wf import terrain_level_count
from rsl_rl.runners.on_policy_runner_cts import MoECTSOnPolicyRunner
from rsl_rl.utils.cts_checkpoint import load_cts_checkpoint, validate_cts_checkpoint
from test_cts_experiments import actual_config_module, config_dict
from test_cts_initialization import all_moe_config
from test_cts_runner import FakeVectorEnv, cpu_task_registry, runner_config


def train_namespace(config, checkpoint):
    config = copy.deepcopy(config)
    config["runner"].update(
        resume=False, resume_path=str(checkpoint), experiment_name="test",
        run_name="test", load_run=-1, checkpoint=-1,
    )
    return SimpleNamespace(
        seed=config["seed"], runner_class_name="MoECTSOnPolicyRunner",
        **{key: SimpleNamespace(**value) for key, value in config.items()
           if isinstance(value, dict)},
    )


def restore_args(mode, checkpoint):
    return SimpleNamespace(
        init_from=str(checkpoint) if mode == "init_from" else None,
        resume=mode == "resume", from_scratch=False, seed=None, num_envs=None,
        max_iterations=None, experiment_name=None, run_name=None, load_run=None,
        checkpoint=None, rl_device="cpu", sim_device="cpu", physics_engine=0,
        headless=True,
    )


@pytest.mark.parametrize("mode", ["init_from", "resume"])
@pytest.mark.parametrize("asset_kind", ["stale", "existing", "template", "missing", "external_missing"])
def test_checkpoint_asset_is_resolved_before_environment_creation(
        tmp_path, monkeypatch, cpu_task_registry, mode, asset_kind):
    root = tmp_path / "current_checkout"
    suffix = "robots/robot/robot.urdf"
    local_asset = root / "resources" / suffix
    local_asset.parent.mkdir(parents=True)
    if asset_kind not in ("missing", "external_missing"):
        local_asset.write_text("<robot name='local'/>")
    configured_asset = str(tmp_path / "old_checkout" / "resources" / suffix)
    if asset_kind == "existing":
        Path(configured_asset).parent.mkdir(parents=True)
        Path(configured_asset).write_text("<robot name='original'/>")
    elif asset_kind == "template":
        configured_asset = "{LEGGED_GYM_ROOT_DIR}/resources/" + suffix
    elif asset_kind == "external_missing":
        configured_asset = str(tmp_path / "external" / "missing.urdf")

    config = all_moe_config()
    env_cfg = SimpleNamespace(
        seed=42, asset=SimpleNamespace(file=configured_asset),
        env=SimpleNamespace(num_envs=8), sim=SimpleNamespace(),
    )
    source_env = FakeVectorEnv()
    source_env.cfg = env_cfg
    checkpoint = tmp_path / "source.pt"
    MoECTSOnPolicyRunner(source_env, config).save(checkpoint)
    original_checkpoint = checkpoint.read_bytes()

    created = []

    class AssetCheckingEnv:
        def __init__(self, cfg, **kwargs):
            created.append(cfg)
            assert Path(cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=root)).is_file()

    module = sys.modules[type(cpu_task_registry).__module__]
    monkeypatch.setattr(module, "LEGGED_GYM_ROOT_DIR", str(root))
    monkeypatch.setattr(module, "parse_sim_params", lambda *_args: None)
    monkeypatch.setattr(module, "set_seed", lambda _seed: None)
    cpu_task_registry.register(
        "asset_test", AssetCheckingEnv, env_cfg, train_namespace(config, checkpoint),
    )
    args = restore_args(mode, checkpoint)
    if asset_kind in ("missing", "external_missing"):
        with pytest.raises(FileNotFoundError, match="Checkpoint asset does not exist") as error:
            cpu_task_registry.make_env("asset_test", args=args)
        assert configured_asset in str(error.value)
        if asset_kind == "missing":
            assert str(local_asset) in str(error.value)
        assert not created
    else:
        _, restored = cpu_task_registry.make_env("asset_test", args=args)
        expected = str(local_asset) if asset_kind == "stale" else configured_asset
        assert restored.asset.file == expected
        assert len(created) == 1
    assert checkpoint.read_bytes() == original_checkpoint
    assert cpu_task_registry.env_cfgs["asset_test"].asset.file == configured_asset


@pytest.mark.parametrize("target_key", ["g7_v2", "g12_v12"])
def test_resume_rejects_retired_platform_checkpoint_with_compatible_policy(cpu_task_registry, target_key):
    group = get_experiment(target_key)
    target = all_moe_config()
    target["policy"].update(group.POLICY)
    target["runner"].update(group.RUNNER)
    checkpoint = {"policy_config": target["policy"], "train_config": {"runner": {"experiment_key": "retired_platform"}}}
    with pytest.raises(ValueError, match="experiment_key|checkpoint from"):
        cpu_task_registry._validate_experiment_checkpoint(train_namespace(target, "unused.pt"), checkpoint)


def test_wf_platform_resume_rejects_checkpoint_missing_task_identity(cpu_task_registry):
    target = all_moe_config()
    target["runner"].update(get_experiment("g7_v2").RUNNER)
    source = copy.deepcopy(target)
    source["runner"].pop("experiment_key")
    with pytest.raises(ValueError, match="experiment_key|checkpoint from"):
        cpu_task_registry._validate_experiment_checkpoint(
            train_namespace(target, "unused.pt"),
            {"policy_config": source["policy"], "train_config": source},
        )


def test_v6_checkpoint_requires_task_observations_only_for_archived_revision(actual_config_module, tmp_path):
    from test_high_platform_training import CpuPlatformEnv

    # Use a current height-conditioned mixed course with the same layout as the archived checkpoint.
    experiment = get_experiment("g12_v12")
    cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    experiment.configure_environment(cfg)
    settings = runner_config()
    settings["policy"].update(experiment.POLICY)
    settings["runner"].update(experiment.RUNNER)
    settings["runner"].update(experiment_key="g12_v6", experiment_revision="m20_posture_height_0p53_run_still_0p08")
    runner = MoECTSOnPolicyRunner(CpuPlatformEnv(cfg), settings)
    path = tmp_path / "model_0.pt"
    runner.save(path)
    checkpoint = load_cts_checkpoint(path)
    assert checkpoint["observation_config"]["height_command"]["default_m"] == .53
    del checkpoint["train_config"]["runner"]["experiment_revision"]
    with pytest.raises(ValueError, match="trailing binary skill_id"):
        validate_cts_checkpoint(checkpoint)


@pytest.mark.parametrize(("caps", "counts", "run_still", "hip_scale"), [
    (None, [16, 16, 11, 11], -.06, None),
    ({"stairs_up": 12, "stairs_down": 12, "gravel": 8, "rubble": 8}, [13, 13, 9, 9], -.07, None),
    (None, [16, 16, 11, 11], -.07, -.02),
])
def test_earlier_v5_snapshot_restores_its_original_terrain_limits_and_rewards(
        actual_config_module, cpu_task_registry, caps, counts, run_still, hip_scale):
    old = clone_config(actual_config_module.NezhaMoECTSCfg())
    g12_base.configure_environment(old)
    saved = config_dict(cpu_task_registry, old)
    saved["rewards"]["platform_scales"]["run_still"] = run_still
    if hip_scale is not None:
        saved["rewards"]["scales"].update(action_rate=-.01, smoothness=-.01, hip_action_smoothness=hip_scale)
    if caps is None:
        saved["terrain"].pop("terrain_max_levels", None)
    else:
        saved["terrain"]["terrain_max_levels"] = caps

    target = clone_config(actual_config_module.NezhaMoECTSCfg())
    get_experiment("g12_v10").configure_environment(target)
    kinds = ("stairs_up", "stairs_down", "gravel", "rubble")
    assert [terrain_level_count(target.terrain, kind) for kind in kinds] == [16, 16, 11, 11]
    assert target.rewards.platform_scales["smoothness"] == -.008
    cpu_task_registry.restore_environment_config(target, saved)
    assert [terrain_level_count(target.terrain, kind) for kind in kinds] == counts
    assert getattr(target.rewards.scales, "hip_action_smoothness", None) == hip_scale
    assert target.rewards.platform_scales == saved["rewards"]["platform_scales"]


@pytest.mark.parametrize(("source", "target"), [
    ("g12_v9", "g12_v11"), ("g12_v11", "g12_v9"),
    ("g12_v9", "g12_v12"), ("g12_v12", "g12_v9"),
    ("g12_v10", "g12_v11"), ("g12_v11", "g12_v10"),
])
def test_restore_environment_keeps_only_saved_task_tables(actual_config_module, cpu_task_registry, source, target):
    saved_cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    get_experiment(source).configure_environment(saved_cfg)
    saved = config_dict(cpu_task_registry, saved_cfg)
    current = clone_config(actual_config_module.NezhaMoECTSCfg())
    get_experiment(target).configure_environment(current)
    cpu_task_registry.restore_environment_config(current, saved)
    assert config_dict(cpu_task_registry, current.rewards) == saved["rewards"]
    assert config_dict(cpu_task_registry, current.commands) == saved["commands"]


@pytest.mark.parametrize("revision", ["legbot_terrain_tasks", "legbot_v3_speed_curriculum"])
def test_v9_archived_legbot_replays_three_values_but_cannot_train_as_dog27(
        actual_config_module, cpu_task_registry, tmp_path, revision):
    import torch
    from experiments.common import inference_experiment_config
    from legged_gym.scripts.export_nezha_moe_cts import export
    from test_g12_v9_rewards import LEGACY_TASK_NAMES, apply_legbot_snapshot
    from test_high_platform_training import CpuPlatformEnv

    group = get_experiment("g12_v9")
    current = clone_config(actual_config_module.NezhaMoECTSCfg())
    group.configure_environment(current)
    previous = clone_config(actual_config_module.NezhaMoECTSCfg())
    apply_legbot_snapshot(previous)
    if revision == "legbot_terrain_tasks":
        previous.commands.curriculum_profile = revision
    settings = dict(runner_config(), seed=42)
    settings["policy"].update(group.POLICY)
    settings["runner"].update(group.RUNNER)
    path = tmp_path / "legbot.pt"
    target = train_namespace(settings, path)
    settings["policy"]["critic_task_count"] = 3
    settings["runner"].update(experiment_revision=revision, critic_task_names=LEGACY_TASK_NAMES)
    source = MoECTSOnPolicyRunner(CpuPlatformEnv(previous), settings)
    source.save(path)

    checkpoint = load_cts_checkpoint(path)
    task, policy = inference_experiment_config(group.KEY, checkpoint)
    assert task == group.TASK_NAME and policy["critic_task_count"] == 3
    assert group.POLICY["critic_task_count"] == 2
    replay = copy.deepcopy(current)
    cpu_task_registry.restore_environment_config(replay, checkpoint["environment_config"])
    assert config_dict(cpu_task_registry, replay) == config_dict(cpu_task_registry, previous)
    student = tmp_path / "student.pt"
    export(SimpleNamespace(checkpoint=path, output=student, run=None),
           expected_policy=group.POLICY, experiment_key=group.KEY)
    deployed = torch.jit.load(str(student))
    assert deployed.get_critic_task_count() == 3
    probe = torch.randn(5, source.env.num_obs)
    torch.testing.assert_close(deployed(probe), source.alg.actor_critic.act_inference(probe))

    cpu_task_registry.register(group.TASK_NAME, CpuPlatformEnv, current, target)
    with pytest.raises(ValueError, match="earlier revision"):
        cpu_task_registry.make_env(group.TASK_NAME, args=restore_args("resume", path))
    with pytest.raises(ValueError, match="cannot discard a trained task value head"):
        cpu_task_registry.make_env(group.TASK_NAME, args=restore_args("init_from", path))
