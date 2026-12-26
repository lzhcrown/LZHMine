"""Portable checkpoint assets and unambiguous comparison-group resumes."""

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.g12_v1 import maneuver as maneuver_v1
from experiments.g12_v2 import genesis as genesis_v2
from experiments.g12_v4.config import set_target_height
from experiments.registry import clone_config, get_experiment
from legged_gym.terrains.wf import terrain_level_count
from rsl_rl.runners.on_policy_runner_cts import MoECTSOnPolicyRunner
from rsl_rl.utils.cts_checkpoint import load_cts_checkpoint, validate_cts_checkpoint
from test_cts_experiments import MANEUVER_THRESHOLDS, actual_config_module, config_dict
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


@pytest.mark.parametrize("target_key", ["g7_v2", "g12_v1"])
def test_resume_rejects_retired_platform_checkpoint_with_compatible_policy(cpu_task_registry, target_key):
    group = get_experiment(target_key)
    target = all_moe_config()
    target["policy"].update(group.POLICY)
    target["runner"].update(group.RUNNER)
    checkpoint = {"policy_config": target["policy"], "train_config": {"runner": {"experiment_key": "g12_v2"}}}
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
    from experiments.registry import validate_experiment_revision

    # The retired mixed-course v6 used the same observation and policy layouts as v4.
    experiment = get_experiment("g12_v4")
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
    with pytest.raises(ValueError, match="earlier revision"):
        validate_experiment_revision("g12_v6", checkpoint, allow_archived=True)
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
    get_experiment("g12_v4").configure_environment(old)
    saved = config_dict(cpu_task_registry, old)
    saved["rewards"]["platform_scales"]["run_still"] = run_still
    if hip_scale is not None:
        saved["rewards"]["scales"].update(action_rate=-.01, smoothness=-.01, hip_action_smoothness=hip_scale)
    if caps is None:
        saved["terrain"].pop("terrain_max_levels", None)
    else:
        saved["terrain"]["terrain_max_levels"] = caps

    target = clone_config(actual_config_module.NezhaMoECTSCfg())
    get_experiment("g12_v5").configure_environment(target)
    kinds = ("stairs_up", "stairs_down", "gravel", "rubble")
    assert [terrain_level_count(target.terrain, kind) for kind in kinds] == [16, 16, 11, 11]
    assert target.rewards.scales.hip_action_smoothness == -.01
    assert target.rewards.platform_scales["smoothness"] == -.01
    cpu_task_registry.restore_environment_config(target, saved)
    assert [terrain_level_count(target.terrain, kind) for kind in kinds] == counts
    assert getattr(target.rewards.scales, "hip_action_smoothness", None) == hip_scale
    assert target.rewards.platform_scales == saved["rewards"]["platform_scales"]


def configure_previous_v1(cfg):
    maneuver_v1.configure_environment(cfg)
    for field in MANEUVER_THRESHOLDS:
        delattr(cfg.commands, field)
    del cfg.rewards.maneuver_overrides
    cfg.rewards.maneuver_contact_loss_scale = .25
    cfg.rewards.platform_scales.update(action_rate=-.015, smoothness=-.015)
    vars(cfg.rewards.scales).update(
        lin_vel_z=-.8, action_rate=-.01, smoothness=-.01, wheel_vel_penalty=-.02,
        maneuver_orientation=-.05, maneuver_ang_vel_xy=-.03, maneuver_step=.04)


@pytest.mark.parametrize(("source", "target"), [
    ("g12_v1", "g12_v9"), ("g12_v9", "g12_v1"),
    ("g12_v2", "g12_v12"), ("g12_v12", "g12_v2"),
    ("g12_v8", "g12_v9"), ("g12_v9", "g12_v8"),
    ("g12_v9", "g12_v11"), ("g12_v11", "g12_v9"),
    ("g12_v9", "g12_v12"), ("g12_v12", "g12_v9"),
    ("g12_v4", "g12_v11"), ("g12_v11", "g12_v4"),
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
    get_experiment("g12_v8").configure_environment(previous)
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


def configure_previous_v2(cfg):
    """Recreate the last dual-value v2 (v1_genesis_maneuver_gait) for replay tests."""
    configure_previous_v1(cfg)
    cfg.rewards.scales.maneuver_foot_height = .12
    cfg.rewards.scales.maneuver_contact_timing = .08
    cfg.rewards.maneuver_gait = dict(
        frequency_hz=1.25, swing_time_s=.16, height_m=.035, height_sigma_m=.015,
        initial_scale=.5, ramp_steps=24000)


def configure_previous_v7(cfg):
    """Recreate the archived dual-value v7 with the high-frequency tilt penalty."""
    get_experiment("g12_v6").configure_environment(cfg)
    cfg.rewards.scales.maneuver_tilt_high_freq = -.2
    cfg.rewards.maneuver_tilt_cutoff_hz = 3.


def test_v7_tilt_checkpoint_replays_original_settings_and_can_initialize_reserved_training(
        actual_config_module, cpu_task_registry, monkeypatch, tmp_path):
    import torch
    from experiments.registry import validate_archived_checkpoint
    from legged_gym.scripts.export_nezha_moe_cts import export
    from test_high_platform_training import CpuPlatformEnv

    group = get_experiment("g12_v7")
    previous = clone_config(actual_config_module.NezhaMoECTSCfg())
    configure_previous_v7(previous)
    current = clone_config(actual_config_module.NezhaMoECTSCfg())
    group.configure_environment(current)
    settings = dict(runner_config(), seed=42)
    settings["policy"].update(group.POLICY)
    settings["runner"].update(group.RUNNER)
    path = tmp_path / "tilt.pt"
    target = train_namespace(settings, path)
    settings["policy"]["critic_task_count"] = 2
    settings["runner"]["experiment_revision"] = "v6_maneuver_tilt_high_freq"
    source = MoECTSOnPolicyRunner(CpuPlatformEnv(previous), settings)
    source.save(path)

    checkpoint = load_cts_checkpoint(path)
    validate_archived_checkpoint(group.KEY, checkpoint)
    replay = copy.deepcopy(current)
    cpu_task_registry.restore_environment_config(replay, checkpoint["environment_config"])
    assert config_dict(cpu_task_registry, replay) == config_dict(cpu_task_registry, previous)
    assert not hasattr(replay.commands, "maneuver_reserved_only")
    assert replay.rewards.scales.maneuver_tilt_high_freq == -.2
    student = tmp_path / "student.pt"
    export(SimpleNamespace(checkpoint=path, output=student, run=None),
           expected_policy=group.POLICY, experiment_key=group.KEY)
    assert torch.jit.load(str(student)).get_critic_task_count() == 2

    monkeypatch.setattr(sys.modules[type(cpu_task_registry).__module__], "parse_sim_params", lambda *_: None)
    cpu_task_registry.register(group.TASK_NAME, CpuPlatformEnv, current, target)
    with pytest.raises(ValueError, match="earlier revision"):
        cpu_task_registry.make_env(group.TASK_NAME, args=restore_args("resume", path))
    args = restore_args("init_from", path)
    env, _ = cpu_task_registry.make_env(group.TASK_NAME, args=args)
    warm, _ = cpu_task_registry.make_alg_runner(env, group.TASK_NAME, args=args, log_root=None)
    assert warm.cfg["experiment_revision"] == "v8_reserved_maneuvers"
    assert env.cfg.commands.maneuver_reserved_only
    assert not hasattr(env.cfg.rewards.scales, "maneuver_tilt_high_freq")
    assert warm.policy_config["critic_task_count"] == 3
    for suffix in ("weight", "bias"):
        key = "critic.moe.experts.experts." + suffix
        old = source.alg.actor_critic.state_dict()[key].unflatten(0, (-1, 2))
        new = warm.alg.actor_critic.state_dict()[key].unflatten(0, (-1, 3))
        torch.testing.assert_close(new, old[:, [0, 1, 0]])


@pytest.mark.parametrize(("key", "revision"), [
    ("g12_v1", "v3_slope_maneuver_ordinary_smoothing_0p01"),
    ("g12_v1", "v8_matched_rewards_dual_critic"),
    ("g12_v1", "v8_matched_dual_step_0p15"),
    ("g12_v1", "dual_maneuver_smoothing_0p015"),
    ("g12_v8", "v1_three_task_maneuver_critic"),
    ("g12_v8", "v1_three_task_step_0p15"),
    ("g12_v8", "three_task_maneuver_smoothing_0p015"),
])
def test_earlier_maneuver_settings_can_be_replayed_but_not_resumed(
        actual_config_module, cpu_task_registry, key, revision):
    group = get_experiment(key)
    target = clone_config(actual_config_module.NezhaMoECTSCfg())
    group.configure_environment(target)
    previous = clone_config(actual_config_module.NezhaMoECTSCfg())
    (maneuver_v1 if key == "g12_v1" else group).configure_environment(previous)
    saved = config_dict(cpu_task_registry, previous)
    for field in MANEUVER_THRESHOLDS:
        del saved["commands"][field]
    if revision == "v3_slope_maneuver_ordinary_smoothing_0p01":
        previous = clone_config(actual_config_module.NezhaMoECTSCfg())
        configure_previous_v1(previous)
        saved = config_dict(cpu_task_registry, previous)
    elif revision not in ("dual_maneuver_smoothing_0p015", "three_task_maneuver_smoothing_0p015"):
        rewards = saved["rewards"]
        rewards["scales"].update(action_rate=-.015, smoothness=-.015)
        rewards["platform_scales"].update(action_rate=-.015, smoothness=-.015)
        costs = rewards["maneuver_scales"] if key == "g12_v8" else rewards["maneuver_overrides"]
        costs.update(action_rate=-.01, smoothness=-.01)
        if revision in ("v8_matched_rewards_dual_critic", "v1_three_task_maneuver_critic"):
            rewards["maneuver_contact_loss_scale"] = .25
            rewards["scales"]["wheel_vel_penalty"] = -.02
            maneuver = rewards["maneuver_scales"] if key == "g12_v8" else rewards["scales"]
            maneuver.update(wheel_vel_penalty=-.02, maneuver_orientation=-.10,
                            maneuver_ang_vel_xy=-.05, maneuver_step=.10)
    cpu_task_registry.restore_environment_config(target, saved)
    assert not any(hasattr(target.commands, field) for field in MANEUVER_THRESHOLDS)
    assert hasattr(target.rewards, "maneuver_overrides") == ("maneuver_overrides" in saved["rewards"])
    assert config_dict(cpu_task_registry, target) == saved

    config = all_moe_config()
    config["policy"].update(group.POLICY)
    config["runner"].update(group.RUNNER)
    runner = dict(group.RUNNER, experiment_revision=revision)
    checkpoint = {"policy_config": config["policy"], "train_config": {"runner": runner}, "environment_config": saved}
    with pytest.raises(ValueError, match="earlier revision"):
        cpu_task_registry._validate_experiment_checkpoint(train_namespace(config, "unused.pt"), checkpoint)


def configure_archived_v2(cfg):
    get_experiment("g12_v4").configure_environment(cfg)
    set_target_height(cfg, .52)
    cfg.rewards.platform_scales["run_still"] = -.06


@pytest.mark.parametrize("revision", [
    "m20_posture_1p2", "v4_thigh_calf_smoothness_platform_collision",
    "v4_thigh_calf_smoothness_wheel_0p02", "v5_thigh_calf_smoothness_wheel_0p02",
    "v6_turn_orientation_maneuver_ang_vel_xy", "v1_genesis_maneuver_gait",
])
def test_prior_v2_snapshot_restores_its_original_rewards(actual_config_module, cpu_task_registry, revision):
    old = clone_config(actual_config_module.NezhaMoECTSCfg())
    if revision == "v1_genesis_maneuver_gait":
        configure_previous_v2(old)
    elif revision == "m20_posture_1p2":
        configure_archived_v2(old)
    elif revision == "v6_turn_orientation_maneuver_ang_vel_xy":
        get_experiment("g12_v6").configure_environment(old)
        old.rewards.scales.turn_in_place_orientation = -.1
        old.rewards.scales.maneuver_ang_vel_xy = -.1
    else:
        base = "g12_v5" if revision == "v5_thigh_calf_smoothness_wheel_0p02" else "g12_v4"
        get_experiment(base).configure_environment(old)
        old.rewards.scales.thigh_calf_action_smoothness = -.006
        old.rewards.platform_scales["collision"] = -1.5
        if revision.endswith("_wheel_0p02"):
            old.rewards.scales.wheel_vel_penalty = -.02
    saved = config_dict(cpu_task_registry, old)
    for group in (genesis_v2, get_experiment("g12_v2")):
        target = clone_config(actual_config_module.NezhaMoECTSCfg())
        group.configure_environment(target)
        if group is genesis_v2:
            assert target.rewards.genesis_maneuver and target.rewards.maneuver_scales
        else:
            assert target.rewards.dog27 and target.rewards.scales.base_height == -10.
        assert not hasattr(target.rewards, "maneuver_gait")
        cpu_task_registry.restore_environment_config(target, saved)
        assert not hasattr(target.rewards, "genesis_maneuver")
        assert not hasattr(target.rewards, "maneuver_scales")
        assert not hasattr(target.rewards, "dog27")
        assert config_dict(cpu_task_registry, target) == saved


@pytest.mark.parametrize(("archive", "revision", "adapter"), [
    (maneuver_v1, "dual_maneuver_thresholds_0p10", None),
    (genesis_v2, "v8_genesis_maneuver", None),
    (genesis_v2, "v8_genesis_nezha", "nezha"),
    (genesis_v2, "v8_genesis_nezha_raw", "nezha_raw"),
    (genesis_v2, "v8_genesis_nezha_raw_reserved", "nezha_raw"),
])
def test_maneuver_snapshot_replay_export_and_warm_start_into_height_course(
        actual_config_module, cpu_task_registry, monkeypatch, tmp_path, archive, revision, adapter):
    import torch
    from legged_gym.scripts.export_nezha_moe_cts import export
    from test_cts_runner import assert_nested_equal
    from test_g12_v2_genesis import restore_normalized, restore_reference
    from test_high_platform_training import CpuPlatformEnv

    group = get_experiment(archive.KEY)
    current = clone_config(actual_config_module.NezhaMoECTSCfg())
    group.configure_environment(current)
    legacy = clone_config(actual_config_module.NezhaMoECTSCfg())
    archive.configure_environment(legacy)
    previous = copy.deepcopy(legacy)
    if revision == "v8_genesis_maneuver":
        restore_reference(previous)
    elif adapter == "nezha":
        restore_normalized(previous)
    elif revision == "v8_genesis_nezha_raw":
        del previous.commands.maneuver_reserved_only
    settings = dict(runner_config(), seed=42)
    settings["policy"].update(group.POLICY)
    settings["runner"].update(group.RUNNER)
    path = tmp_path / (revision + ".pt")
    target = train_namespace(settings, path)
    settings["policy"].update(archive.POLICY)
    settings["runner"].update(archive.RUNNER)
    legacy_target = train_namespace(settings, path)
    settings["runner"]["experiment_revision"] = revision
    source = MoECTSOnPolicyRunner(CpuPlatformEnv(previous), settings)
    source.save(path)

    replay = copy.deepcopy(current)
    cpu_task_registry.restore_environment_config(replay, load_cts_checkpoint(path)["environment_config"])
    assert config_dict(cpu_task_registry, replay) == config_dict(cpu_task_registry, previous)
    assert hasattr(replay.commands, "maneuver_reserved_only") == (revision == genesis_v2.REVISION)
    if archive is genesis_v2:
        assert replay.rewards.genesis_maneuver.get("adapter") == adapter
    else:
        assert replay.rewards.maneuver_overrides == dict(lin_vel_z=-.8, action_rate=-.015, smoothness=-.015)
        assert not hasattr(replay.rewards, "maneuver_scales")
    student = tmp_path / "student.pt"
    export(SimpleNamespace(checkpoint=path, output=student, run=None),
           expected_policy=group.POLICY, experiment_key=group.KEY)
    deployed = torch.jit.load(str(student))
    assert deployed.get_critic_task_count() == (3 if archive is genesis_v2 else 2)
    probe = torch.randn(5, source.env.num_obs)
    torch.testing.assert_close(deployed(probe), source.alg.actor_critic.act_inference(probe))

    monkeypatch.setattr(sys.modules[type(cpu_task_registry).__module__], "parse_sim_params", lambda *_: None)
    cpu_task_registry.register(group.TASK_NAME, CpuPlatformEnv, current, target)
    with pytest.raises(ValueError, match="earlier revision"):
        cpu_task_registry.make_env(group.TASK_NAME, args=restore_args("resume", path))
    args = restore_args("init_from", path)
    if archive is genesis_v2:
        with pytest.raises(ValueError, match="cannot discard a trained task value head"):
            cpu_task_registry.make_env(group.TASK_NAME, args=args)
        # Historical three-head transfers still work within the Genesis family.
        cpu_task_registry.register(group.TASK_NAME, CpuPlatformEnv, legacy, legacy_target)
    env, _ = cpu_task_registry.make_env(group.TASK_NAME, args=args)
    warm, _ = cpu_task_registry.make_alg_runner(env, group.TASK_NAME, args=args, log_root=None)
    if archive is genesis_v2:
        assert warm.cfg["experiment_revision"] == "v8_genesis_nezha_raw_reserved"
        assert warm.env.cfg.commands.maneuver_reserved_only is True
        assert warm.env.cfg.rewards.genesis_maneuver == legacy.rewards.genesis_maneuver
        assert warm.env.cfg.rewards.genesis_maneuver["adapter"] == "nezha_raw"
    else:
        assert warm.cfg["experiment_revision"] == "v9_dog27_base_height_0p53"
        assert warm.env.cfg.rewards.scales.base_height == -10.
        assert not hasattr(warm.env.cfg.rewards, "maneuver_overrides")
    assert_nested_equal(warm.alg.actor_critic.state_dict(), source.alg.actor_critic.state_dict())


@pytest.mark.parametrize("revision", ["posture", "threshold", "all_speeds", "body_collision"])
def test_prior_v3_snapshot_replays_its_original_rewards(actual_config_module, cpu_task_registry, revision):
    old = clone_config(actual_config_module.NezhaMoECTSCfg())
    if revision == "posture":
        configure_archived_v2(old)
        old.rewards.platform_scales["run_still"] = -.10
    else:
        get_experiment("g12_v3").configure_environment(old)
        old.rewards.scales.wheel_vel_penalty = -.04
        old.rewards.scales.action_rate = old.rewards.scales.smoothness = -.15
        old.rewards.scales.hip_action_smoothness = -.10
        old.rewards.platform_scales.update(smoothness=-.15, action_rate=-.15)
        if revision != "body_collision":
            for region in ("trunk", "hip", "thigh", "calf"):
                del old.rewards.platform_scales[f"collision_{region}"]
            old.rewards.platform_scales["collision"] = -1.
        if revision == "threshold":
            del old.rewards.wheel_stop_penalty_all_speeds
            old.rewards.wheel_stop_speed_threshold = .1
    saved = config_dict(cpu_task_registry, old)
    target = clone_config(actual_config_module.NezhaMoECTSCfg())
    get_experiment("g12_v3").configure_environment(target)
    assert target.rewards.wheel_stop_penalty_all_speeds is True
    cpu_task_registry.restore_environment_config(target, saved)
    assert config_dict(cpu_task_registry, target) == saved
