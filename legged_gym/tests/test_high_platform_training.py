"""Platform initialization and mixed WF command integration without Isaac Gym."""

import json
import sys
from argparse import Namespace

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from experiments.common import inference_experiment_config
from experiments.g12_v1 import maneuver as maneuver_v1
from experiments.wf_platform import configure_environment as configure_wf_platform
from experiments.registry import (
    G12_V13_ABLATION_KEYS, PLATFORM_V1_EXPERIMENT, clone_config, configure_experiment, get_experiment,
    validate_experiment_revision,
)
from legged_gym.scripts.export_nezha_moe_cts import export
from legged_gym.terrains.platform_rewards import (
    platform_reward_scales, platform_v1_reward_scales, platform_v2_reward_scales,
)
from rsl_rl.modules.frozen_terrain_encoder import TerrainEncoder, terrain_encoder_checkpoint
from rsl_rl.runners.on_policy_runner_cts import MoECTSOnPolicyRunner
from rsl_rl.utils.cts_checkpoint import load_cts_checkpoint, policy_from_checkpoint, validate_checkpoint_policy
from rsl_rl.utils.cts_observations import add_skill_id, default_observation_config, observation_dimensions
from rsl_rl.utils.wf_curriculum import WFCurriculum
from test_cts_checkpoint_restoration import (
    configure_archived_v2, configure_previous_v1, configure_previous_v2, restore_args,
)
from test_cts_experiments import MANEUVER_THRESHOLDS, actual_config_module, config_dict
from test_cts_initialization import all_moe_config
from test_cts_runner import FakeVectorEnv, cpu_task_registry
from test_platform_rewards import robot
from test_wf_curriculum import make_env


class CpuPlatformEnv(FakeVectorEnv):
    def __init__(self, cfg, **kwargs):
        schema = cfg.env.observation_config
        if schema is not None:
            self.num_one_step_obs, self.num_obs, self.num_privileged_obs = observation_dimensions(schema)
        super().__init__()
        if schema is not None:
            self.observation_config = schema
        self.cfg = cfg
        self.dt = cfg.sim.dt * cfg.control.decimation
        self.high_platform_mask = torch.arange(self.num_envs) % 2 == 0

    def get_critic_task_ids(self):
        return self.high_platform_mask.long().masked_fill(torch.arange(self.num_envs) % 4 == 1, 2)


def teacher_skill_environment(actual_config_module):
    cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    configure_wf_platform(cfg)
    schema = add_skill_id(default_observation_config(), privileged_only=True)
    cfg.env.observation_config = schema
    current, history, privileged = observation_dimensions(schema)
    cfg.env.num_one_step_observations, cfg.env.num_observations = current, history
    cfg.env.num_one_step_privileged_obs = cfg.env.num_privileged_obs = privileged
    return cfg


def stage_one_artifact(tmp_path):
    path = tmp_path / "terrain_encoder.pt"
    torch.save(terrain_encoder_checkpoint(TerrainEncoder()), path)
    return str(path)


@pytest.mark.parametrize("field,change", [
    ("skill_id", {"noise": .1}),
    ("height_scan", {"name": "wrong_map"}),
])
def test_archived_task_critic_rejects_same_width_checkpoint_with_wrong_teacher_inputs(field, change):
    policy = dict(get_experiment(PLATFORM_V1_EXPERIMENT).POLICY, num_critic_obs=296,
                  observation_dims=[3, 3, 3, 16, 16, 16], critic_type="task_mlp", critic_expert_num=0)
    schema = add_skill_id(default_observation_config(), privileged_only=True)
    term = next(term for term in schema["privileged_terms"] if term["name"] == field)
    term.update(change)
    assert observation_dimensions(schema) == (57, 228, 296)
    with pytest.raises(ValueError, match=field):
        validate_checkpoint_policy({"policy_config": policy, "observation_config": schema}, policy)


@pytest.mark.parametrize(("key", "tasks"), [
    ("g12_v1", ("ordinary", "high_platform")),
    ("g12_v2", ("ordinary", "high_platform")),
    ("g12_v8", ("ordinary", "high_platform", "maneuver")),
    ("g12_v9", ("ordinary", "high_platform")),
    ("g12_v10", ("ordinary", "high_platform")),
    ("g12_v11", ("ordinary", "high_platform")),
    ("g12_v12", ("ordinary", "high_platform")),
    ("g12_v13", ("ordinary", "high_platform")),
    *((key, ("ordinary", "high_platform")) for key in G12_V13_ABLATION_KEYS),
])
def test_from_scratch_logs_only_the_configured_terrain_values(
        tmp_path, monkeypatch, actual_config_module, cpu_task_registry, key, tasks):
    group = get_experiment(key)
    env_cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    group.configure_environment(env_cfg)
    train_cfg = configure_experiment(actual_config_module.NezhaMoECTSCfgPPO(), group.KEY)
    for name in ("actor", "critic", "teacher_encoder", "student_encoder"):
        setattr(train_cfg.policy, name + "_hidden_dims", [16, 8])
    train_cfg.runner.wandb_enabled = False
    cpu_task_registry.register(group.TASK_NAME, CpuPlatformEnv, env_cfg, train_cfg)
    monkeypatch.setattr(sys.modules[type(cpu_task_registry).__module__], "parse_sim_params", lambda *_: None)
    args = restore_args("from_scratch", None)
    args.from_scratch = True
    args.num_envs = CpuPlatformEnv.num_envs
    env, _ = cpu_task_registry.make_env(group.TASK_NAME, args=args)
    runner, _ = cpu_task_registry.make_alg_runner(env, group.TASK_NAME, args=args, log_root=str(tmp_path))
    assert runner.initialization is None
    runner.learn(1)
    events = EventAccumulator(runner.log_dir).Reload()
    tags = {tag for tag in events.Tags()["scalars"] if tag.startswith("Value/") and tag.endswith("/samples")}
    assert tags == {f"Value/{name}/samples" for name in tasks}
    labels = env.get_critic_task_ids() if len(tasks) == 3 else env.high_platform_mask.long()
    for index, name in enumerate(tasks):
        samples = (labels == index).sum().item() * runner.num_steps_per_env
        assert events.Scalars(f"Value/{name}/samples")[-1].value == samples
    if key in ("g12_v13", *G12_V13_ABLATION_KEYS):
        # Follow the evaluation loader, including the environment saved by the training entry point.
        path = tmp_path / "model_1.pt"
        runner.save(path)
        checkpoint = load_cts_checkpoint(path)
        task, expected = inference_experiment_config(key, checkpoint)
        validate_checkpoint_policy(checkpoint, expected, inference=True)
        cfg, _ = cpu_task_registry.get_cfgs(task)
        cpu_task_registry.restore_environment_config(cfg, checkpoint["environment_config"])
        assert cfg.env.num_privileged_obs == 316
        assert cfg.env.observation_config == checkpoint["observation_config"]
        policy = policy_from_checkpoint(checkpoint)
        with torch.inference_mode():
            actions = policy.act_inference(env.get_observations())
            assert actions.shape == (env.num_envs, env.num_actions)
            assert torch.isfinite(actions).all()


@pytest.mark.parametrize(("key", "source_key"), [
    ("g12_v1", "g12_v9"), ("g12_v2", "g12_v12"),
    ("g7_v2", None), (PLATFORM_V1_EXPERIMENT, "g12_v3"),
    ("g12_v4", "g12_v2"), ("g12_v2", "g12_v4"), ("g12_v5", "g12_v4"), ("g12_v3", "g12_v5"),
    ("g12_v6", "g12_v5"), ("g12_v7", "g12_v6"), ("g12_v2", "g12_v6"),
    ("g12_v1", "g12_v1"), ("g12_v2", "g12_v1"), ("g12_v8", "g12_v1"), ("g12_v8", "g12_v3"),
    ("g12_v2", "g12_v2"), ("g12_v2", "g12_v7"), ("g12_v2", "g12_v8"), ("g12_v7", "g12_v8"),
    ("g12_v9", "g12_v11"), ("g12_v10", "g12_v4"), ("g12_v11", "g12_v4"), ("g12_v12", "g12_v9"),
    ("g12_v13", "g12_v12"),
])
def test_compatible_warm_start_retains_target_terrain_commands_rewards_and_policy(
        tmp_path, monkeypatch, actual_config_module, cpu_task_registry, key, source_key):
    source_cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    if key == source_key == "g12_v1":
        configure_previous_v1(source_cfg)
    elif source_key == "g12_v1" and key == "g12_v8":
        maneuver_v1.configure_environment(source_cfg)
    elif key == source_key == "g12_v2":
        configure_previous_v2(source_cfg)
    elif source_key == "g12_v2":
        configure_archived_v2(source_cfg)
    elif source_key is not None:
        get_experiment(source_key).configure_environment(source_cfg)
    source_cfg.rewards.scales.stand_still = -3.1  # distinguish the restored source settings
    source_train = actual_config_module.NezhaMoECTSCfgPPO()
    if source_key is not None:
        source_train = configure_experiment(source_train, source_key)
    source_settings = config_dict(cpu_task_registry, source_train)
    if key == source_key == "g12_v1":
        source_settings["runner"]["experiment_revision"] = "v3_slope_maneuver_ordinary_smoothing_0p01"
    elif source_key == "g12_v1" and key == "g12_v8":
        source_settings["runner"].update(maneuver_v1.RUNNER)
    elif source_key == "g12_v2":
        source_settings["runner"]["experiment_revision"] = (
            "v1_genesis_maneuver_gait" if key == "g12_v2" else "m20_posture_1p2")
        source_settings["policy"]["critic_task_count"] = 2
    for section, overrides in all_moe_config().items():
        if isinstance(overrides, dict):
            source_settings[section].update(overrides)
    source_settings["policy"].pop("residual_hidden_dims")
    source = MoECTSOnPolicyRunner(CpuPlatformEnv(source_cfg), source_settings)
    path = tmp_path / "source.pt"
    source.save(path)
    if source_key is None:
        # Exercise the on-disk schema from before the extension and platform split.
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        saved_terrain = checkpoint["environment_config"]["terrain"]
        saved_terrain["num_rows"] = 10
        saved_terrain.pop("difficulty_reference_rows", None)
        for kind in ("platform_pit", "platform_block"):
            saved_terrain["wf_sub_terrains"].pop(kind)
            checkpoint["environment_config"]["commands"]["wf_settings"]["terrain_max_command_ranges"].pop(kind)
        saved_terrain["wf_sub_terrains"]["obstacles"] = dict(
            proportion=.20, slope_threshold=.25, obstacle_height_mode="choice",
            obstacle_width_range=[1., 2.], obstacle_height_range=[.05, .275],
            num_obstacles=20, platform_width=3.,
        )
        torch.save(checkpoint, path)

    group = get_experiment(key)
    env_cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    group.configure_environment(env_cfg)
    train_cfg = configure_experiment(actual_config_module.NezhaMoECTSCfgPPO(), key)
    cpu_task_registry.register(group.TASK_NAME, CpuPlatformEnv, env_cfg, train_cfg)
    registry_module = sys.modules[type(cpu_task_registry).__module__]
    monkeypatch.setattr(registry_module, "parse_sim_params", lambda *args: None)
    args = restore_args("init_from", path)
    if key in ("g12_v1", "g12_v2", "g12_v9", "g12_v10", "g12_v11", "g12_v12", "g12_v13"):
        # Matching parameter shapes do not make task-specific checkpoints interchangeable.
        with pytest.raises(ValueError, match="earlier revision|same experiment_key"):
            cpu_task_registry._validate_experiment_checkpoint(
                train_cfg, torch.load(path, map_location="cpu", weights_only=False))
    if key == "g12_v2" and source_key in ("g12_v7", "g12_v8"):
        with pytest.raises(ValueError, match="cannot discard a trained task value head"):
            cpu_task_registry.make_env(group.TASK_NAME, args=args)
        return
    env, restored = cpu_task_registry.make_env(group.TASK_NAME, args=args)
    if key == source_key == "g12_v2":
        # The current v2 export entry point must also handle archived dual critics.
        artifact = tmp_path / "archived_student.pt"
        export(Namespace(checkpoint=path, output=artifact, run=None), expected_policy=group.POLICY, experiment_key=key)
        archived = torch.jit.load(str(artifact))
        assert archived.get_critic_task_count() == 2
        inputs = torch.randn(5, source.env.num_obs)
        torch.testing.assert_close(archived(inputs), source.alg.actor_critic.act_inference(inputs))
    if key == "g12_v3":
        assert source_cfg.rewards.scales.wheel_vel_penalty == -.01
        assert restored.rewards.scales.wheel_vel_penalty == -.03
        assert restored.rewards.wheel_stop_penalty_all_speeds is True
        assert restored.rewards.scales.hip_action_smoothness == -.01
        expected_platform = dict(source_cfg.rewards.platform_scales, smoothness=-.015, action_rate=-.015,
                                 collision_trunk=-2., collision_hip=-2., collision_thigh=-1.5, collision_calf=-1.5)
        del expected_platform["collision"]
        assert restored.rewards.platform_scales == expected_platform
    if key == "g12_v4":
        assert source_cfg.env.observation_config["height_command"]["default_m"] == .52
        assert restored.rewards.base_height_target == restored.rewards.platform_base_height_target == .53
        assert restored.commands.ranges.range_height == [.53, .53]
        assert env.observation_config["height_command"] == {"range_m": [.40, .62], "default_m": .53}
        with monkeypatch.context() as change:
            change.setitem(env.observation_config["height_command"], "range_m", [.40, .65])
            with pytest.raises(ValueError, match="Initialization observation schema"):
                cpu_task_registry.make_alg_runner(env, group.TASK_NAME, args=args, log_root=None)
    if key == "g12_v5":
        assert "smoothness" not in source_cfg.rewards.platform_scales
        assert restored.rewards.platform_scales == dict(source_cfg.rewards.platform_scales, smoothness=-.01)
        assert restored.rewards.scales.hip_action_smoothness == -.01
        assert getattr(source_cfg.rewards.scales, "hip_action_smoothness", 0.) == 0.
        assert config_dict(cpu_task_registry, restored.terrain) == config_dict(cpu_task_registry, source_cfg.terrain)
    if key == "g12_v6":
        assert not hasattr(source_cfg.rewards.scales, "thigh_calf_action_smoothness")
        assert source_cfg.rewards.scales.wheel_vel_penalty == -.01
        assert restored.rewards.scales.wheel_vel_penalty == -.02
        assert restored.rewards.scales.thigh_calf_action_smoothness == -.006
        assert restored.rewards.scales.hip_action_smoothness == -.01
        assert restored.rewards.platform_scales == dict(source_cfg.rewards.platform_scales, collision=-1.5)
    if key == "g12_v7":
        assert not getattr(source_cfg.commands, "maneuver_reserved_only", False)
        assert restored.commands.maneuver_reserved_only is True
        assert not hasattr(restored.rewards.scales, "maneuver_tilt_high_freq")
    if key in ("g12_v1", "g12_v2"):
        base = "v9" if key == "g12_v1" else "v12"
        baseline = clone_config(actual_config_module.NezhaMoECTSCfg())
        get_experiment("g12_" + base).configure_environment(baseline)
        assert train_cfg.runner.experiment_revision == f"{base}_dog27_base_height_0p53"
        assert restored.rewards.base_height_target == restored.rewards.platform_base_height_target == .53
        assert restored.rewards.scales.base_height == restored.rewards.platform_scales["base_height"] == -10.
        baseline.rewards.scales.base_height = -10.
        for section in ("terrain", "commands", "rewards"):
            assert config_dict(cpu_task_registry, getattr(restored, section)) == config_dict(
                cpu_task_registry, getattr(baseline, section))
    if key == PLATFORM_V1_EXPERIMENT:
        if source_key == "g12_v3":
            assert source_cfg.rewards.scales.lin_vel_z == -.5
            assert source_cfg.rewards.wheel_stop_penalty_all_speeds is True
        elif source_key == "g12_v1":
            assert source_cfg.rewards.scales.lin_vel_z == -.8
            assert source_cfg.rewards.scales.maneuver_step == .04
            assert source_cfg.rewards.scales.wheel_vel_penalty == -.02
            assert source_cfg.rewards.maneuver_contact_loss_scale == .25
    if key == "g12_v8":
        assert restored.rewards.scales.lin_vel_z == -.5
        assert restored.rewards.scales.action_rate == restored.rewards.scales.smoothness == -.01
        assert restored.rewards.wheel_stop_penalty_all_speeds is False
        assert restored.rewards.maneuver_contact_loss_scale == .20
        assert restored.rewards.scales.wheel_vel_penalty == -.03
        maneuver = restored.rewards.maneuver_scales
        assert maneuver["action_rate"] == maneuver["smoothness"] == -.015
        assert maneuver["wheel_vel_penalty"] == -.03
        assert maneuver["maneuver_step"] == .15
        assert maneuver["maneuver_orientation"] == -.20
        assert maneuver["maneuver_ang_vel_xy"] == -.08
        assert restored.commands.turn_in_place_ratio == restored.commands.lateral_ratio == .10
        for field, threshold in MANEUVER_THRESHOLDS.items():
            assert getattr(restored.commands, field) == threshold
        assert restored.rewards.platform_scales == dict(
            source_cfg.rewards.platform_scales, action_rate=-.01, smoothness=-.01,
            collision_trunk=-1.8, collision_hip=-1.8)
    for section in ("terrain", "commands", "rewards"):
        assert config_dict(cpu_task_registry, getattr(restored, section)) == config_dict(
            cpu_task_registry, getattr(env_cfg, section))

    target, _ = cpu_task_registry.make_alg_runner(env, group.TASK_NAME, args=args, log_root=None)
    three_values = ("g12_v7", "g12_v8")
    dual_values = ("g12_v1", "g12_v2", "g12_v9", "g12_v10", "g12_v11", "g12_v12", "g12_v13")
    expected_counts = {"g7_v2": 1, **dict.fromkeys(three_values, 3)}
    assert target.policy_config["critic_task_count"] == expected_counts.get(key, 2)
    if key in ("g12_v1", "g12_v2", "g12_v9", "g12_v12", "g12_v13"):
        assert "critic_source_indices" not in target.initialization
        assert target.alg.critic_task_names == ("ordinary", "high_platform")
        assert restored.rewards.scales.track_linear_velocity == restored.rewards.scales.track_angular_velocity == 2.
        assert restored.rewards.scales.leg_motion_penalty == -.005
    if key in ("g12_v2", "g12_v12", "g12_v13"):
        assert restored.rewards.scales.commanded_uphill_progress == 3.
        assert restored.rewards.scales.supported_stair_progress == .25
        assert restored.rewards.scales.stair_stall == -.25
    if key in (*dual_values, *three_values):
        assert target.log_task_value_diagnostics
        # All shared parameters, including the expert gate, start at the same values.
        weights = target.alg.actor_critic.state_dict()
        n_source = source.policy_config["critic_task_count"]
        for name, tensor in source.alg.actor_critic.state_dict().items():
            if (key in three_values and n_source == 2
                    and name.startswith("critic.moe.experts.experts.")):
                tensor = tensor.unflatten(0, (-1, n_source))[:, [0, 1, 0]].flatten(0, 1)
            if key == "g12_v13" and name in (
                "teacher_encoder.0.network.0.weight", "critic.moe.experts.backbone.network.0.weight",
                "critic.moe.gating_network.0.network.0.weight",
            ):
                tensor = torch.nn.functional.pad(tensor, (0, 20))
            assert torch.equal(weights[name], tensor), name
    probe = torch.randn(5, source.env.num_obs)
    torch.testing.assert_close(target.alg.actor_critic.act_inference(probe),
                               source.alg.actor_critic.act_inference(probe))
    if key == "g12_v13":
        # Newly appended inputs can be nonzero even on the first rollout.
        old, new = source.alg.actor_critic, target.alg.actor_critic
        frame = torch.randn(5, 316)
        platform = torch.tensor([True, False, True, False, True])
        torch.testing.assert_close(new.teacher_encoder(frame), old.teacher_encoder(frame[:, :296]))
        for teacher in (False, True):
            torch.testing.assert_close(new.evaluate(probe, frame, teacher, platform),
                                       old.evaluate(probe, frame[:, :296], teacher, platform))
    target.learn(1)
    if key in dual_values:
        assert target.alg.storage.platform_mask is not None
        assert target.alg.storage.task_ids is None
    assert target.current_learning_iteration == source.current_learning_iteration + 1

    saved = tmp_path / "platform.pt"
    target.save(saved)
    train_cfg.runner.resume_path = str(saved)
    if key == "g12_v8":
        # Local defaults may differ from the thresholds selected for this run.
        env_cfg.commands.maneuver_turn_max_speed = .15
        env_cfg.commands.maneuver_turn_min_yaw = .25
        env_cfg.commands.maneuver_lateral_min_speed = .20
        env_cfg.rewards.scales.wheel_vel_penalty = -.02
        env_cfg.rewards.maneuver_contact_loss_scale = .25
        env_cfg.rewards.scales.action_rate = env_cfg.rewards.scales.smoothness = -.015
        env_cfg.rewards.platform_scales.update(action_rate=-.015, smoothness=-.015)
        env_cfg.rewards.maneuver_scales.update(action_rate=-.01, smoothness=-.01)
    if key in ("g12_v1", "g12_v2"):
        del env_cfg.rewards.scales.base_height
        env_cfg.rewards.base_height_target = .54
    if key == "g12_v7":
        env_cfg.commands.maneuver_reserved_only = False
    if key in ("g12_v7", "g12_v8"):
        env_cfg.rewards.maneuver_scales["maneuver_step"] += .01
    if key in ("g12_v1", "g12_v9"):
        env_cfg.rewards.scales.track_linear_velocity = env_cfg.rewards.scales.track_angular_velocity = 1.
        env_cfg.rewards.scales.leg_motion_penalty = -.01
    if key == "g12_v10":
        env_cfg.rewards.scales.wheel_contact_loss = -.2
        env_cfg.rewards.platform_scales["smoothness"] = -.01
    if key in ("g12_v2", "g12_v12", "g12_v13"):
        del env_cfg.rewards.scales.supported_stair_progress
    if key in ("g12_v1", "g12_v2", "g12_v9", "g12_v11", "g12_v12", "g12_v13"):
        env_cfg.rewards.platform_scales["action_rate"] = -.011
        del env_cfg.rewards.platform_scales["smoothness"]
        env_cfg.rewards.dog27.clear()
        env_cfg.rewards.scales.action_rate_l2 = -.002
        env_cfg.rewards.scales.stair_stall = -.5
    cpu_task_registry.register(group.TASK_NAME, CpuPlatformEnv, env_cfg, train_cfg)
    args = restore_args("resume", saved)
    resumed_env, _ = cpu_task_registry.make_env(group.TASK_NAME, args=args)
    if key in (*dual_values, *three_values):
        assert config_dict(cpu_task_registry, resumed_env.cfg.commands) == config_dict(
            cpu_task_registry, restored.commands)
        assert config_dict(cpu_task_registry, resumed_env.cfg.rewards) == config_dict(
            cpu_task_registry, restored.rewards)
    resumed, _ = cpu_task_registry.make_alg_runner(resumed_env, group.TASK_NAME, args=args, log_root=None)
    if key in ("g12_v1", "g12_v2", "g12_v9", "g12_v12", "g12_v13"):
        assert resumed.alg.critic_task_names == target.alg.critic_task_names
        assert resumed.initialization == target.initialization
    assert resumed.current_learning_iteration == target.current_learning_iteration
    torch.testing.assert_close(resumed.alg.actor_critic.act_inference(probe), target.alg.actor_critic.act_inference(probe))
    output = tmp_path / "student.pt"
    export(Namespace(checkpoint=saved, output=output, run=None), expected_policy=group.POLICY, experiment_key=key)
    exported = torch.jit.load(str(output))
    assert exported.get_critic_task_count() == target.policy_config["critic_task_count"]
    torch.testing.assert_close(exported(probe), target.alg.actor_critic.act_inference(probe))
    if key != "g7_v2":
        assert resumed_env.cfg.commands.ranges.range_height == [.53, .53]
        assert json.loads(exported.get_observation_config_json())["height_command"] == {
            "range_m": [.40, .62], "default_m": .53,
        }


@pytest.mark.parametrize("old_revision", [
    None, "task_heads", "m20_posture", "m20_posture_run_still_0p1", "v5_stop_smoothing_0p15", "v5_stop_all_speeds_0p04",
    "v5_stop_platform_body_collision",
])
def test_g12_v3_checkpoint_uses_current_reward_revision(old_revision):
    runner = {"experiment_key": "g12_v3"}
    if old_revision is not None:
        runner["experiment_revision"] = old_revision
    checkpoint = {"train_config": {"runner": runner}}
    with pytest.raises(ValueError):
        validate_experiment_revision("g12_v3", checkpoint)
    if old_revision not in (None, "task_heads"):
        validate_experiment_revision("g12_v3", checkpoint, allow_archived=True)
    else:
        with pytest.raises(ValueError):
            validate_experiment_revision("g12_v3", checkpoint, allow_archived=True)
    runner["experiment_revision"] = get_experiment("g12_v3").RUNNER["experiment_revision"]
    assert runner["experiment_revision"] == "v5_platform_collision_smoothing_0p015"
    validate_experiment_revision("g12_v3", checkpoint)
    with pytest.raises(ValueError):
        validate_experiment_revision(PLATFORM_V1_EXPERIMENT, checkpoint)


def test_replay_restores_g12_v1_before_maneuver_rewards_and_sampling(actual_config_module, cpu_task_registry):
    previous = clone_config(actual_config_module.NezhaMoECTSCfg())
    get_experiment("g12_v3").configure_environment(previous)
    previous.rewards.scales.lin_vel_z = -.8
    previous.rewards.platform_scales.update(collision_trunk=-1.8, collision_hip=-1.8)
    saved = config_dict(cpu_task_registry, previous)

    cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    get_experiment(PLATFORM_V1_EXPERIMENT).configure_environment(cfg)
    cpu_task_registry.restore_environment_config(cfg, saved)
    assert config_dict(cpu_task_registry, cfg.commands) == saved["commands"]
    assert config_dict(cpu_task_registry, cfg.rewards) == saved["rewards"]


def test_restore_preserves_pre_alignment_g12_v1_rewards_and_commands(actual_config_module, cpu_task_registry):
    cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    configure_wf_platform(cfg)
    previous = dict(platform_reward_scales(), tracking_ang_vel=1.5, orientation=-.5, base_height=-10.)
    saved_rewards = {"platform_scales": previous, "platform_base_height_target": .52}
    commands = config_dict(cpu_task_registry, cfg.commands)
    commands["wf_settings"]["terrain_max_command_ranges"]["high_platform"]["lin_vel_x"] = [.4, .9]
    saved = {"rewards": saved_rewards, "commands": commands}
    cpu_task_registry.restore_environment_config(cfg, saved)
    assert cfg.rewards.platform_scales == previous
    assert cfg.rewards.platform_base_height_target == .52
    assert getattr(cfg.rewards, "platform_reward_profile", None) != "dreamwaq_highplatform"
    assert getattr(cfg.rewards, "platform_heading_target", None) is None
    platform = cfg.commands.wf_settings["terrain_max_command_ranges"]["high_platform"]
    assert platform["lin_vel_x"] == [.4, .9]
    assert "resampling_time" not in platform


def test_intermediate_highplatform_pitch_rate_snapshot_restores_until_v1_warm_start(actual_config_module, cpu_task_registry):
    cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    configure_wf_platform(cfg)
    previous = platform_v2_reward_scales()
    previous["ang_vel_xy"] = previous.pop("ang_vel_xz")
    saved = {"rewards": {"platform_scales": previous, "platform_reward_profile": "dreamwaq_highplatform"}}
    cpu_task_registry.restore_environment_config(cfg, saved)
    assert cfg.rewards.platform_reward_profile == "dreamwaq_highplatform"
    assert cfg.rewards.platform_scales["ang_vel_xy"] == -.05
    assert "ang_vel_xz" not in cfg.rewards.platform_scales
    configure_wf_platform(cfg)
    assert getattr(cfg.rewards, "platform_reward_profile", None) is None
    assert cfg.rewards.platform_scales == platform_v1_reward_scales()
    assert cfg.rewards.scales.ang_vel_xy == -.2


def test_high_platform_and_locomotion_commands_in_the_same_resample(actual_config_module):
    env = make_env(("flat",) * 32)
    group_cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    configure_wf_platform(group_cfg)
    env.cfg.commands = group_cfg.commands
    env.terrain.column_types = ["platform_pit", "platform_block", "flat", "stairs_up"]
    env.terrain_types = torch.arange(env.num_envs) % len(env.terrain.column_types)
    env.high_platform_mask = env.terrain_types < 2
    # Force ordinary WF samples to its endpoint commands. This exercises its
    # signed lateral commands and makes accidental plain WF sampling detectable.
    env.cfg.commands.wf_settings["limit_vel_prob"] = 1.0
    wf = WFCurriculum(env)
    ids = torch.arange(env.num_envs)
    for iteration in (0, 5000):
        env.common_step_counter = iteration * wf.steps_per_iteration
        wf.reset(ids)
        platform = env.commands[env.high_platform_mask, :3]
        assert torch.all((platform[:, 0] >= .5) & (platform[:, 0] <= 1.0))
        assert torch.count_nonzero(platform[:, 1:]) == 0
        assert torch.all(wf.time_left[env.high_platform_mask] == 5.)
        assert torch.all(wf.time_left[~env.high_platform_mask] == 5.)
        locomotion = env.commands[~env.high_platform_mask, :2]
        assert torch.all(locomotion.abs() == 0.5)
        torch.testing.assert_close(wf.commands_xy_accumulation, env.commands[:, :2])


def test_original_wf_moving_posture_penalizes_leg_error_on_both_platform_shapes(actual_config_module, robot):
    cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    configure_wf_platform(cfg)
    robot.cfg.rewards = cfg.rewards
    robot.wheel_indices = [3, 7, 11, 15]
    robot.commands = torch.tensor([[.8, 0., 0.]] * robot.num_envs)
    joint_names = [f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR")
                   for joint in ("hip", "thigh", "calf", "foot")]
    robot.default_dof_pos = torch.tensor([[cfg.init_state.default_joint_angles[name] for name in joint_names]])
    torch.testing.assert_close(robot.default_dof_pos, torch.tensor([[0., .8, -1.6, 0.] * 4]))
    robot.dof_pos = robot.default_dof_pos.repeat(robot.num_envs, 1)
    robot.dof_pos[:, robot.wheel_indices] = 7.0
    torch.testing.assert_close(robot._reward_run_still(), torch.zeros(robot.num_envs))
    robot.dof_pos[:, 1] += .25
    robot.dof_pos[:, 10] -= .50
    platform_cost = robot._reward_run_still()[robot.high_platform_mask] * cfg.rewards.platform_scales["run_still"]
    torch.testing.assert_close(platform_cost, torch.tensor([-.0375, -.0375]))


@pytest.mark.parametrize("command_x,posture_weight", [(.8, -.10), (0., -2.25)])
def test_legacy_v2_shared_reward_snapshot_scores_identical_states_equally_on_stairs_pit_and_block(
        actual_config_module, cpu_task_registry, robot, command_x, posture_weight):
    cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    configure_wf_platform(cfg)
    legacy_scales = dict(platform_v1_reward_scales(), run_still=-.10, hip_default=-6.,
                         stand_still=-2.25, orientation=-1.5, ang_vel_xz=-.15)
    cpu_task_registry.restore_environment_config(cfg, {"rewards": {
        "platform_reward_profile": "shared_platform", "platform_scales": legacy_scales,
        "base_height_target": .55, "platform_base_height_target": .55,
    }})
    robot.cfg = cfg
    robot.platform_scales = {key: value * robot.dt for key, value in cfg.rewards.platform_scales.items()}
    robot.reward_scales = config_dict(cpu_task_registry, cfg.rewards.scales)
    robot.wf_curriculum = make_env().wf
    robot.wf_curriculum.env = robot
    robot.common_step_counter = 0
    robot.rew_buf = torch.zeros(3)
    robot._prepare_reward_function()
    robot.common_step_counter = 5000 * robot.wf_curriculum.steps_per_iteration
    robot.wf_curriculum.update_reward_curriculum()
    assert robot.reward_scales == robot.platform_scales
    assert set(robot.reward_names) == set(robot.platform_scales) - {"termination"}
    assert robot.high_platform_mask.tolist() == [False, True, True]

    robot.commands = torch.tensor([[command_x, 0., 0.]] * 3)
    robot.base_lin_vel = robot.commands.clone()
    robot.commands[:, 2] = .2
    robot.base_ang_vel = torch.tensor([[.4, 2., .2]] * 3)
    robot.projected_gravity = torch.tensor([[.6, 0., -.8]] * 3)
    robot.base_height = torch.full((3,), .50)
    robot.default_dof_pos = torch.zeros(1, 16)
    for field in ("dof_pos", "dof_vel", "last_dof_vel", "torques", "actions", "last_actions"):
        setattr(robot, field, torch.zeros(3, 16))
    robot.dof_pos[:, :3] = torch.tensor([.2, .3, .4])
    robot.dof_pos_limits = torch.tensor([[-1., 1.]] * 16)
    robot.wheel_indices = [3, 7, 11, 15]
    robot.contact_forces = torch.zeros(3, 2, 3)
    robot.penalised_contact_indices = [0]
    robot.trunk_body_index = 1
    robot.contact_forces[:, 1, 2] = 2.0
    robot.reset_buf = torch.zeros(3, dtype=torch.bool)
    robot.time_out_buf = torch.zeros_like(robot.reset_buf)
    robot.compute_reward()
    # Apply hip and tilt costs at both command speeds. Only the L1 leg posture weight changes.
    angular_rate_cost = -.15 * (.4**2 + .2**2)
    torch.testing.assert_close(robot.episode_sums["ang_vel_xz"], torch.full((3,), angular_rate_cost * robot.dt))
    expected_rate = 3. + 1.5 + angular_rate_cost + posture_weight * .9 - 6. * .2**2 - 1.5 * .6**2 - 10. * .05**2 - 1.
    torch.testing.assert_close(robot.rew_buf, torch.full((3,), expected_rate * robot.dt))

    robot.base_lin_vel[:, 2] = 4.
    robot.reset_buf.fill_(True)
    robot.compute_reward()
    # The vertical cost exceeds the ordinary single-term clip. All tiles apply
    # the full cost, floor the sum, then add the failure penalty.
    torch.testing.assert_close(robot.episode_sums["lin_vel_z"], torch.full((3,), -32. * robot.dt))
    torch.testing.assert_close(robot.episode_sums["platform_positive_clip"],
                               torch.full((3,), (32. - expected_rate) * robot.dt))
    torch.testing.assert_close(robot.rew_buf, torch.full((3,), -.8 * robot.dt))


def test_legacy_v2_snapshot_keeps_saved_command_sampler_and_episode_timing(actual_config_module, cpu_task_registry, robot):
    group_cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    configure_wf_platform(group_cfg)
    saved = config_dict(cpu_task_registry, group_cfg)
    platform = saved["commands"]["wf_settings"]["terrain_max_command_ranges"]["high_platform"]
    platform.pop("heading_feedback")
    platform.update(lin_vel_x=[0., 1.], resampling_time=10.)
    saved["rewards"].update(
        base_height_target=.50, platform_base_height_target=.556, platform_scales=platform_v2_reward_scales(),
        platform_reward_profile="dreamwaq_highplatform", platform_heading_target=0.,
    )
    cpu_task_registry.restore_environment_config(group_cfg, saved)
    assert group_cfg.rewards.base_height_target == .50
    assert group_cfg.rewards.platform_base_height_target == .556
    assert "heading_feedback" not in group_cfg.commands.wf_settings["terrain_max_command_ranges"]["high_platform"]
    env = make_env(("flat", "platform_pit", "platform_block"))
    env.cfg.commands = group_cfg.commands
    env.high_platform_mask = robot.high_platform_mask
    env.cfg.commands.wf_settings["limit_vel_prob"] = 1.0
    wf = WFCurriculum(env)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        wf.reset(torch.arange(env.num_envs))
    vx = env.commands[:, 0]
    assert 0 < vx[1] < .1 < vx[2] <= 1
    robot.commands = env.commands
    robot.cfg.rewards = group_cfg.rewards
    robot.platform_scales = group_cfg.rewards.platform_scales
    robot.default_dof_pos = torch.zeros(1, 16)
    robot.dof_pos = torch.zeros(3, 16)
    robot.dof_pos[:, 1:3] = torch.tensor([.3, .4])
    robot.wheel_indices = [3, 7, 11, 15]
    torch.testing.assert_close(robot._reward_stand_still()[1:], torch.tensor([.7, 0.]))
    torch.testing.assert_close(robot._reward_run_still()[1:], torch.tensor([0., .5]))

    # Stagger the two episode clocks by one step. Each platform must resample
    # exactly once at its own step 500, before the post-reward WF update.
    initial = env.commands[:, :2].clone()
    env.episode_length_buf[2] = 1
    for step in range(1, 501):
        env.episode_length_buf += 1
        wf.resample_platform_commands_if_due()
        if step == 499:
            torch.testing.assert_close(wf.commands_xy_accumulation[1], initial[1])
            torch.testing.assert_close(wf.commands_xy_accumulation[2], initial[2] + env.commands[2, :2])
        wf.step()
        if step == 260:
            # Ordinary WF has already resampled once at its five-second timer.
            torch.testing.assert_close(env.commands[0, :2], -initial[0])
        if step == 498:
            torch.testing.assert_close(wf.commands_xy_accumulation[1:], initial[1:])
    torch.testing.assert_close(wf.commands_xy_accumulation[1:], initial[1:] + env.commands[1:, :2])
