"""Exercise registered CTS courses through configuration, resume and export."""

import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from experiments.g12_v1 import maneuver as archived_v1
from experiments.g12_v2 import genesis as archived_v2
from experiments.registry import (
    ALL_MOE_EXPERIMENT_KEYS, DEFAULT_EXPERIMENT, EXPERIMENT_KEYS, G12_V12_ABLATION_KEYS,
    G12_V13_ABLATION_KEYS, G12_V13_MOE_GROUPS, PLATFORM_V4_SINGLE_VALUE_EXPERIMENT,
    RECOVERY_EXPERIMENT_KEYS, clone_config, configure_experiment, export_path, get_experiment,
)
from experiments.common import export_main, inference_experiment_config
from legged_gym.evaluation.experts import act_with_expert_weights
from legged_gym.terrains.platform_rewards import platform_v1_reward_scales
from deploy.deploy_mujoco.runtime import NezhaCTSPolicyRuntime
from legged_gym.scripts import export_nezha_moe_cts as export_script
from rsl_rl.runners.on_policy_runner_cts import MoECTSOnPolicyRunner
from rsl_rl.utils import cts_checkpoint
from test_cts_runner import (
    FakeVectorEnv, assert_nested_equal, cpu_task_registry, runner_config,
)


EXPECTED_MOE = {
    "student_encoder_type": "moe", "expert_num": 8,
    "actor_type": "moe", "actor_expert_num": 8,
    "critic_type": "moe", "critic_expert_num": 8,
}
DUAL_VALUE_GROUPS = ("g12_v4", "g12_v1", "g12_v2", "g12_v12", "g12_v12_random_dual", "g12_v12_label_dual")
VALUE_CONTROL_GROUPS = (*DUAL_VALUE_GROUPS, PLATFORM_V4_SINGLE_VALUE_EXPERIMENT,
                        "g12_v12_single", "g12_v12_label_single")
TRAINED_GROUPS = ("g7_v2", *VALUE_CONTROL_GROUPS, *G12_V13_MOE_GROUPS, "g12_v14")
MANEUVER_THRESHOLDS = dict(
    maneuver_turn_max_speed=.10, maneuver_turn_min_yaw=.20, maneuver_lateral_min_speed=.10,
)
STRUCTURE_FIELDS = tuple(EXPECTED_MOE)


def expected_structure(key):
    expected = EXPECTED_MOE.copy()
    if key in G12_V13_ABLATION_KEYS:
        for name, type_field, count_field in (
            ("student", "student_encoder_type", "expert_num"),
            ("actor", "actor_type", "actor_expert_num"),
            ("critic", "critic_type", "critic_expert_num"),
        ):
            if name not in key.split("_"):
                expected[type_field] = "mlp"
                expected[count_field] = 0
    return expected


@pytest.fixture(scope="module", autouse=True)
def small_cpu_thread_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def load_config_module(monkeypatch):
    """Load actual configuration files without importing simulator classes."""
    env_dir = Path(__file__).resolve().parents[1] / "envs"
    for suffix, directory in (("", env_dir), (".base", env_dir / "base"),
                              (".nezha", env_dir / "nezha")):
        name = "legged_gym.envs" + suffix
        package = ModuleType(name)
        package.__path__ = [str(directory)]
        monkeypatch.setitem(sys.modules, name, package)
    for relative_name in (
        "base.base_config", "base.legged_robot_config", "nezha.nezha_robot_config",
        "nezha.nezha_moe_cts_config",
    ):
        name = "legged_gym.envs." + relative_name
        path = env_dir / (relative_name.replace(".", "/") + ".py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
    return module


@pytest.fixture
def actual_config_module(monkeypatch):
    return load_config_module(monkeypatch)


def config_dict(cpu_task_registry, value):
    helpers_name = type(cpu_task_registry).__module__.rsplit(".", 1)[0] + ".helpers"
    return copy.deepcopy(sys.modules[helpers_name].class_to_dict(value))


def test_registered_courses_keep_moe_structure_and_independent_run_metadata(actual_config_module, cpu_task_registry):
    assert DEFAULT_EXPERIMENT == "g12_v12"
    assert export_script.EXPERIMENT == get_experiment(DEFAULT_EXPERIMENT).RUNNER["experiment_name"]
    assert export_script.DEFAULT_EXPORT_PATH == export_path(DEFAULT_EXPERIMENT)
    base = actual_config_module.NezhaMoECTSCfgPPO()
    initial = config_dict(cpu_task_registry, base)
    for key in EXPERIMENT_KEYS:
        experiment = get_experiment(key)
        assert experiment.TASK_NAME == "nezha_cts_" + key
        expected = expected_structure(key)
        assert (key in ALL_MOE_EXPERIMENT_KEYS) == (expected == EXPECTED_MOE)
        assert {f: experiment.POLICY[f] for f in STRUCTURE_FIELDS} == expected
        value = config_dict(cpu_task_registry, configure_experiment(base, key))
        assert {field: value["policy"][field] for field in STRUCTURE_FIELDS} == expected
        assert value["runner"]["experiment_key"] == key
        assert value["runner"]["experiment_name"] == "nezha_moe_cts/" + key
        assert export_path(key).endswith("/nezha/policy/" + key + ".pt")
        assert value["policy"]["latent_dim"] == 32
        assert value["policy"]["teacher_encoder_hidden_dims"] == [512, 256]
        assert value["runner"]["save_interval"] == (100 if key in RECOVERY_EXPERIMENT_KEYS else 1000)
        assert value["algorithm"]["teacher_env_ratio"] == 0.75
    assert config_dict(cpu_task_registry, base) == initial


def test_mutating_one_experiment_cannot_change_other_or_shared_defaults(actual_config_module):
    base = actual_config_module.NezhaMoECTSCfgPPO()
    configs = {key: configure_experiment(base, key) for key in VALUE_CONTROL_GROUPS}
    changed = configs[DEFAULT_EXPERIMENT]
    for field in ("actor_hidden_dims", "critic_hidden_dims", "student_encoder_hidden_dims"):
        getattr(changed.policy, field).append(17)
    changed.runner.wandb_tags.append("temporary-test-tag")
    changed.algorithm.learning_rate = 0.2
    for key, config in configs.items():
        if key == DEFAULT_EXPERIMENT:
            continue
        assert config.policy.actor_hidden_dims == [512, 256, 128]
        assert config.policy.critic_hidden_dims == [512, 256, 128]
        assert config.policy.student_encoder_hidden_dims == [512, 256, 256]
        assert "temporary-test-tag" not in config.runner.wandb_tags
        assert config.algorithm.learning_rate == base.algorithm.learning_rate == 1e-3
    assert base.policy.actor_hidden_dims == [512, 256, 128]
    assert actual_config_module.NezhaMoECTSCfgPPO().policy.critic_hidden_dims == [512, 256, 128]
    assert "temporary-test-tag" not in get_experiment(DEFAULT_EXPERIMENT).RUNNER["wandb_tags"]


def test_real_task_registration_preserves_environment_and_training_isolation(
        actual_config_module, cpu_task_registry, monkeypatch):
    """Execute envs/__init__, replacing only classes that import the simulator."""
    robot_module = ModuleType("legged_gym.envs.base.legged_robot")
    robot_module.LeggedRobot = FakeVectorEnv
    monkeypatch.setitem(sys.modules, robot_module.__name__, robot_module)
    nezha = sys.modules["legged_gym.envs.nezha"]
    nezha.NezhaMoECTSCfg = actual_config_module.NezhaMoECTSCfg
    nezha.NezhaMoECTSCfgPPO = actual_config_module.NezhaMoECTSCfgPPO
    nezha.NezhaMoECTSEnv = FakeVectorEnv
    class NativeEnv(FakeVectorEnv):
        pass

    native = ModuleType("legged_gym.envs.nezha.w1w2_env")
    native.W1W2NezhaEnv = NativeEnv
    monkeypatch.setitem(sys.modules, native.__name__, native)
    class MixedEnv(NativeEnv):
        pass

    mixed = ModuleType("legged_gym.envs.nezha.mixed_course_env")
    mixed.MixedCourseNezhaEnv = MixedEnv
    monkeypatch.setitem(sys.modules, mixed.__name__, mixed)
    recovery = ModuleType("legged_gym.envs.nezha.recovery_env")
    class RecoveryEnv(FakeVectorEnv):
        pass
    recovery.NezhaRecoveryEnv = RecoveryEnv
    monkeypatch.setitem(sys.modules, recovery.__name__, recovery)
    registry_module = ModuleType("legged_gym.utils.task_registry")
    registry_module.task_registry = cpu_task_registry
    monkeypatch.setitem(sys.modules, registry_module.__name__, registry_module)
    init_path = Path(__file__).resolve().parents[1] / "envs" / "__init__.py"
    package = sys.modules["legged_gym.envs"]
    exec(compile(init_path.read_text(), str(init_path), "exec"), package.__dict__)
    tasks = {get_experiment(key).TASK_NAME for key in EXPERIMENT_KEYS}
    assert len(tasks) == len(EXPERIMENT_KEYS)
    assert tasks <= set(cpu_task_registry.task_classes)
    assert set(EXPERIMENT_KEYS) == {
        "g7_v1", "g7_v2", "g7_v3", "g7_v4", "g12_v1", "g12_v2", "g12_v3", "g12_v4", "g12_v5", "g12_v6",
        "g12_v7", "g12_v8", "g12_v9", "g12_v10", "g12_v11", "g12_v12", "g12_v13", "g12_v14", "g13_v1",
        PLATFORM_V4_SINGLE_VALUE_EXPERIMENT,
        "g12_v12_single", "g12_v12_label_single", "g12_v12_random_dual", "g12_v12_label_dual",
        "g12_v13_mlp", "g12_v13_student_moe", "g12_v13_actor_moe", "g12_v13_student_actor_moe",
        "g12_v13_critic_moe", "g12_v13_student_critic_moe", "g12_v13_actor_critic_moe",
    }
    native_task = get_experiment("g7_v1").TASK_NAME
    recovery_task = get_experiment("g7_v3").TASK_NAME
    recovery_v4 = get_experiment("g7_v4").TASK_NAME
    v14_task = get_experiment("g12_v14").TASK_NAME
    joint_task = get_experiment("g13_v1").TASK_NAME
    platform_task = get_experiment("g12_v1").TASK_NAME
    mixed_task = get_experiment("g12_v2").TASK_NAME
    stop_task = get_experiment("g12_v3").TASK_NAME
    height_task = get_experiment("g12_v4").TASK_NAME
    single_task = get_experiment(PLATFORM_V4_SINGLE_VALUE_EXPERIMENT).TASK_NAME
    v5_task = get_experiment("g12_v5").TASK_NAME
    v6_task = get_experiment("g12_v6").TASK_NAME
    v7_task = get_experiment("g12_v7").TASK_NAME
    v8_task = get_experiment("g12_v8").TASK_NAME
    v9_task = get_experiment("g12_v9").TASK_NAME
    v10_task = get_experiment("g12_v10").TASK_NAME
    v11_task = get_experiment("g12_v11").TASK_NAME
    v12_task = get_experiment("g12_v12").TASK_NAME
    v13_task = get_experiment("g12_v13").TASK_NAME
    assert cpu_task_registry.get_task_class(native_task) is NativeEnv
    assert cpu_task_registry.get_task_class(recovery_task) is RecoveryEnv
    assert cpu_task_registry.get_task_class(recovery_v4) is RecoveryEnv
    assert cpu_task_registry.get_task_class(v14_task) is MixedEnv
    from experiments.g13_v1.env import JointNezhaEnv
    assert cpu_task_registry.get_task_class(joint_task) is JointNezhaEnv
    assert cpu_task_registry.get_task_class(platform_task) is MixedEnv
    assert cpu_task_registry.get_task_class(mixed_task) is MixedEnv
    assert cpu_task_registry.get_task_class(stop_task) is MixedEnv
    assert cpu_task_registry.get_task_class(height_task) is MixedEnv
    assert cpu_task_registry.get_task_class(single_task) is MixedEnv
    assert cpu_task_registry.get_task_class(v5_task) is MixedEnv
    assert cpu_task_registry.get_task_class(v6_task) is MixedEnv
    assert cpu_task_registry.get_task_class(v7_task) is MixedEnv
    assert cpu_task_registry.get_task_class(v8_task) is MixedEnv
    assert cpu_task_registry.get_task_class(v9_task) is MixedEnv
    assert cpu_task_registry.get_task_class(v10_task) is MixedEnv
    assert cpu_task_registry.get_task_class(v11_task) is MixedEnv
    assert cpu_task_registry.get_task_class(v12_task) is MixedEnv
    assert cpu_task_registry.get_task_class(v13_task) is MixedEnv
    specialized_tasks = {native_task, recovery_task, recovery_v4, v14_task, joint_task, platform_task, mixed_task, stop_task, height_task,
                         single_task, v5_task, v6_task, v7_task, v8_task, v9_task, v10_task, v11_task, v12_task, v13_task}
    ablation_tasks = {get_experiment(key).TASK_NAME for key in (*G12_V12_ABLATION_KEYS, *G12_V13_ABLATION_KEYS)}
    assert all(cpu_task_registry.get_task_class(task) is MixedEnv for task in ablation_tasks)
    assert all(cpu_task_registry.get_task_class(task) is FakeVectorEnv for task in tasks - specialized_tasks - ablation_tasks)
    general_env = actual_config_module.NezhaMoECTSCfg()
    _, general_train = cpu_task_registry.get_cfgs(native_task)
    platform_env, platform_train = cpu_task_registry.get_cfgs(platform_task)
    v2_env, v2_train = cpu_task_registry.get_cfgs(get_experiment("g7_v2").TASK_NAME)
    recovery_env, recovery_train = cpu_task_registry.get_cfgs(recovery_task)
    assert config_dict(cpu_task_registry, recovery_train.policy) == dict(
        config_dict(cpu_task_registry, general_train.policy), init_noise_std=.6,
        actor_obs_normalization=True, critic_obs_normalization=True)
    assert (recovery_env.env.num_observations, recovery_env.env.num_privileged_obs,
            recovery_env.env.num_actions) == (230, 256, 12)
    assert recovery_env.terrain.mesh_type == "trimesh" and not recovery_env.terrain.curriculum
    assert recovery_env.terrain.measure_heights and not recovery_train.runner.init_at_random_ep_len
    assert recovery_env.recovery.settle_steps * recovery_env.sim.dt * recovery_env.control.decimation == .30
    assert (recovery_train.runner.num_steps_per_env, recovery_train.runner.save_interval) == (24, 100)
    assert (recovery_train.algorithm.entropy_coef, recovery_train.algorithm.max_grad_norm) == (.005, .5)
    assert recovery_env.init_state.default_joint_angles == v2_env.init_state.default_joint_angles
    assert recovery_env.rewards.effort_reference == 225.
    assert recovery_env.recovery.torque_limits == [150., 150., 225., 56.] * 4
    assert len(vars(recovery_env.rewards.scales)) == 10
    assert general_env.terrain.curriculum and general_env.terrain.mesh_type == "trimesh"
    assert not hasattr(general_env, "recovery")
    assert config_dict(cpu_task_registry, general_train.policy) == config_dict(cpu_task_registry, v2_train.policy)
    assert platform_train.policy.critic_task_count == 2
    v3_env, v3_train = cpu_task_registry.get_cfgs(stop_task)
    mixed_env, mixed_train = cpu_task_registry.get_cfgs(mixed_task)
    v4_env, v4_train = cpu_task_registry.get_cfgs(height_task)
    expected_v4 = config_dict(cpu_task_registry, v4_env)
    assert v4_env.rewards.platform_scales == dict(
        platform_v1_reward_scales(), run_still=-.07, stand_still=-.6, hip_default=-.6)
    assert v4_env.rewards.base_height_target == v4_env.rewards.platform_base_height_target == .53
    assert "thigh_calf_action_smoothness" not in expected_v4["rewards"]["scales"]
    assert config_dict(cpu_task_registry, v4_train.policy) == config_dict(cpu_task_registry, v3_train.policy)
    assert config_dict(cpu_task_registry, v4_train.algorithm) == config_dict(cpu_task_registry, v3_train.algorithm)
    assert v4_train.runner.experiment_key == "g12_v4"
    assert v4_train.runner.experiment_revision == "m20_posture_height_0p53_run_still_0p07"
    single_env, single_train = cpu_task_registry.get_cfgs(single_task)
    assert config_dict(cpu_task_registry, single_env) == expected_v4
    single_cfg = config_dict(cpu_task_registry, single_train)
    dual_cfg = config_dict(cpu_task_registry, v4_train)
    assert dual_cfg["policy"]["critic_task_count"] == 2
    dual_cfg["policy"]["critic_task_count"] = 1
    for field in ("experiment_key", "experiment_name", "experiment_revision", "run_name",
                  "wandb_group", "wandb_tags", "wandb_notes"):
        single_cfg["runner"].pop(field)
        dual_cfg["runner"].pop(field)
    assert single_cfg == dual_cfg
    v5_env, v5_train = cpu_task_registry.get_cfgs(v5_task)
    expected_v5 = copy.deepcopy(expected_v4)
    expected_v5["rewards"]["scales"].update(action_rate=-.01, smoothness=-.01, hip_action_smoothness=-.01)
    expected_v5["rewards"]["platform_scales"]["smoothness"] = -.01
    assert config_dict(cpu_task_registry, v5_env) == expected_v5
    v6_env, v6_train = cpu_task_registry.get_cfgs(v6_task)
    expected_v6 = copy.deepcopy(expected_v5)
    expected_v6["rewards"]["scales"].update(thigh_calf_action_smoothness=-.006, wheel_vel_penalty=-.02)
    expected_v6["rewards"]["platform_scales"]["collision"] = -1.5
    assert config_dict(cpu_task_registry, v6_env) == expected_v6
    for section in ("policy", "algorithm"):
        assert config_dict(cpu_task_registry, getattr(v5_train, section)) == config_dict(
            cpu_task_registry, getattr(v4_train, section))
        assert config_dict(cpu_task_registry, getattr(v6_train, section)) == config_dict(
            cpu_task_registry, getattr(v5_train, section))
    assert v5_train.runner.experiment_revision == "v4_platform_smoothness_hip_0p01"
    expected_v3 = copy.deepcopy(expected_v5)
    expected_v3["rewards"]["wheel_stop_penalty_all_speeds"] = True
    expected_v3["rewards"]["scales"].update(
        wheel_vel_penalty=-.03, action_rate=-.015, smoothness=-.015, hip_action_smoothness=-.01)
    del expected_v3["rewards"]["platform_scales"]["collision"]
    expected_v3["rewards"]["platform_scales"].update(
        action_rate=-.015, smoothness=-.015, collision_trunk=-2., collision_hip=-2., collision_thigh=-1.5, collision_calf=-1.5)
    assert config_dict(cpu_task_registry, v3_env) == expected_v3
    # V8 still derives from the archived dual-value maneuver experiment.
    expected_maneuver = copy.deepcopy(expected_v3)
    expected_maneuver["commands"].update(
        turn_in_place_ratio=.10, lateral_ratio=.10,
        maneuver_terrain_types=["smooth_slope", "rough_slope", "gravel", "rubble"], **MANEUVER_THRESHOLDS)
    expected_maneuver["rewards"].update(
        wheel_stop_penalty_all_speeds=False, maneuver_swing_time_s=[.10, .24],
        maneuver_clearance_m=[.02, .05], maneuver_min_swing_distance_m=.02,
        maneuver_step_cooldown_s=.30, maneuver_contact_loss_scale=.20,
        maneuver_overrides=dict(lin_vel_z=-.8, action_rate=-.015, smoothness=-.015))
    expected_maneuver["rewards"]["scales"].update(
        lin_vel_z=-.5, action_rate=-.01, smoothness=-.01, wheel_vel_penalty=-.03,
        maneuver_orientation=-.20, maneuver_ang_vel_xy=-.08, maneuver_step=.15)
    expected_maneuver["rewards"]["platform_scales"].update(
        action_rate=-.01, smoothness=-.01, collision_trunk=-1.8, collision_hip=-1.8)
    maneuver_env = clone_config(actual_config_module.NezhaMoECTSCfg())
    archived_v1.configure_environment(maneuver_env)
    maneuver_env.seed = v3_train.seed  # Match TaskRegistry.get_cfgs.
    assert config_dict(cpu_task_registry, maneuver_env) == expected_maneuver
    assert archived_v1.REVISION == "dual_maneuver_thresholds_0p10"
    assert archived_v1.POLICY == get_experiment("g12_v3").POLICY
    v8_env, v8_train = cpu_task_registry.get_cfgs(v8_task)
    expected_v8 = copy.deepcopy(expected_maneuver)
    # Archived V1 keeps conditional rewards under the ordinary value. V8 materializes
    # the same effective coefficients in a separate maneuver table.
    rewards = expected_v8["rewards"]
    maneuver = rewards["maneuver_scales"] = dict(rewards["scales"], **rewards.pop("maneuver_overrides"))
    for term in ("maneuver_orientation", "maneuver_ang_vel_xy", "maneuver_step"):
        del rewards["scales"][term]
    del maneuver["supported_stair_progress"], maneuver["stair_stall"]
    assert config_dict(cpu_task_registry, v8_env) == expected_v8
    assert v8_train.runner.experiment_revision == "three_task_maneuver_thresholds_0p10"
    assert config_dict(cpu_task_registry, v8_train.policy) == dict(
        config_dict(cpu_task_registry, v3_train.policy), critic_task_count=3)
    assert config_dict(cpu_task_registry, v8_train.algorithm) == config_dict(cpu_task_registry, v3_train.algorithm)
    assert not hasattr(v8_train.runner, "critic_task_names")
    # V10 retains the full V4 course, two values and sampler, changing only rewards.
    v10_env, v10_train = cpu_task_registry.get_cfgs(v10_task)
    expected_v10 = copy.deepcopy(expected_v4)
    expected_v10["rewards"]["scales"].update(
        orientation=-1.5, action_rate=-.02, smoothness=-.02, wheel_contact_loss=-.01, termination=-1., collision=-1.)
    del expected_v10["rewards"]["platform_scales"]["collision"]
    expected_v10["rewards"]["platform_scales"].update(
        action_rate=-.008, smoothness=-.008, collision_trunk=-2., collision_hip=-2.,
        collision_thigh=-1.5, collision_calf=-1.5)
    assert config_dict(cpu_task_registry, v10_env) == expected_v10
    assert v10_train.runner.experiment_revision == "v4_stability_contact"
    # V11 changes only the two platform action costs alongside the Dog27 ordinary table.
    v11_env, v11_train = cpu_task_registry.get_cfgs(v11_task)
    assert v11_train.runner.experiment_revision == "v4_dog27_platform_smoothing_0p008"
    v11 = config_dict(cpu_task_registry, v11_env)
    expected_v11 = copy.deepcopy(expected_v4)
    expected_v11["rewards"]["platform_scales"].update(action_rate=-.008, smoothness=-.008)
    scales = v11["rewards"].pop("scales")
    assert len(scales) == 14 and scales["commanded_uphill_progress"] == 3.
    assert "supported_stair_progress" not in scales and "stair_stall" not in scales
    assert v11["rewards"].pop("dog27")["curriculum_tracking_scale"] == (
        expected_v11["rewards"].pop("scales")["tracking_lin_vel"])
    assert v11 == expected_v11
    # V9 changes exactly three Dog27 coefficients across all non-platform tiles.
    v9_env, v9_train = cpu_task_registry.get_cfgs(v9_task)
    assert v9_train.runner.experiment_revision == "v11_dog27_tracking_2_leg_motion_0p005"
    assert scales["track_linear_velocity"] == scales["track_angular_velocity"] == 1.
    assert scales["leg_motion_penalty"] == -.01
    expected_v9 = config_dict(cpu_task_registry, v11_env)
    expected_v9["rewards"]["scales"].update(
        track_linear_velocity=2., track_angular_velocity=2., leg_motion_penalty=-.005)
    assert config_dict(cpu_task_registry, v9_env) == expected_v9
    # V12 adds just the two stair terms, preserving V9's uphill reward and sampler.
    v12_env, v12_train = cpu_task_registry.get_cfgs(v12_task)
    assert v12_train.runner.experiment_revision == "v9_dog27_stair_progress_stall_0p25"
    expected_v12 = copy.deepcopy(expected_v9)
    expected_v12["rewards"]["scales"].update(supported_stair_progress=.25, stair_stall=-.25)
    assert config_dict(cpu_task_registry, v12_env) == expected_v12
    # V13 keeps all V12 inputs and environment settings except the privileged extension.
    v13_env, v13_train = cpu_task_registry.get_cfgs(v13_task)
    assert v13_train.runner.experiment_revision == "v12_privileged_wheel_contacts"
    v13 = config_dict(cpu_task_registry, v13_env)
    terms = v13["env"]["observation_config"]["privileged_terms"]
    assert [(t["name"], t["dim"]) for t in terms[-3:]] == [
        ("wheel_air_time", 4), ("wheel_contact", 4), ("wheel_contact_forces", 12)]
    del terms[-3:]
    for field in ("num_one_step_privileged_obs", "num_privileged_obs"):
        assert v13["env"][field] == 316
        v13["env"][field] = 296
    assert v13 == expected_v12
    # Each new height experiment adds exactly one ordinary cost to its own baseline.
    for env, train, baseline, revision in (
        (platform_env, platform_train, expected_v9, "v9_dog27_base_height_0p53"),
        (mixed_env, mixed_train, expected_v12, "v12_dog27_base_height_0p53"),
    ):
        assert train.runner.experiment_revision == revision
        assert "base_height" not in baseline["rewards"]["scales"]
        expected = copy.deepcopy(baseline)
        expected["rewards"]["scales"]["base_height"] = -10.
        assert config_dict(cpu_task_registry, env) == expected
        assert env.rewards.scales.base_height == env.rewards.platform_scales["base_height"] == -10.
        assert env.rewards.base_height_target == env.rewards.platform_base_height_target == .53
        assert env.commands.ranges.range_height == [.53, .53]
        assert env.env.observation_config["height_command"]["default_m"] == .53
    for train in (platform_train, mixed_train, v9_train, v10_train, v11_train, v12_train, v13_train):
        assert train.policy.critic_task_count == 2
        assert not hasattr(train.runner, "critic_task_names")
        for section in ("policy", "algorithm"):
            assert config_dict(cpu_task_registry, getattr(train, section)) == config_dict(
                cpu_task_registry, getattr(v4_train, section))
    # V7 changes only which sampled commands use the maneuver rewards and value.
    v7_env, v7_train = cpu_task_registry.get_cfgs(v7_task)
    expected_v7 = copy.deepcopy(expected_v8)
    expected_v7["commands"]["maneuver_reserved_only"] = True
    assert config_dict(cpu_task_registry, v7_env) == expected_v7
    assert v7_train.runner.experiment_revision == "v8_reserved_maneuvers"
    for section in ("policy", "algorithm"):
        assert config_dict(cpu_task_registry, getattr(v7_train, section)) == config_dict(
            cpu_task_registry, getattr(v8_train, section))
    # Archived V2 and V7 use identical sources for the three tasks; only the maneuver rewards differ.
    genesis_env = clone_config(actual_config_module.NezhaMoECTSCfg())
    archived_v2.configure_environment(genesis_env)
    genesis_env.seed = v8_train.seed
    v2 = config_dict(cpu_task_registry, genesis_env)
    genesis = v2["rewards"].pop("genesis_maneuver")
    scales = v2["rewards"].pop("maneuver_scales")
    assert set(scales) == {term for layer in genesis["layers"].values() for term in layer}
    assert scales != maneuver
    del expected_v7["rewards"]["maneuver_scales"]
    assert v2 == expected_v7
    assert archived_v2.REVISION == "v8_genesis_nezha_raw_reserved"
    assert archived_v2.POLICY == get_experiment("g12_v8").POLICY
    assert getattr(archived_v2, "ALGORITHM", {}) == getattr(get_experiment("g12_v8"), "ALGORITHM", {})
    assert config_dict(cpu_task_registry, v3_train.policy) == config_dict(cpu_task_registry, platform_train.policy)
    assert config_dict(cpu_task_registry, v3_train.algorithm) == config_dict(cpu_task_registry, platform_train.algorithm)
    for kind in ("platform_pit", "platform_block"):
        assert general_env.terrain.wf_sub_terrains[kind]["platform_height_range"] == [.05, .275]
        for cfg in (v2_env, platform_env):
            assert cfg.terrain.wf_sub_terrains[kind]["platform_height_range"] == [.20, .70]
    for key, cfg in (("g7_v2", v2_train), ("g12_v1", platform_train),
                     ("g12_v2", mixed_train), ("g12_v3", v3_train), ("g12_v4", v4_train),
                     ("g12_v5", v5_train), ("g12_v6", v6_train), ("g12_v7", v7_train),
                     ("g12_v8", v8_train), ("g12_v9", v9_train), ("g12_v10", v10_train), ("g12_v11", v11_train),
                     ("g12_v12", v12_train), ("g12_v13", v13_train), (PLATFORM_V4_SINGLE_VALUE_EXPERIMENT, single_train)):
        assert cfg.runner.experiment_key == cfg.runner.run_name == cfg.runner.wandb_group == key
        assert cfg.runner.experiment_name == "nezha_moe_cts/" + key
        assert export_path(key).endswith("/nezha/policy/" + key + ".pt")
    assert not getattr(general_env.rewards, "platform_scales", None)
    assert general_env.env.num_one_step_observations == 57
    assert getattr(general_train.policy, "critic_task_count", 1) == 1
    env, train = cpu_task_registry.get_cfgs(v12_task)
    env.commands.ranges.lin_vel_x[0] = -99.0
    env.terrain.wf_sub_terrains.clear()
    train.policy.student_encoder_hidden_dims.append(17)
    for key in (*G12_V12_ABLATION_KEYS, "g12_v12"):
        fresh_env, fresh_train = cpu_task_registry.get_cfgs(get_experiment(key).TASK_NAME)
        assert config_dict(cpu_task_registry, fresh_env) == expected_v12
        assert fresh_train.policy.student_encoder_hidden_dims == [512, 256, 256]


def training_config(key, checkpoint=None):
    settings = runner_config()
    settings["runner"].update(resume=bool(checkpoint), resume_path=checkpoint,
                              load_run=-1, checkpoint=-1)
    cfg = SimpleNamespace(
        seed=10, runner_class_name="MoECTSOnPolicyRunner",
        **{section: SimpleNamespace(**values) for section, values in settings.items()},
    )
    return configure_experiment(cfg, key)


def training_args():
    return SimpleNamespace(
        seed=None, max_iterations=None, resume=True, experiment_name=None,
        run_name=None, load_run=None, checkpoint=None, rl_device="cpu",
    )


@pytest.mark.parametrize("key", RECOVERY_EXPERIMENT_KEYS)
def test_recovery_training_logs_actual_falls_and_exports_student(
        tmp_path, actual_config_module, monkeypatch, key):
    experiment = get_experiment(key)
    with pytest.raises(ValueError, match="Dog27 Recovery"):
        inference_experiment_config(key, {"train_config": {"runner": {"experiment_key": key}}})

    class RecoveryTrials(FakeVectorEnv):
        num_actions = 12

        def __init__(self):
            self.cfg = actual_config_module.NezhaMoECTSCfg()
            experiment.configure_environment(self.cfg)
            cfg = self.cfg.env
            self.num_obs = cfg.num_observations
            self.num_one_step_obs = cfg.num_one_step_observations
            self.num_privileged_obs = cfg.num_privileged_obs
            self.max_episode_length = settings["runner"]["num_steps_per_env"]
            super().__init__()
            if cfg.observation_config is not None:
                self.observation_config = cfg.observation_config
            self.dt = self.cfg.sim.dt * self.cfg.control.decimation

        def step(self, actions):
            result = super().step(actions)
            if result[5].numel():
                # Three upright takeovers and five falls, two of which recover.
                result[4]["recovery_outcomes"] = dict(
                    env_ids=result[5],
                    group=torch.tensor([-1, 0, 1, 1, 2, 2, -1, -1]),
                    recovered=torch.tensor([True, True, False, True, False, False, True, True]),
                    terrain=torch.tensor([0, 0, 0, 1, 1, 1, 2, 2]),
                    success=torch.tensor([False, True, False, True, False, False, False, False]),
                )
            return result

    settings = runner_config()
    settings["policy"].update(experiment.POLICY)
    settings["runner"].update(experiment.RUNNER)
    settings["algorithm"].update(getattr(experiment, "ALGORITHM", {}))
    logdir = tmp_path / "train"
    runner = MoECTSOnPolicyRunner(RecoveryTrials(), settings, log_dir=str(logdir))
    runner.learn(1)
    events = EventAccumulator(str(logdir)).Reload()
    assert events.Scalars("Recovery/fallen_success_rate")[-1].value == pytest.approx(2 / 5)
    assert events.Scalars("Recovery/right_success_rate")[-1].value == 0.5
    assert events.Scalars("Recovery/nonfallen_episodes")[-1].value == 3
    assert events.Scalars("Recovery/recovered")[-1].value == pytest.approx(5 / 8)
    assert events.Scalars("Recovery/stairs_recovered")[-1].value == pytest.approx(1 / 3)
    assert events.Scalars("Recovery/slope_recovered")[-1].value == 1.
    assert "Recovery/prone_success_rate" not in events.Tags()["scalars"]
    role_count = sum(events.Scalars("Recovery/" + role + "_fallen_episodes")[-1].value
                     for role in ("student", "teacher"))
    assert role_count == 5
    checkpoint = logdir / "model_1.pt"
    restored = MoECTSOnPolicyRunner(RecoveryTrials(), settings, resume_path=checkpoint)
    assert restored.env.common_step_counter == runner.env.common_step_counter
    assert restored.env.cfg.recovery.steps_per_iteration == settings["runner"]["num_steps_per_env"]
    output = tmp_path / "recovery.pt"
    monkeypatch.setattr(sys, "argv", ["export.py", "--checkpoint", str(checkpoint), "--output", str(output)])
    export_main(key)
    deployed = torch.jit.load(str(output))
    protocol = json.loads(deployed.get_control_config_json())["recovery"]
    assert (protocol["settle_steps"], protocol["hold_steps"], protocol["episode_length_s"]) == (15, 50, 8.0)
    assert deployed.get_num_actions() == 12
    policy = restored.alg.actor_critic
    assert policy.actor_normalizer.samples == policy.critic_normalizer.samples == 8 * 24
    torch.testing.assert_close(policy.actor_normalizer.mean, runner.alg.actor_critic.actor_normalizer.mean)
    history = torch.randn(2, restored.env.num_obs)
    with torch.no_grad():
        torch.testing.assert_close(deployed(history), restored.get_inference_policy()(history))
    with pytest.raises(ValueError, match="Expected a checkpoint from g7_v2"):
        export_main("g7_v2")


@pytest.mark.parametrize("key", EXPERIMENT_KEYS)
def test_latest_resolution_stays_inside_selected_experiment(
        tmp_path, monkeypatch, cpu_task_registry, key):
    registry_module = sys.modules[type(cpu_task_registry).__module__]
    monkeypatch.setattr(registry_module, "LEGGED_GYM_ROOT_DIR", str(tmp_path))
    monkeypatch.setattr(export_script, "REPO_ROOT", str(tmp_path))
    expected = {}
    for i, candidate_key in enumerate(EXPERIMENT_KEYS):
        root = tmp_path / "logs" / get_experiment(candidate_key).RUNNER["experiment_name"]
        older = root / "20260101_000000_run"
        newest = root / "20260201_000000_run"
        incomplete = root / "20260301_000000_incomplete"
        for directory in (older, newest, incomplete):
            directory.mkdir(parents=True)
        (older / "model_9000.pt").touch()
        (newest / "model_2.pt").touch()
        (newest / "model_10.pt").touch()
        for offset, directory in enumerate((older, newest, incomplete)):
            os.utime(directory, (1000 + i * 100 + offset, 1000 + i * 100 + offset))
        expected[candidate_key] = str(newest / "model_10.pt")
    cfg = training_config(key)
    cfg.runner.resume = True
    assert cpu_task_registry._resume_path(cfg) == expected[key]
    assert export_script.resolve_checkpoint(
        experiment=get_experiment(key).RUNNER["experiment_name"],
    ) == expected[key]


@pytest.mark.parametrize(("key", "revision"), [
    ("g12_v2", "w1w2_platform"), ("g12_v2", "m20_posture_1p2"),
    ("g12_v2", "v4_thigh_calf_smoothness_platform_collision"),
    ("g12_v2", "v4_thigh_calf_smoothness_wheel_0p02"),
    ("g12_v2", "v5_thigh_calf_smoothness_wheel_0p02"),
    ("g12_v2", "v6_turn_orientation_maneuver_ang_vel_xy"),
    ("g12_v2", "v1_genesis_maneuver_gait"),
    ("g12_v2", "v8_genesis_maneuver"), ("g12_v2", "v8_genesis_nezha"),
    ("g12_v2", "v8_genesis_nezha_raw"), ("g12_v2", "v8_genesis_nezha_raw_reserved"),
    ("g12_v3", "m20_posture"), ("g12_v3", "m20_posture_run_still_0p1"),
    ("g12_v3", "v5_stop_smoothing_0p15"), ("g12_v3", "v5_stop_all_speeds_0p04"),
    ("g12_v3", "v5_stop_platform_body_collision"),
    ("g12_v1", None), ("g12_v4", None), ("g12_v5", None),
])
def test_archived_checkpoint_requires_matching_task_and_environment(key, revision):
    from experiments.registry import validate_archived_checkpoint, validate_experiment_revision

    runner = {"experiment_key": key, "experiment_name": "nezha_moe_cts/" + key}
    if revision is not None:
        runner["experiment_revision"] = revision
    checkpoint = {"train_config": {"runner": runner}, "environment_config": {"env": {}}}
    validate_archived_checkpoint(key, checkpoint)
    if key == "g12_v2":
        group = get_experiment(key)
        heads = 3 if revision.startswith("v8_genesis_") else 2
        assert inference_experiment_config(key, checkpoint) == (
            group.TASK_NAME, dict(group.POLICY, critic_task_count=heads))
        assert group.POLICY["critic_task_count"] == 2
        with pytest.raises(ValueError, match="earlier revision"):
            validate_experiment_revision(key, checkpoint)
    other_key = "g12_v4" if key == "g12_v5" else "g12_v5"
    with pytest.raises(ValueError, match="original " + other_key):
        validate_archived_checkpoint(other_key, checkpoint)
    if revision is not None:
        runner.pop("experiment_revision")
        with pytest.raises(ValueError, match="original " + key):
            validate_archived_checkpoint(key, checkpoint)
        runner["experiment_revision"] = revision
    checkpoint.pop("environment_config")
    with pytest.raises(ValueError, match="environment_config"):
        validate_archived_checkpoint(key, checkpoint)


@pytest.mark.parametrize("key", ["g12_v4", "g12_v5"])
def test_mixed_and_archived_entry_points_require_their_own_revision(key):
    from experiments.registry import validate_archived_checkpoint, validate_experiment_revision

    runner = {"experiment_key": key, "experiment_name": "nezha_moe_cts/" + key}
    checkpoint = {"train_config": {"runner": runner}, "environment_config": {"env": {}}}
    validate_archived_checkpoint(key, checkpoint)
    with pytest.raises(ValueError, match="earlier revision"):
        validate_experiment_revision(key, checkpoint, allow_archived=True)
    runner["experiment_revision"] = get_experiment(key).RUNNER["experiment_revision"]
    validate_experiment_revision(key, checkpoint)
    with pytest.raises(ValueError, match="original " + key):
        validate_archived_checkpoint(key, checkpoint)


@pytest.mark.parametrize(("key", "revision"), [
    ("g12_v1", "v3_lin_vel_z_0p8_platform_trunk_hip_1p8"),
    ("g12_v1", "v3_maneuver_step_wheel_0p02"),
    ("g12_v1", "v3_flat_rough_maneuver_wheel_0p02"),
    ("g12_v1", "v3_slope_maneuver_stair_lateral"),
    ("g12_v1", "v3_slope_maneuver_ordinary_smoothing_0p01"),
    ("g12_v1", "v8_matched_rewards_dual_critic"),
    ("g12_v1", "v8_matched_dual_step_0p15"),
    ("g12_v1", "dual_maneuver_smoothing_0p015"),
    ("g12_v1", "dual_maneuver_thresholds_0p10"),
    ("g12_v8", "v1_three_task_maneuver_critic"),
    ("g12_v8", "v1_three_task_step_0p15"),
    ("g12_v8", "three_task_maneuver_smoothing_0p015"),
    ("g12_v4", "m20_posture_height_0p53"),
    ("g12_v5", "m20_posture_height_0p53_run_still_0p06"),
    ("g12_v5", "v4_stairs12_gravel8_rubble8"),
    ("g12_v5", "v4_hip_action_smoothness"),
    ("g12_v5", "v4_hip_action_smoothness_rates_0p01"),
])
def test_earlier_height_conditioned_revisions_can_be_used_for_inference(key, revision):
    from experiments.registry import validate_experiment_revision

    runner = {"experiment_key": key, "experiment_revision": revision}
    checkpoint = {"train_config": {"runner": runner}}
    validate_experiment_revision(key, checkpoint, allow_archived=True)
    group = get_experiment(key)
    assert inference_experiment_config(key, checkpoint) == (group.TASK_NAME, group.POLICY)
    with pytest.raises(ValueError, match="earlier revision"):
        validate_experiment_revision(key, checkpoint)


def test_v1_uses_wf_for_unversioned_inference_but_requires_current_revision_to_resume():
    from experiments.registry import validate_experiment_revision

    key = "g12_v1"
    group = get_experiment(key)
    runner = {"experiment_key": key}
    checkpoint = {"train_config": {"runner": runner}}
    with pytest.raises(ValueError, match="earlier revision"):
        validate_experiment_revision(key, checkpoint)
    task, policy = inference_experiment_config(key, checkpoint)
    assert task == get_experiment("g7_v2").TASK_NAME
    assert policy["critic_task_count"] == 2
    runner["experiment_revision"] = group.REVISION
    validate_experiment_revision(key, checkpoint)
    assert inference_experiment_config(key, checkpoint) == (group.TASK_NAME, group.POLICY)
    runner["experiment_revision"] = "unknown"
    with pytest.raises(ValueError, match="earlier revision"):
        inference_experiment_config(key, checkpoint)


@pytest.mark.parametrize("legacy_group", ["g12_v1", "g12_v4", "g12_v5"])
def test_batch_play_uses_each_registered_or_archived_entry_once(monkeypatch, legacy_group):
    from experiments import play_all
    from experiments.registry import ARCHIVED_PLATFORM_EXPERIMENTS

    calls = []

    def record(command):
        calls.append(command[1:command.index("--checkpoint_path")])
        return SimpleNamespace(returncode=0)

    def load_checkpoint(path):
        key = Path(path).parent.name
        assert key in ("g12_v1", "g12_v4", "g12_v5")
        runner = {"experiment_key": key} if key == legacy_group else get_experiment(key).RUNNER
        return {"train_config": {"runner": runner}}

    monkeypatch.setattr(sys, "argv", ["play_all.py"])
    monkeypatch.setattr(play_all, "resolve_checkpoint", lambda experiment: experiment + "/model_10.pt")
    monkeypatch.setattr(play_all, "load_cts_checkpoint", load_checkpoint)
    monkeypatch.setattr(play_all.subprocess, "run", record)
    assert play_all.main() == 0
    scripts = play_all.REPO_ROOT / "experiments"
    expected = [[str(scripts / key / "play.py")] for key in EXPERIMENT_KEYS]
    expected[EXPERIMENT_KEYS.index(legacy_group)] = [str(scripts / "play_archived.py"), "--group", legacy_group]
    expected.extend([str(scripts / "play_archived.py"), "--group", key]
                    for key in ARCHIVED_PLATFORM_EXPERIMENTS if key not in EXPERIMENT_KEYS)
    assert calls == expected


@pytest.mark.parametrize("key", ["g12_v4", "g12_v5"])
def test_batch_play_reports_a_corrupt_mixed_checkpoint(tmp_path, monkeypatch, capsys, key):
    from experiments import play_all

    checkpoint = tmp_path / "model_10.pt"
    checkpoint.write_bytes(b"invalid")
    monkeypatch.setattr(sys, "argv", ["play_all.py", "--groups", key])
    monkeypatch.setattr(play_all, "resolve_checkpoint", lambda experiment: str(checkpoint))
    assert play_all.main() == 1
    assert "Failed experiments: " + key in capsys.readouterr().err


def test_upload_competes_with_newest_training_run(tmp_path, monkeypatch):
    monkeypatch.setattr(export_script, "REPO_ROOT", str(tmp_path))
    experiment = "nezha_moe_cts/g12_v1"
    upload = tmp_path / "logs/g12_v1/model_20000.pt"
    upload.parent.mkdir(parents=True)
    upload.write_bytes(b"upload")
    assert export_script.resolve_checkpoint(experiment=experiment) == str(upload)
    run = tmp_path / "logs" / experiment / "training"
    run.mkdir(parents=True)
    (run / "model_20000.pt").write_bytes(b"run")
    with pytest.raises(ValueError, match="explicit checkpoint"):
        export_script.resolve_checkpoint(experiment=experiment)
    (run / "model_21000.pt").touch()
    assert export_script.resolve_checkpoint(experiment=experiment) == str(run / "model_21000.pt")


@pytest.fixture(scope="module")
def experiment_checkpoints(tmp_path_factory):
    """Run real PPO and distillation before exercising persistence boundaries."""
    root = tmp_path_factory.mktemp("cts_experiment_checkpoints")
    with pytest.MonkeyPatch.context() as patch:
        module = load_config_module(patch)
        mixed_cfg = clone_config(module.NezhaMoECTSCfg())
        get_experiment("g12_v4").configure_environment(mixed_cfg)
        v13_cfg = clone_config(module.NezhaMoECTSCfg())
        get_experiment("g12_v13").configure_environment(v13_cfg)
        v14_cfg = clone_config(module.NezhaMoECTSCfg())
        get_experiment("g12_v14").configure_environment(v14_cfg)
        v13_policy_defaults = vars(clone_config(module.NezhaMoECTSCfgPPO().policy))

    class MixedVectorEnv(FakeVectorEnv):
        env_cfg = mixed_cfg.env

        def __init__(self):
            self.num_one_step_obs = self.env_cfg.num_one_step_observations
            self.num_obs = self.env_cfg.num_observations
            self.num_privileged_obs = self.env_cfg.num_privileged_obs
            super().__init__()
            self.observation_config = self.env_cfg.observation_config
            self.high_platform_mask = torch.arange(self.num_envs) % 2 == 0

    class V13VectorEnv(MixedVectorEnv):
        env_cfg = v13_cfg.env

    class V14VectorEnv(MixedVectorEnv):
        env_cfg = v14_cfg.env

    result = {}
    specifications = {key: get_experiment(key).POLICY for key in TRAINED_GROUPS}
    for field in ("expert_num", "actor_expert_num", "critic_expert_num"):
        specifications[field + "_4"] = {**EXPECTED_MOE, field: 4}
    for i, (label, policy_config) in enumerate(specifications.items()):
        torch.manual_seed(100 + i)
        settings = runner_config()
        if label in G12_V13_MOE_GROUPS:
            settings["policy"].update(v13_policy_defaults)
        settings["policy"].update(policy_config)
        # Expert-count controls must have the same experiment key as their target.
        key = label if label in TRAINED_GROUPS else "g7_v2"
        settings["runner"].update(get_experiment(key).RUNNER)
        settings["runner"].update(
            run_name="original_" + label,
            wandb_tags=["saved-checkpoint", label], wandb_notes="Prior run metadata",
        )
        if key == "g12_v14":
            env = V14VectorEnv()
        elif key in G12_V13_MOE_GROUPS:
            env = V13VectorEnv()
        else:
            env = MixedVectorEnv() if key in VALUE_CONTROL_GROUPS else FakeVectorEnv()
        runner = MoECTSOnPolicyRunner(env, settings)
        runner.learn(1)
        path = root / (label + ".pt")
        runner.save(path)
        result[label] = (path, runner)
    return result


MISMATCHES = (
    ("g12_v1", "g12_v2", "experiment_key|checkpoint from"),
    ("g12_v2", "g12_v1", "experiment_key|checkpoint from"),
    ("g12_v4", PLATFORM_V4_SINGLE_VALUE_EXPERIMENT, "experiment_key|checkpoint from"),
    (PLATFORM_V4_SINGLE_VALUE_EXPERIMENT, "g12_v4", "experiment_key|checkpoint from"),
    ("g12_v12", "g12_v12_single", "experiment_key|checkpoint from"),
    ("g12_v12_single", "g12_v12", "experiment_key|checkpoint from"),
    ("g12_v12_label_single", "g12_v12_single", "experiment_key|checkpoint from"),
    ("g12_v12_label_dual", "g12_v12", "experiment_key|checkpoint from"),
    ("g12_v12", "g12_v12_random_dual", "experiment_key|checkpoint from"),
    ("g12_v12_random_dual", "g12_v12", "experiment_key|checkpoint from"),
    ("g12_v13", "g12_v13_mlp", "experiment_key|checkpoint from"),
    ("g12_v13_student_actor_moe", "g12_v13", "experiment_key|checkpoint from"),
    ("g12_v13_actor_moe", "g12_v13_actor_critic_moe", "experiment_key|checkpoint from"),
    ("g7_v2", "expert_num_4", "expert_num"),
    ("g7_v2", "actor_expert_num_4", "actor_expert_num"),
    ("g7_v2", "critic_expert_num_4", "critic_expert_num"),
)


@pytest.mark.parametrize("key,checkpoint_name,error", MISMATCHES)
@pytest.mark.parametrize("entry", ["make_env", "make_alg_runner"])
def test_explicit_resume_rejects_mismatched_structure_before_allocating_or_restoring(
        tmp_path, cpu_task_registry, experiment_checkpoints, key, checkpoint_name, error, entry):
    path, _ = experiment_checkpoints[checkpoint_name]
    config = training_config(key, str(path))
    original = config_dict(cpu_task_registry, config)
    cpu_task_registry.register("test", FakeVectorEnv, SimpleNamespace(), config)
    args = training_args()
    output_root = tmp_path / "new_run"
    with pytest.raises(ValueError, match=error):
        if entry == "make_env":
            cpu_task_registry.make_env("test", args=args)
        else:
            cpu_task_registry.make_alg_runner(
                FakeVectorEnv(), "test", args=args, log_root=str(output_root),
            )
    assert config_dict(cpu_task_registry, config) == original
    assert not output_root.exists()
    assert not hasattr(args, "cts_resume_path")


@pytest.mark.parametrize("key", TRAINED_GROUPS)
def test_each_group_trains_resumes_both_optimizers_and_exports(
        tmp_path, monkeypatch, cpu_task_registry, experiment_checkpoints, key):
    path, original = experiment_checkpoints[key]
    checkpoint = cts_checkpoint.load_cts_checkpoint(path)
    expected = expected_structure(key)
    assert {field: checkpoint["policy_config"][field] for field in STRUCTURE_FIELDS} == expected
    dual_value = key in DUAL_VALUE_GROUPS or key in G12_V13_MOE_GROUPS or key == "g12_v14"
    assert checkpoint["policy_config"]["critic_task_count"] == (2 if dual_value else 1)
    if key in G12_V13_MOE_GROUPS:
        assert (original.env.num_obs, original.env.num_privileged_obs) == (232, 316)
        assert checkpoint["policy_config"]["latent_dim"] == 32
    task, policy_cfg = inference_experiment_config(key, checkpoint)
    assert task == get_experiment(key).TASK_NAME
    cts_checkpoint.validate_checkpoint_policy(checkpoint, policy_cfg)
    config = training_config(key, str(path))
    config.policy.actor_hidden_dims = [64]  # Saved widths are authoritative on resume.
    cpu_task_registry.register("test", FakeVectorEnv, SimpleNamespace(), config)
    restored, restored_config = cpu_task_registry.make_alg_runner(
        type(original.env)(), "test", args=training_args(), log_root=str(tmp_path / "resume"),
    )
    assert restored_config.runner.experiment_key == key
    assert restored_config.runner.experiment_name == get_experiment(key).RUNNER["experiment_name"]
    for field in ("wandb_group", "wandb_tags", "wandb_notes"):
        assert getattr(restored_config.runner, field) == get_experiment(key).RUNNER[field]
    assert restored.current_learning_iteration == original.current_learning_iteration == 1
    assert_nested_equal(original.alg.actor_critic.state_dict(), restored.alg.actor_critic.state_dict())
    assert_nested_equal(original.alg.optimizer.state_dict(), restored.alg.optimizer.state_dict())
    assert_nested_equal(original.alg.optimizer_stu_enc.state_dict(), restored.alg.optimizer_stu_enc.state_dict())
    restored.learn(1)
    assert restored.current_learning_iteration == 2
    for optimizer in (restored.alg.optimizer, restored.alg.optimizer_stu_enc):
        assert optimizer.state
        assert all(state["step"].item() == 4 for state in optimizer.state.values())
    events = EventAccumulator(restored.log_dir).Reload()
    tags = events.Tags()["scalars"]
    assert "Loss/mean_latent_loss" in tags
    if key in VALUE_CONTROL_GROUPS or key in G12_V13_MOE_GROUPS or key == "g12_v14":
        for task in ("ordinary", "high_platform"):
            assert events.Scalars(f"Value/{task}/samples")[-1].value > 0
    for prefix, count in (
        ("Experts/", expected["expert_num"]),
        ("ActorExperts/", expected["actor_expert_num"]),
        ("CriticExperts/", expected["critic_expert_num"]),
    ):
        if not count:
            assert not any(tag.startswith(prefix) for tag in tags)
            continue
        entropy = events.Scalars(prefix + "gate_entropy")[-1].value
        assert 0 <= entropy <= float(torch.log(torch.tensor(float(count)))) + 1e-6
        usage = [events.Scalars(prefix + "expert_%d_usage" % i)[-1].value for i in range(count)]
        assert all(0 <= value <= 1 for value in usage)
        assert sum(usage) == pytest.approx(1.0, abs=1e-6)
    saved = tmp_path / "continued.pt"
    restored.save(saved)
    output = tmp_path / "deployment" / "policy.pt"
    monkeypatch.setattr(sys, "argv", ["export.py", "--checkpoint", str(saved), "--output", str(output)])
    assert export_main(key) == str(output)
    deployed = torch.jit.load(str(output))
    history = torch.randn(3, restored.env.num_obs)
    privileged = torch.randn(3, restored.env.num_privileged_obs)
    policy = restored.alg.actor_critic
    assert deployed.get_student_encoder_type() == expected["student_encoder_type"]
    assert deployed.get_num_experts() == expected["expert_num"]
    assert deployed.get_actor_type() == expected["actor_type"]
    assert deployed.get_num_actor_experts() == expected["actor_expert_num"]
    assert not any(name.startswith(("critic.", "teacher_encoder.")) for name, _ in deployed.named_parameters())
    with torch.no_grad():
        actions = policy.act_inference(history)
        assert actions.shape == (3, FakeVectorEnv.num_actions)
        assert torch.isfinite(actions).all()
        assert torch.allclose(deployed(history), actions, atol=1e-6, rtol=1e-5)
        if key in ("g12_v13", "g12_v13_student_actor_moe"):
            captured, weights = act_with_expert_weights(policy, history)
            torch.testing.assert_close(captured, actions)
            torch.testing.assert_close(weights["student"], deployed.get_expert_probabilities(history))
            torch.testing.assert_close(weights["actor"], deployed.get_actor_expert_probabilities(history))
        for teacher in (True, False):
            values = policy.evaluate(history, privileged, is_teacher=teacher,
                                     platform_mask=torch.tensor([True, False, True]))
            assert values.shape == (3, 1)
            assert torch.isfinite(values).all()
        for actual, reference, count in (
            (deployed.get_expert_probabilities(history), policy.get_expert_probabilities(history), expected["expert_num"]),
            (deployed.get_actor_expert_probabilities(history), policy.get_actor_expert_probabilities(history), expected["actor_expert_num"]),
        ):
            assert actual.shape == (3, count)
            assert torch.allclose(actual, reference, atol=1e-6, rtol=1e-5)
            if count:
                assert torch.allclose(actual.sum(dim=-1), torch.ones(3), atol=1e-6)
    runtime_kwargs = {
        "default_dof_pos": [0.0] * 16, "p_gains": [10.0] * 16,
        "d_gains": [2.0] * 16, "torque_limits": [100.0] * 16,
    }
    runtime = NezhaCTSPolicyRuntime(str(output), expected_policy=get_experiment(key).POLICY, **runtime_kwargs)
    assert {field: runtime.policy_config[field] for field in STRUCTURE_FIELDS} == expected
    for step in range(3):
        if step == 2:
            runtime.reset()
        if key == "g12_v14":
            expected_target = runtime.previous_actions.reshape(4, 4)[:, :3].flatten() * .25
        actions, torques = runtime.step(
            [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.5, 0.0, 0.0],
            [0.0] * 16, [0.1 * step] * 16,
        )
        assert actions.shape == torques.shape == (16,)
        if key == "g12_v14":
            torch.testing.assert_close(runtime.observations.buffer[0, -1, -12:], expected_target)
        assert torch.isfinite(actions).all() and torch.isfinite(torques).all()
        assert runtime.expert_probabilities().shape == (expected["expert_num"],)
    for type_field, count_field in (
        ("student_encoder_type", "expert_num"),
        ("actor_type", "actor_expert_num"),
        ("critic_type", "critic_expert_num"),
    ):
        wrong = dict(expected)
        wrong[type_field] = "mlp" if expected[type_field] == "moe" else "moe"
        wrong[count_field] = 0 if wrong[type_field] == "mlp" else 8
        with pytest.raises(ValueError, match=type_field):
            NezhaCTSPolicyRuntime(str(output), expected_policy=wrong, **runtime_kwargs)
        if expected[type_field] == "moe":
            wrong = {**expected, count_field: 4}
            with pytest.raises(ValueError, match=count_field):
                NezhaCTSPolicyRuntime(str(output), expected_policy=wrong, **runtime_kwargs)


def test_dual_value_ablation_without_revision_cannot_be_replayed_as_wf(experiment_checkpoints):
    key = "g12_v12_label_dual"
    path, _ = experiment_checkpoints[key]
    checkpoint = cts_checkpoint.load_cts_checkpoint(path)
    runner = checkpoint["train_config"]["runner"]
    runner.pop("experiment_revision")
    with pytest.raises(ValueError, match="revision"):
        inference_experiment_config(key, checkpoint)
    runner.pop("experiment_key")
    with pytest.raises(ValueError, match="checkpoint from " + key):
        inference_experiment_config(key, checkpoint)


@pytest.mark.parametrize("key,checkpoint_name,error", MISMATCHES)
@pytest.mark.parametrize("existing_output", [False, True])
def test_wrong_group_export_cannot_create_or_overwrite_policy(
        tmp_path, monkeypatch, experiment_checkpoints, key, checkpoint_name, error, existing_output):
    checkpoint_path, _ = experiment_checkpoints[checkpoint_name]
    output = tmp_path / "exported" / "policy.pt"
    original = b"existing deployable policy must survive failed export"
    if existing_output:
        output.parent.mkdir()
        output.write_bytes(original)
    monkeypatch.setattr(sys, "argv", ["export.py", "--checkpoint", str(checkpoint_path),
                                     "--output", str(output)])
    with pytest.raises(ValueError, match=error):
        export_main(key)
    if existing_output:
        assert output.read_bytes() == original
        assert sorted(path.name for path in output.parent.iterdir()) == ["policy.pt"]
    else:
        assert not output.parent.exists()


@pytest.mark.parametrize("module_field,count_field,prefix", [
    ("student_encoder_type", "expert_num", "student"),
    ("actor_type", "actor_expert_num", "actor"),
    ("critic_type", "critic_expert_num", "critic"),
])
def test_checkpoint_cannot_relabel_saved_moe_weights_as_mlp(
        experiment_checkpoints, module_field, count_field, prefix):
    path, _ = experiment_checkpoints["g7_v2"]
    checkpoint = cts_checkpoint.load_cts_checkpoint(path)
    checkpoint["policy_config"][module_field] = "mlp"
    checkpoint["policy_config"][count_field] = 0
    with pytest.raises(ValueError, match=prefix):
        cts_checkpoint.validate_cts_checkpoint(checkpoint)
