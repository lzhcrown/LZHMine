#!/usr/bin/env python
"""Evaluate the deployed CTS student in Isaac Gym, including one environment."""

from itertools import count
import os
from pathlib import Path

if __package__:
    from ._bootstrap import configure_runtime
else:
    from _bootstrap import configure_runtime

configure_runtime(isaac_gym=True)

import isaacgym  # noqa: F401 - Isaac Gym must be imported before torch.
import torch

from experiments.registry import DEFAULT_TASK_NAME
from legged_gym.envs import *  # noqa: F401,F403 - registers tasks
from legged_gym.utils import get_args, task_registry
from legged_gym.scripts._joint_angles import open_joint_angles
from legged_gym.scripts._platform_play import configure_fixed_platform
from legged_gym.scripts._platform_trace import open_platform_trace
from legged_gym.scripts._play_env import DreamwaqStudentPlayEnv, StudentPlayEnv
from legged_gym.terrains.dreamwaq_highplatform import PROFILE as DREAMWAQ_TERRAIN
from legged_gym.terrains.w1w2 import PROFILE as W1W2_TERRAIN
from legged_gym.terrains.g12_mixed import PROFILE as MIXED_TERRAIN
from legged_gym.evaluation.timing import MAX_ATTEMPT_SECONDS
from legged_gym.evaluation.experts import motion_mode
from legged_gym.scripts.export_nezha_moe_cts import DEFAULT_EXPORT_PATH, resolve_checkpoint
from rsl_rl.utils.cts_checkpoint import (
    load_cts_checkpoint, policy_from_checkpoint, validate_checkpoint_actor, validate_checkpoint_policy,
)
from rsl_rl.utils.cts_export import CTSStudentExporter


PLAY_ARGUMENTS = [
    {"name": "--checkpoint_path", "type": str, "help": "Explicit CTS model_<iteration>.pt path."},
    {"name": "--command_x", "type": float, "help": "Default 1.0 m/s for traversal; zero for recovery."},
    {"name": "--command_y", "type": float, "default": 0.0},
    {"name": "--command_yaw", "type": float, "default": 0.0},
    {"name": "--play_steps", "type": int,
     "help": "Limit playback control steps. Headless defaults to 5000 locomotion steps or one full recovery attempt."},
    {"name": "--play_num_envs", "type": int, "default": 1},
    {"name": "--recovery", "action": "store_true", "default": False,
     "help": "Play independent recovery episodes with the G13 joint student."},
    {"name": "--recovery_pose", "type": str, "choices": ["random", "left", "right", "back", "prone"],
     "help": "Recovery release orientation. Episodes are scored by the actual posture at takeover."},
    {"name": "--recovery_episodes", "type": int, "help": "Completed recovery episodes per environment."},
    {"name": "--recovery_csv", "type": str, "help": "Write one result per recovery episode to a new CSV."},
    {"name": "--terrain", "type": str, "help": "Recovery accepts mixed, flat, stairs or slope."},
    {"name": "--stair_level", "type": int,
     "help": "Play a fixed zero-based W1W2 stair level; defaults to an initial curriculum level."},
    {"name": "--stair_direction", "choices": ["up", "down"], "type": str,
     "help": "Play native W1W2 stairs in this direction; a single native environment defaults to up."},
    {"name": "--platform_shape", "type": str, "choices": ["block", "pit"],
     "help": "Use a fixed WF platform for student play, together with --platform_height."},
    {"name": "--platform_height", "type": float,
     "help": "Block height or pit depth in metres, rounded to the terrain grid."},
    {"name": "--platform_width", "type": float,
     "help": "Optional full side of the square platform in metres, rounded to the WF horizontal grid."},
    {"name": "--platform_trace", "type": str,
     "help": "Write env 0 pose, joint targets and wheel contacts into a new CSV during fixed-platform play."},
    {"name": "--joint-angles-csv", "type": str,
     "help": "Write joint angles, leg targets, raw actor actions, velocity commands and measurements, wheel forces and expert weights."},
    {"name": "--joint_angles_csv", "type": str, "help": "Alias for --joint-angles-csv."},
    {"name": "--enable_domain_rand", "action": "store_true", "default": False},
    {"name": "--enable_noise", "action": "store_true", "default": False},
    {"name": "--no_export", "action": "store_true", "default": False},
    {"name": "--export_name", "type": str, "help": "Optional .pt filename in the shared MuJoCo policy directory."},
    {"name": "--gate_log_interval", "type": int, "default": 100},
]


def _fixed_commands(env, observations, command):
    """Keep fixed commands consistent even when episode resets resample them."""
    value = torch.as_tensor(command, dtype=observations.dtype, device=env.device)
    env.commands[:, :3] = value
    offset = 0
    frame_offset = 0
    length = int(env.observation_config["history_length"])
    for term in env.observation_config["proprioceptive_terms"]:
        width = term["dim"]
        if term["name"] == "velocity_commands":
            scaled = value.clamp(*term["clip"]) * value.new_tensor(term["scale"])
            observations[:, offset:offset + width * length] = scaled.repeat(length)
            env.observation_history.buffer[:, :, frame_offset:frame_offset + width] = scaled
            env.current_obs[:, frame_offset:frame_offset + width] = scaled
        offset += width * length
        frame_offset += width
    return observations


def _configure_traversal_play(env_cfg, args):
    env_cfg.env.episode_length_s = MAX_ATTEMPT_SECONDS
    env_cfg.commands.heading_command = False
    env_cfg.commands.curriculum = False
    env_cfg.commands.resampling_time = env_cfg.env.episode_length_s * 1000.0
    for name, value in (("lin_vel_x", args.command_x), ("lin_vel_y", args.command_y), ("ang_vel_yaw", args.command_yaw)):
        setattr(env_cfg.commands.ranges, name, [value, value])
    env_cfg.terrain.mesh_type = args.terrain
    # Build the native graded map before freezing the difficulty for playback.
    profile = env_cfg.terrain.generator_profile
    native_w1w2 = profile in (W1W2_TERRAIN, MIXED_TERRAIN)
    env_cfg.terrain.curriculum = (native_w1w2 or profile == DREAMWAQ_TERRAIN) and args.terrain != "plane"
    env_cfg.terrain.measure_heights = True
    height = configure_fixed_platform(env_cfg.terrain, args.platform_shape, args.platform_height,
                                      args.play_num_envs, args.platform_width)
    level, direction = getattr(args, "stair_level", None), getattr(args, "stair_direction", None)
    stair_map = native_w1w2 and args.terrain != "plane" and height is None
    if (level is not None or direction is not None) and not stair_map:
        raise ValueError("--stair_level and --stair_direction require a native W1W2 stair map")
    if stair_map:
        env_cfg.terrain.play_stair_direction = direction
        if direction is None and (args.play_num_envs == 1 or level is not None):
            env_cfg.terrain.play_stair_direction = "up"
        env_cfg.terrain.play_stair_level = level
    if height is not None:
        width = env_cfg.terrain.wf_sub_terrains["platform_" + args.platform_shape]["platform_width"]
        print("Fixed {} | height {:.3f} m | width {:.3f} m | initial yaw 0 | command ({}, {}, {})".format(
            args.platform_shape, height, width, args.command_x, args.command_y, args.command_yaw))
    if profile == MIXED_TERRAIN:
        from legged_gym.scripts._mixed_course_play_env import MixedCourseStudentPlayEnv
        play_env = MixedCourseStudentPlayEnv
    elif native_w1w2:
        from legged_gym.scripts._w1w2_play_env import W1W2StudentPlayEnv
        play_env = W1W2StudentPlayEnv
    elif getattr(env_cfg.rewards, "platform_reward_profile", None) == "dreamwaq_cts":
        play_env = DreamwaqStudentPlayEnv
    else:
        play_env = StudentPlayEnv
    return play_env, height


def play(args, task_name=DEFAULT_TASK_NAME, export_path=None,
         expected_actor_type=None, expected_actor_expert_num=None, expected_policy=None, archived_group=None):
    from experiments.common import inference_experiment_config
    from experiments.registry import validate_archived_checkpoint

    if args.play_num_envs < 1 or (args.play_steps is not None and args.play_steps < 1):
        raise ValueError("play_num_envs and play_steps must be positive")
    export_path = Path(export_path or DEFAULT_EXPORT_PATH)
    export_name = getattr(args, "export_name", None)
    if export_name:
        if Path(export_name).name != export_name or Path(export_name).suffix != ".pt":
            raise ValueError("--export_name must be a .pt filename in the shared policy directory")
        export_path = export_path.with_name(export_name)
    joint_csv = getattr(args, "joint_angles_csv", None)
    if joint_csv and args.platform_trace:
        if Path(joint_csv).expanduser().resolve() == Path(args.platform_trace).expanduser().resolve():
            raise ValueError("--joint-angles-csv and --platform_trace require separate output files")
    args.task = task_name
    # This entry point loads the student directly, without constructing a trainer.
    args.resume = False
    args.num_envs = args.play_num_envs
    env_cfg, train_cfg = task_registry.get_cfgs(name=task_name)
    experiment = args.experiment_name or train_cfg.runner.experiment_name
    path = resolve_checkpoint(args.checkpoint_path, args.load_run, experiment)
    if not args.checkpoint_path and args.checkpoint not in (None, "-1"):
        filename = "best_policy.pt" if args.checkpoint == "best_policy" else "model_{}.pt".format(args.checkpoint)
        path = os.path.join(os.path.dirname(path), filename)
    checkpoint = load_cts_checkpoint(path, map_location="cpu")
    if archived_group is None:
        env_task_name, expected_policy = inference_experiment_config(
            train_cfg.runner.experiment_key, checkpoint, expected_policy)
        if env_task_name != task_name:
            env_cfg, _ = task_registry.get_cfgs(env_task_name)
    else:
        validate_archived_checkpoint(archived_group, checkpoint)
        expected_policy = checkpoint["policy_config"]
    validate_checkpoint_policy(checkpoint, expected_policy, inference=True)
    validate_checkpoint_actor(checkpoint, expected_actor_type, expected_actor_expert_num)
    if checkpoint.get("environment_config"):
        task_registry.restore_environment_config(env_cfg, checkpoint["environment_config"])
        task_registry._restore_asset_path(env_cfg)
    joint = hasattr(env_cfg, "joint_recovery")
    if getattr(args, "recovery", False):
        if joint:
            env_cfg = env_cfg.joint_recovery
        elif not hasattr(env_cfg, "recovery"):
            raise ValueError("--recovery requires a joint or recovery-only experiment")
    env_cfg.env.observation_config = checkpoint["observation_config"]
    env_cfg.env.num_envs = args.play_num_envs
    recovery = hasattr(env_cfg, "recovery")
    if args.command_x is None:
        args.command_x = 0.0 if recovery else 1.0
    if args.terrain is None:
        args.terrain = "mixed" if recovery else "trimesh"
    env_cfg.sim.physx.max_gpu_contact_pairs = max(2 ** 10, args.play_num_envs * 256)
    env_cfg.noise.add_noise = args.enable_noise
    if not args.enable_domain_rand:
        for name in dir(env_cfg.domain_rand):
            if name.startswith("randomize_") or name in ("disturbance", "push_robots", "delay"):
                if isinstance(getattr(env_cfg.domain_rand, name), bool):
                    setattr(env_cfg.domain_rand, name, False)
    if recovery:
        from legged_gym.scripts._recovery_play import configure_recovery_play, play_recovery
        configure_recovery_play(env_cfg, args)
        from legged_gym.envs.nezha.recovery_env import NezhaRecoveryEnv
        play_env = NezhaRecoveryEnv
    else:
        if args.terrain not in ("plane", "heightfield", "trimesh"):
            raise ValueError("terrain must be plane, heightfield or trimesh")
        if any(getattr(args, name, None) is not None for name in
               ("recovery_pose", "recovery_episodes", "recovery_csv")):
            raise ValueError("Recovery playback options require --recovery for g13_v1 or a recovery experiment")
        play_env, height = _configure_traversal_play(env_cfg, args)
    env, _ = task_registry.make_env(name=task_name, args=args, env_cfg=env_cfg, env_class=play_env)
    env.cfg.terrain.curriculum = False
    env.reset()
    policy = policy_from_checkpoint(checkpoint, device=env.device).eval()
    if policy.num_actor_obs != env.num_obs:
        raise ValueError("Evaluation environment history does not match the checkpoint")
    if not args.no_export:
        CTSStudentExporter(policy, checkpoint["observation_config"], checkpoint.get("control_config")).export(export_path)
        print("Student exported to {}".format(export_path))
    if recovery:
        return play_recovery(env, policy, args)
    command = (args.command_x, args.command_y, args.command_yaw)
    observations = _fixed_commands(env, env.get_observations(), command)
    mode = motion_mode(policy, observations)
    rewards = 0.0
    resets = 0
    total_steps = args.play_steps if args.play_steps is not None else (5000 if args.headless else None)
    terrains = env.terrain_names() if joint_csv else ()
    with torch.inference_mode(), open_platform_trace(args.platform_trace, env, command,
                                                    args.platform_shape, height) as trace, \
            open_joint_angles(joint_csv, env, archived_group or train_cfg.runner.experiment_key, terrains,
                              student_experts=policy.expert_num, actor_experts=policy.actor_expert_num) as joint_angles:
        env.joint_angles = joint_angles
        if joint_angles is not None:
            joint_angles.start()
        for step in (count() if total_steps is None else range(total_steps)):
            scan = env.get_student_height_scan() if policy.student_frozen_terrain else None
            actions, student_weights, actor_weights, _, _ = policy.act_inference_with_diagnostics(
                observations, scan, **mode)
            if joint_angles is not None:
                joint_angles.begin_step(student_weights, actor_weights, actions, observations)
            if args.gate_log_interval > 0 and step % args.gate_log_interval == 0:
                weights = student_weights.mean(dim=0).cpu().tolist()
                print("step {} | {}".format(step, " ".join(
                    "expert_{}={:.3f}".format(i, weight) for i, weight in enumerate(weights)
                )))
            result = env.step(actions)
            observations, reward, done = result[0], result[2], result[3]
            observations = _fixed_commands(env, observations, command)
            terminal_reasons = env.terminal_reasons
            for env_id, reason in terminal_reasons.items():
                print(f"step {step + 1} env {env_id} | {reason} | restarting", flush=True)
            if joint_angles is not None and terminal_reasons:
                joint_angles.start(list(terminal_reasons))
            if trace is not None:
                trace.record(step + 1, done, terminal_reasons.get(0, ""))
            rewards += reward.mean().item()
            resets += len(terminal_reasons)
    print("Student evaluation: {} steps, mean reward/step {:.4f}, {} episode resets".format(
        total_steps, rewards / total_steps, resets
    ))


if __name__ == "__main__":
    play(get_args(extra_custom_parameters=PLAY_ARGUMENTS))
