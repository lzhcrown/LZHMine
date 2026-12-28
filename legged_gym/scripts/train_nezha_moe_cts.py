#!/usr/bin/env python
"""Train WF concurrent teacher/student MoE on Nezha in Isaac Gym."""

if __package__:
    from ._bootstrap import configure_runtime
else:
    from _bootstrap import configure_runtime

configure_runtime(isaac_gym=True)

import isaacgym  # noqa: F401 - Gym must initialize before torch
from experiments.registry import DEFAULT_TASK_NAME
from legged_gym.envs import *  # noqa: F401,F403 - registers the task
from legged_gym.utils import get_args, task_registry


def train(args, task_name=DEFAULT_TASK_NAME):
    modes = [bool(getattr(args, key, False)) for key in ("init_from", "resume", "from_scratch")]
    if sum(modes) > 1:
        raise ValueError("Choose only one of --init_from, --resume or --from_scratch")
    if args.num_envs is not None and args.num_envs < 2:
        raise ValueError("CTS training requires at least two environments")
    if args.max_iterations is not None and args.max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    args.task = task_name
    env, env_cfg = task_registry.make_env(name=args.task, args=args)
    try:
        return _train_env(args, env, env_cfg)
    finally:
        if hasattr(env, "close"):
            env.close()


def _train_env(args, env, env_cfg):
    runner, cfg = task_registry.make_alg_runner(env, name=args.task, args=args)
    print("Experiment={} | Task={}".format(getattr(cfg.runner, "experiment_key", "legacy"), args.task))
    if getattr(cfg.runner, "genesis_training", False):
        print("Genesis training | PPO lr={} | Value coefficient={} | Nezha domain randomization".format(
            runner.alg.learning_rate, runner.alg.value_loss_coef))
    if runner.alg.actor_critic.student_frozen_terrain:
        teacher_map = "frozen pretrained encoder" if runner.alg.actor_critic.teacher_frozen_terrain else "jointly trained attention"
        print("Student terrain=frozen pretrained encoder | Teacher terrain={} | Stage 1 source={}".format(
            teacher_map,
            (runner.initialization or {}).get("map_encoder_checkpoint", "locomotion checkpoint")))
    print("Nezha MoE-CTS | current={} history={} privileged={} actions={}".format(
        env.num_one_step_obs, env.num_obs, env.num_privileged_obs, env.num_actions,
    ))
    policy = runner.alg.actor_critic
    critic_description = (
        "task_mlp (ordinary / high_platform, independent)"
        if policy.critic_type == "task_mlp"
        else "{} ({})".format(policy.critic_type, policy.critic_expert_num)
    )
    print("Teacher envs={} | Student envs={} | Student={} ({}) | Actor={} ({}) | Critic={} | Logs={}".format(
        runner.alg.teacher_env_idxs.numel(), runner.alg.student_env_idxs.numel(),
        policy.student_encoder_type, policy.expert_num, policy.actor_type, policy.actor_expert_num,
        critic_description, runner.log_dir,
    ))
    if getattr(env, "recovery_mask", None) is not None:
        labels = env.get_critic_task_ids()
        for task, name in enumerate(runner.alg.critic_task_names):
            mask = labels == task
            print("{} | Active envs={}/{} | Teacher={} | Student={}".format(
                name, mask.sum().item(), env.num_envs, mask[runner.alg.teacher_env_idxs.to(mask.device)].sum().item(),
                mask[runner.alg.student_env_idxs.to(mask.device)].sum().item(),
            ))
    elif getattr(env, "high_platform_mask", None) is not None:
        mask = env.high_platform_mask
        print("High-platform reward | Active envs={}/{} | Teacher={} | Student={}".format(
            mask.sum().item(), env.num_envs, mask[runner.alg.teacher_env_idxs.to(mask.device)].sum().item(),
            mask[runner.alg.student_env_idxs.to(mask.device)].sum().item(),
        ))
    print("Action residual={} | Temporal coefficient={} | Start iteration={} | Additional iterations={}".format(
        runner.alg.actor_critic.residual_enabled, runner.alg.temporal_loss_coef,
        runner.current_learning_iteration, cfg.runner.max_iterations,
    ))
    print("Terrain={} | Curriculum={} | Speed ranges={} | Episode={} s | TensorBoard=enabled".format(
        env_cfg.terrain.generator_profile,
        getattr(env_cfg.commands, "curriculum_profile", "legacy"),
        env.wf_curriculum.range_curriculum if env.wf_curriculum is not None else env.command_ranges["lin_vel_x"],
        env_cfg.env.episode_length_s,
    ))
    runner.learn(cfg.runner.max_iterations,
                 init_at_random_ep_len=getattr(cfg.runner, "init_at_random_ep_len", True))


def training_args():
    args = get_args([
        {"name": "--viewer", "action": "store_true",
         "help": "Show the training viewer (training is headless by default)."},
        {"name": "--init_from", "type": str,
         "help": "Warm-start from a compatible policy, resetting the optimizers and retaining curriculum progress. "
                 "When transferring a shared critic to independent task critics, both task critics start fresh."},
        {"name": "--from_scratch", "action": "store_true", "default": False,
         "help": "Start training from fresh parameters."},
        {"name": "--genesis_training", "action": "store_true", "default": False,
         "help": "G12 v2 only. Apply Genesis PPO and domain randomization to all training tasks. "
                 "Resuming automatically restores the saved settings."},
    ])
    args.headless = args.headless or not args.viewer
    return args


if __name__ == "__main__":
    train(training_args())
