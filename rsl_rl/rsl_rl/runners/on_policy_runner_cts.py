"""Isaac Gym runner for concurrent teacher/student PPO and MoE distillation."""

import copy
import json
import os
import random
import statistics
import time
from collections import deque

import torch
import numpy as np

from rsl_rl.algorithms.moe_cts import TASK_NAMES, TERRAIN_TASK_NAMES, MoECTS
from rsl_rl.modules.actor_critic_moe_cts import ActorCriticMoECTS
from rsl_rl.utils.recovery_observations import LEG_INDICES
from rsl_rl.utils.cts_checkpoint import (
    ARCHITECTURE, FORMAT_VERSION, load_cts_checkpoint, normalize_policy_config,
    resolve_map_encoder_checkpoint,
)
from rsl_rl.utils.cts_initialization import (
    expand_critic_outputs, select_critic_outputs, transfer_skill_inputs, validate_initialization_source,
)


def _config_dict(value):
    """Serialize Gym config objects without importing Isaac Gym into the runner."""
    if isinstance(value, dict):
        return {key: _config_dict(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_config_dict(item) for item in value]
    if hasattr(value, "__dict__"):
        return {key: _config_dict(getattr(value, key)) for key in dir(value)
                if not key.startswith("_") and not callable(getattr(value, key))}
    return value


def _saved_task_names(checkpoint):
    # Three-output checkpoints predating named tasks always used the maneuver layout.
    runner = checkpoint.get("train_config", {}).get("runner", {})
    return tuple(runner.get("critic_task_names") or TASK_NAMES)


class MoECTSOnPolicyRunner:
    def __init__(self, env, train_cfg, log_dir=None, device="cpu", *,
                 map_encoder_checkpoint=None, resume_path=None, log_task_value_diagnostics=False):
        self.env = env
        self.device = device
        self.train_cfg = copy.deepcopy(train_cfg)
        self.cfg = self.train_cfg["runner"]
        self.log_dir = log_dir
        self.log_task_value_diagnostics = log_task_value_diagnostics
        self.observation_config = copy.deepcopy(env.observation_config)
        self.policy_config = normalize_policy_config(self.train_cfg["policy"])
        map_encoder_checkpoint = resolve_map_encoder_checkpoint(
            self.policy_config["teacher_frozen_terrain"] or self.policy_config["student_frozen_terrain"],
            map_encoder_checkpoint, resume_path is not None,
        )
        self.policy_config.update(
            num_actor_obs=env.num_obs,
            num_critic_obs=env.num_privileged_obs,
            num_one_step_obs=env.num_one_step_obs,
            num_actions=env.num_actions,
            history_length=int(self.observation_config["history_length"]),
            observation_dims=[term["dim"] for term in self.observation_config["proprioceptive_terms"]],
        )
        if self.cfg.get("policy_class_name", "ActorCriticMoECTS") != "ActorCriticMoECTS":
            raise ValueError("MoECTSOnPolicyRunner requires ActorCriticMoECTS")
        if self.cfg.get("algorithm_class_name", "MoECTS") != "MoECTS":
            raise ValueError("MoECTSOnPolicyRunner requires MoECTS")
        policy = ActorCriticMoECTS(**self.policy_config, observation_config=self.observation_config).to(device)
        if policy.teacher_map_attention and hasattr(env, "height_points"):
            policy.teacher_encoder.map_attention.validate_grid(env.height_points)
        if policy.teacher_frozen_terrain and hasattr(env, "height_points"):
            policy.teacher_encoder.validate_grid(env.height_points)
        self.initialization = None
        if map_encoder_checkpoint is not None:
            if policy.student_frozen_terrain:
                policy.student_moe_encoder.terrain_encoder.load_pretrained(map_encoder_checkpoint)
            else:
                policy.teacher_encoder.load_pretrained(map_encoder_checkpoint)
            self.initialization = {"map_encoder_checkpoint": map_encoder_checkpoint}
        policy.observation_config = copy.deepcopy(self.observation_config)
        self.alg = MoECTS(policy, num_envs=env.num_envs, device=device,
                          critic_task_names=self.cfg.get("critic_task_names"), **self.train_cfg["algorithm"])
        self.num_steps_per_env = int(self.cfg["num_steps_per_env"])
        env_cfg = getattr(env, "cfg", None)
        if self.alg.recovery_conditioned:
            # Persist even the default order so a resume cannot reinterpret
            # the third head as the legacy maneuver value.
            self.cfg["critic_task_names"] = list(self.alg.critic_task_names)
        recovery = getattr(getattr(env_cfg, "joint_recovery", env_cfg), "recovery", None)
        if recovery is not None:
            recovery.steps_per_iteration = self.num_steps_per_env
        # A warm start can change the rollout length. Keep both schedules on
        # the optimizer iteration clock, including a sampler created at reset.
        legbot = getattr(env, "legbot_rewards", None)
        if legbot is not None:
            legbot.cfg["steps_per_iteration"] = self.num_steps_per_env
        curricula = (getattr(env, "wf_curriculum", None), getattr(env, "legbot_commands", None))
        for curriculum in curricula:
            if curriculum is not None:
                curriculum.steps_per_iteration = self.num_steps_per_env
                curriculum.cfg["num_steps_per_iter"] = self.num_steps_per_env
        settings = getattr(getattr(env_cfg, "commands", None), "wf_settings", None)
        if settings is not None and (legbot is not None or any(c is not None for c in curricula)):
            settings["num_steps_per_iter"] = self.num_steps_per_env
        self.save_interval = int(self.cfg.get("save_interval", 50))
        if self.num_steps_per_env < 1 or self.save_interval < 1:
            raise ValueError("Rollout length and save interval must be positive")
        self.alg.init_storage(
            env.num_envs, self.num_steps_per_env,
            [env.num_obs], [env.num_privileged_obs], [env.num_actions],
        )
        self.current_learning_iteration = 0
        self.tot_timesteps = 0
        self.tot_time = 0.0
        self.writer = None
        self.wandb_run = None
        self._terrain_teacher_slots = None
        # Maneuver labels can change mid-episode. Terrain and dedicated
        # recovery slots have one reward task per episode.
        self._reward_task_names = TASK_NAMES[:2]
        if policy.critic_task_count == 3:
            self._reward_task_names = self.alg.critic_task_names
        elif getattr(env, "maneuver_overrides", None) is not None:
            self._reward_task_names = TASK_NAMES
        if (len(self._reward_task_names) == 3
                or any(term["name"] == "skill_id" for term in self.observation_config["privileged_terms"])):
            self._terrain_teacher_slots = torch.zeros(env.num_envs, dtype=torch.bool)
            self._terrain_teacher_slots[self.alg.teacher_env_idxs.cpu()] = True
        self._route_rng = None
        self._random_critic_mask = None
        if policy.critic_random_routing:
            # Keep pseudolabels independent of the policy and simulator random streams.
            self._route_rng = torch.Generator(device=device)
            self._route_rng.manual_seed(int(self.train_cfg.get("seed", 10)) ^ 0xD12)
        self.env.reset()
        if resume_path is not None:
            self.load(resume_path)
        elif self._route_rng is not None:
            self._resample_critic_routes()

    def _open_logs(self):
        if self.log_dir is None:
            return
        os.makedirs(self.log_dir, exist_ok=True)
        if self.writer is None:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(self.log_dir, flush_secs=10)
            self._flush_first_log = True
            with open(os.path.join(self.log_dir, "config.json"), "w", encoding="utf-8") as stream:
                json.dump({
                    "training": self.train_cfg,
                    "environment": _config_dict(self.env.cfg) if hasattr(self.env, "cfg") else {},
                    "observations": self.observation_config,
                    "policy": self.policy_config,
                    "initialization": self.initialization,
                }, stream, ensure_ascii=False, indent=2)
            # Make the run discoverable before the first rollout. Loss and
            # episode metrics are only available after actual training steps.
            self.writer.flush()
        if self.cfg.get("wandb_enabled", False) and self.wandb_run is None:
            import wandb
            self.wandb_run = wandb.init(
                project=os.environ.get("WANDB_PROJECT", self.cfg.get("wandb_project", "NezhaMoECTS")),
                entity=os.environ.get("WANDB_ENTITY") or self.cfg.get("wandb_entity"),
                name=os.path.basename(os.path.normpath(self.log_dir)),
                group=self.cfg.get("wandb_group", "nezha_moe_cts"),
                tags=self.cfg.get("wandb_tags", ["nezha", "moe-cts", "isaac-gym"]),
                dir=self.log_dir,
                mode=os.environ.get("WANDB_MODE", self.cfg.get("wandb_mode", "online")),
                config={"training": self.train_cfg, "observations": self.observation_config},
            )

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        count = int(num_learning_iterations)
        if count < 1:
            raise ValueError("num_learning_iterations must be positive")
        try:
            self._open_logs()
            self._learn(count, init_at_random_ep_len)
        finally:
            # Also persist completed iterations when interrupted by Ctrl+C or
            # an exception. A later learn() call can open a fresh event file.
            self._close_logs()

    def _close_logs(self):
        writer, self.writer = self.writer, None
        wandb_run, self.wandb_run = self.wandb_run, None
        try:
            if writer is not None:
                try:
                    writer.flush()
                finally:
                    writer.close()
        finally:
            if wandb_run is not None:
                wandb_run.finish()

    def _platform_mask(self):
        mask = getattr(self.env, "high_platform_mask", None)
        if mask is None:
            if self.policy_config["critic_task_count"] == 3:
                raise ValueError("Three task values require an environment high_platform_mask")
            if self.alg.actor_critic.requires_platform_mask:
                raise ValueError("This critic requires an environment high_platform_mask")
            return None
        return mask.to(self.device)

    def _resample_critic_routes(self, done=None):
        """Draw independent episode labels with the mixed course's actual platform share."""
        if done is None:
            # V12 assigns fixed terrain columns to slots. Use only their aggregate fraction.
            self._route_probability = self._platform_mask().float().mean()
        draws = torch.rand(self.env.num_envs, device=self.device, generator=self._route_rng)
        routes = draws < self._route_probability
        # A vectorized draw avoids synchronizing the GPU to count resets at every step.
        self._random_critic_mask = routes if done is None else torch.where(done, routes, self._random_critic_mask)

    def _critic_inputs(self, platform):
        task_count = self.policy_config["critic_task_count"]
        if task_count == 3:
            # Commands may change inside step(), including on the last step of a rollout.
            if not hasattr(self.env, "get_critic_task_ids"):
                raise ValueError("Three task values require environment get_critic_task_ids()")
            return {"task_ids": self.env.get_critic_task_ids().to(self.device)}
        if self._random_critic_mask is not None:
            return {"platform_mask": self._random_critic_mask}
        return {"platform_mask": platform if self.alg.actor_critic.requires_platform_mask else None}

    def _learn(self, count, init_at_random_ep_len):
        # JointNezhaEnv.reset() randomizes only motion clocks. Recovery must
        # always start at release and complete its full settling interval.
        if init_at_random_ep_len and not self.alg.recovery_conditioned:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length),
            )
        obs = self.env.get_observations().to(self.device)
        critic_obs = self.env.get_privileged_observations().to(self.device)
        self.alg.actor_critic.train()
        rewards_by_env = torch.zeros(self.env.num_envs, device=self.device)
        lengths_by_env = torch.zeros(self.env.num_envs, device=self.device)
        is_teacher = torch.zeros(self.env.num_envs, device=self.device, dtype=torch.bool)
        is_teacher[self.alg.teacher_env_idxs] = True
        role_groups = (("teacher", is_teacher), ("student", ~is_teacher))
        group_names = ["teacher", "student"]
        task_count = self.policy_config["critic_task_count"]
        value_labels = None
        step_rewards = None
        if self._platform_mask() is not None:
            split_by_task = self._reward_task_names == TERRAIN_TASK_NAMES or self.alg.recovery_conditioned
            group_names.extend(self._reward_task_names if split_by_task else TASK_NAMES[:2])
            if self.log_task_value_diagnostics and self.log_dir is not None:
                value_labels = (self.alg.storage.task_ids if task_count == 3
                                else self.alg.storage.platform_mask)
                if len(self._reward_task_names) == 3:
                    step_rewards = torch.empty_like(self.alg.storage.rewards[..., 0])
                    if task_count == 2:
                        # Diagnostic groups must never overwrite PPO's binary platform mask.
                        value_labels = torch.empty_like(step_rewards, dtype=torch.long)
                if value_labels is None or self._random_critic_mask is not None:
                    # A stores no labels and D stores pseudolabels. Metrics always use true terrain.
                    value_labels = torch.empty_like(self.alg.storage.values[..., 0], dtype=torch.bool)
            # Training can start with a randomized episode clock or mid-episode.
            # Include task totals only when we observed that episode from reset.
            full_episode = (self.env.episode_length_buf == 0).to(self.device)
        buffers = {name + "_" + metric: deque(maxlen=100)
                   for name in group_names for metric in ("reward", "length")}
        final_iteration = self.current_learning_iteration + count
        for iteration in range(self.current_learning_iteration, final_iteration):
            start = time.perf_counter()
            episodes = []
            platform_outcomes = []
            recovery_outcomes = []
            with torch.inference_mode():
                for step in range(self.num_steps_per_env):
                    platform = self._platform_mask()
                    critic_inputs = self._critic_inputs(platform)
                    if value_labels is not None and (task_count == 1 or self._random_critic_mask is not None):
                        value_labels[step].copy_(platform[self.alg.env_order])
                    if step_rewards is not None and task_count == 2:
                        groups = self.env.get_reward_task_ids().to(self.device)
                        value_labels[step].copy_(groups[self.alg.env_order])
                    done_groups = role_groups
                    if platform is not None:
                        # Snapshot labels before step() can assign a new terrain.
                        full_platform = full_episode & platform
                        if split_by_task:
                            done_groups += tuple(
                                (name, full_episode & (critic_inputs["task_ids"] == task))
                                for task, name in enumerate(self._reward_task_names)
                            )
                        else:
                            done_groups += (("ordinary", full_episode & ~platform),
                                            ("high_platform", full_platform))
                    actions = self.alg.act(obs, critic_obs, **critic_inputs)
                    result = self.env.step(actions)
                    obs, critic_obs, rewards, dones, infos = result[:5]
                    obs = obs.to(self.device)
                    critic_obs = critic_obs.to(self.device)
                    rewards = rewards.to(self.device)
                    dones = dones.to(self.device)
                    if step_rewards is not None:
                        # Preserve the environment reward before PPO adds timeout values.
                        step_rewards[step].copy_(rewards.reshape(-1)[self.alg.env_order])
                    # CTS distils the stored same-time observation. Terminal
                    # privileged observations (Gym's two extra return fields)
                    # must never replace the next episode's current observation.
                    self.alg.process_env_step(rewards, dones, infos)
                    if "recovery_outcomes" in infos:
                        outcome = infos["recovery_outcomes"]
                        roles = is_teacher[outcome["env_ids"].to(self.device)]
                        recovery_outcomes.append((outcome["group"], outcome["success"], roles,
                                                  outcome["recovered"], outcome["terrain"]))
                    rewards_by_env += rewards
                    lengths_by_env += 1
                    done_mask = dones.bool().reshape(-1)
                    if self._route_rng is not None:
                        self._resample_critic_routes(done_mask)
                    for name, group in done_groups:
                        selected = done_mask & group
                        buffers[name + "_reward"].extend(rewards_by_env[selected].cpu().tolist())
                        buffers[name + "_length"].extend(lengths_by_env[selected].cpu().tolist())
                    if platform is not None:
                        if "platform_outcomes" in infos:
                            outcome = infos["platform_outcomes"]
                            ids = outcome["env_ids"].to(self.device)
                            completed = (done_mask & full_platform)[ids]
                            platform_outcomes.append(torch.stack((
                                completed.to(outcome["is_block"].device),
                                outcome["is_block"], outcome["success"], outcome["bypass"],
                                outcome["peak_wheel_fraction"],
                            ), dim=1))
                        full_episode |= done_mask
                    rewards_by_env[done_mask] = 0
                    lengths_by_env[done_mask] = 0
                    if "episode" in infos:
                        episodes.append(infos["episode"])
                self.alg.compute_returns(obs, critic_obs, **self._critic_inputs(self._platform_mask()))
                value_metrics = (self._task_value_metrics(value_labels, step_rewards)
                                 if value_labels is not None else {})
            collected = time.perf_counter() - start
            start = time.perf_counter()
            losses = self.alg.update()
            learned = time.perf_counter() - start
            self.current_learning_iteration = iteration + 1
            self.tot_timesteps += self.env.num_envs * self.num_steps_per_env
            self.tot_time += collected + learned
            self._log(iteration, losses, collected, learned, buffers, episodes, platform_outcomes,
                      recovery_outcomes, value_metrics)
            if self.log_dir is not None and self.current_learning_iteration % self.save_interval == 0:
                self.save(os.path.join(self.log_dir, "model_{}.pt".format(self.current_learning_iteration)))
        if self.log_dir is not None:
            self.save(os.path.join(self.log_dir, "model_{}.pt".format(self.current_learning_iteration)))

    def _task_value_metrics(self, labels, step_rewards=None):
        """Compare pre-update rollout values with unnormalized GAE targets, by reward task."""
        storage = self.alg.storage
        metrics = {}
        if self._random_critic_mask is not None:
            # PPO storage is ordered teacher first, student second.
            split = self.alg.teacher_num_envs
            routes = storage.platform_mask.float()
            metrics["Routing/target_fraction"] = self._route_probability.item()
            metrics["Routing/head1_fraction"] = routes.mean().item()
            for role, slots in (("teacher", slice(None, split)), ("student", slice(split, None))):
                for task, name in enumerate(self._reward_task_names):
                    subset = routes[:, slots][labels[:, slots] == task]
                    if subset.numel():
                        metrics[f"Routing/{role}_{name}_head1_fraction"] = subset.mean().item()
        for index, name in enumerate(self._reward_task_names):
            mask = labels == index
            prefix = "Value/" + name + "/"
            targets = storage.returns[..., 0][mask]
            metrics[prefix + "samples"] = targets.numel()
            if self.alg.recovery_conditioned:
                # Storage is teacher first, regardless of the physical slot order.
                teachers = mask[:, :self.alg.teacher_num_envs].sum().item()
                metrics[prefix + "teacher_samples"] = teachers
                metrics[prefix + "student_samples"] = targets.numel() - teachers
            if not targets.numel():
                continue
            raw_advantages = targets - storage.values[..., 0][mask]
            target_std, target_mean = torch.std_mean(targets, unbiased=False)
            adv_std, adv_mean = torch.std_mean(raw_advantages, unbiased=False)
            rmse = raw_advantages.square().mean().sqrt()
            stats = [target_std, target_mean, adv_std, adv_mean, rmse]
            if step_rewards is not None:
                rewards = step_rewards[mask]
                step_std, step_mean = torch.std_mean(rewards, unbiased=False)
                stats.extend((step_mean, step_std, (rewards == 0).float().mean()))
            # Transfer reward and value statistics together, once per populated task.
            target_std, target_mean, adv_std, adv_mean, rmse, *reward_stats = torch.stack(stats).tolist()
            if reward_stats:
                reward_prefix = "Reward/" + name + "/"
                for key, value in zip(("step_mean", "step_std", "zero_fraction"), reward_stats):
                    metrics[reward_prefix + key] = value
            metrics[prefix + "return_mean"] = target_mean
            metrics[prefix + "return_std"] = target_std
            metrics[prefix + "raw_advantage_mean"] = adv_mean
            metrics[prefix + "raw_advantage_std"] = adv_std
            if target_std > 1e-8:
                metrics[prefix + "explained_variance"] = 1.0 - (adv_std / target_std) ** 2
                metrics[prefix + "normalized_rmse"] = rmse / target_std
        return metrics

    def _log(self, iteration, losses, collected, learned, buffers, episodes, platform_outcomes,
             recovery_outcomes=(), value_metrics=None):
        metrics = dict(value_metrics or {})
        for key, value in losses.items():
            if key.startswith("actor_"):
                metrics["ActorExperts/" + key[len("actor_"):]] = float(value)
            elif key.startswith("critic_"):
                metrics["CriticExperts/" + key[len("critic_"):]] = float(value)
            elif key.startswith("residual_"):
                metrics["Residual/" + key[len("residual_"):]] = float(value)
            else:
                prefix = "Experts" if key.startswith(("expert_", "gate_")) else "Loss"
                metrics[prefix + "/" + key] = float(value)
        for name, values in buffers.items():
            if values:
                metrics["Train/" + name] = statistics.mean(values)
        episode_values = {}
        for episode in episodes:
            for name, value in episode.items():
                scalar = value.detach().float().mean().item() if isinstance(value, torch.Tensor) else float(value)
                episode_values.setdefault(name, []).append(scalar)
        for name, values in episode_values.items():
            metrics["Episode/" + name] = statistics.mean(values)
        metrics.update(self._platform_outcome_metrics(platform_outcomes))
        metrics.update(self._recovery_outcome_metrics(recovery_outcomes))
        metrics.update(self._terrain_metrics())
        if hasattr(self.env, "pop_rollout_metrics"):
            metrics.update(self.env.pop_rollout_metrics())
        metrics.update({
            "Perf/fps": self.num_steps_per_env * self.env.num_envs / max(collected + learned, 1e-8),
            "Perf/collection_seconds": collected,
            "Perf/learning_seconds": learned,
            "Perf/total_timesteps": self.tot_timesteps,
            "Policy/learning_rate": self.alg.optimizer.param_groups[0]["lr"],
            "Policy/student_learning_rate": self.alg.optimizer_stu_enc.param_groups[0]["lr"],
        })
        if self.writer is not None:
            for name, value in metrics.items():
                self.writer.add_scalar(name, value, iteration)
            if self._flush_first_log:
                self.writer.flush()
                self._flush_first_log = False
        if self.wandb_run is not None:
            self.wandb_run.log(metrics, step=iteration)
        print("MoE-CTS iteration {} | {:.0f} steps/s | {}".format(
            iteration + 1, metrics["Perf/fps"],
            " | ".join("{}={:.5f}".format(k, float(v)) for k, v in losses.items()
                       if "expert_" not in k),
        ))

    @staticmethod
    def _platform_outcome_metrics(outcomes):
        """Pool each iteration's finished trials so rates have an exact episode denominator."""
        if not outcomes:
            return {}
        trials = torch.cat(outcomes).detach().cpu()
        completed, is_block, success, bypass = trials[:, :4].bool().unbind(dim=1)
        peak_wheel_fraction = trials[:, 4]
        metrics = {}
        for name, shape_mask in (("block", is_block), ("pit", ~is_block)):
            selected = completed & shape_mask
            count = selected.sum().item()
            if count:
                prefix = "Platform/{}/".format(name)
                metrics[prefix + "episodes"] = count
                metrics[prefix + "success_rate"] = (selected & success).sum().item() / count
                metrics[prefix + "bypass_rate"] = (selected & bypass).sum().item() / count
                metrics[prefix + "mean_peak_wheel_fraction"] = peak_wheel_fraction[selected].mean().item()
        return metrics

    @staticmethod
    def _recovery_outcome_metrics(outcomes):
        if not outcomes:
            return {}
        groups, successes, teachers, recovered, terrain = (
            torch.cat(column).detach().cpu() for column in zip(*outcomes))
        successes = successes.bool()
        fallen = groups >= 0
        metrics = {"Recovery/finished_episodes": groups.numel(),
                   "Recovery/nonfallen_episodes": (groups < 0).sum().item()}
        # Dog27 scores every final state. Report per-episode means even when
        # different numbers of environments terminate on each control step.
        metrics["Recovery/recovered"] = recovered.float().mean().item()
        for name, selected in (("student", ~teachers), ("teacher", teachers), ("flat", terrain == 0),
                               ("stairs", terrain == 1), ("slope", terrain == 2)):
            if selected.any():
                metrics["Recovery/" + name + "_recovered"] = recovered[selected].float().mean().item()
        for name, selected in (("fallen", fallen), ("student_fallen", fallen & ~teachers),
                               ("teacher_fallen", fallen & teachers), ("left", groups == 0),
                               ("right", groups == 1), ("back", groups == 2), ("prone", groups == 3)):
            count = selected.sum().item()
            metrics["Recovery/" + name + "_episodes"] = count
            if count:
                metrics["Recovery/" + name + "_success_rate"] = successes[selected].float().mean().item()
        return metrics

    def _terrain_metrics(self):
        """Snapshot current curriculum levels, pooling columns of the same type."""
        terrain_cfg = getattr(getattr(self.env, "cfg", None), "terrain", None)
        column_types = getattr(getattr(self.env, "terrain", None), "column_types", None)
        levels = getattr(self.env, "terrain_levels", None)
        columns = getattr(self.env, "terrain_types", None)
        # Without curriculum, WF tiles are randomized independently of their
        # column. Legacy terrains do not expose reliable type names.
        if (not getattr(terrain_cfg, "curriculum", False)
                or column_types is None or levels is None or columns is None):
            return {}
        # One small transfer per training iteration; do not aggregate on every
        # simulation step or average per-reset maxima through Episode metrics.
        levels, columns = torch.stack((levels, columns)).detach().cpu()
        grouped = {}
        for column, kind in enumerate(column_types):
            grouped.setdefault(kind, []).append((columns == column).nonzero(as_tuple=True)[0])
        metrics = {}
        for kind, parts in grouped.items():
            slots = torch.cat(parts)
            if slots.numel() == 0:
                continue
            values = levels[slots].float()
            prefix = "Terrain/{}/".format(kind)
            metrics[prefix + "level_mean"] = values.mean().item()
            metrics[prefix + "level_max"] = values.max().item()
            if self._terrain_teacher_slots is not None and kind in (
                    "stairs_up", "stairs_down", "platform_block", "platform_pit"):
                teachers = self._terrain_teacher_slots[slots]
                for role, mask in (("teacher", teachers), ("student", ~teachers)):
                    if mask.any():
                        metrics[prefix + role + "_level_mean"] = values[mask].mean().item()
        return metrics

    def _control_config(self):
        env = self.env
        if not hasattr(env, "cfg") or not hasattr(env.cfg, "control"):
            return {}
        result = {
            "action_scale": env.cfg.control.action_scale,
            "wheel_velocity_scale": env.cfg.control.vel_scale,
            "control_dt": env.dt,
            "clip_actions": env.cfg.normalization.clip_actions,
        }
        for key in ("hip_action_scale", "target_clip"):
            if hasattr(env.cfg.control, key):
                result[key] = getattr(env.cfg.control, key)
        for key in ("default_dof_pos", "p_gains", "d_gains", "torque_limits", "wheel_indices"):
            if hasattr(env, key):
                result[key] = getattr(env, key).detach().cpu().reshape(-1).tolist()
        if hasattr(env, "dof_names"):
            result["joint_names"] = list(env.dof_names)
        if hasattr(env.cfg, "joint_recovery"):
            joint = env.cfg.joint_recovery
            result["joint_recovery"] = dict(
                _config_dict(joint.recovery), episode_length_s=joint.env.episode_length_s,
                leg_indices=list(LEG_INDICES), clip_actions=joint.normalization.clip_actions,
            )
        elif hasattr(env.cfg, "recovery"):
            result["recovery"] = dict(_config_dict(env.cfg.recovery),
                                      episode_length_s=env.cfg.env.episode_length_s)
        return result

    def save(self, path, infos=None):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        checkpoint = {
            "architecture": ARCHITECTURE,
            "format_version": FORMAT_VERSION,
            "model_state_dict": self.alg.actor_critic.state_dict(),
            "policy_config": self.policy_config,
            "observation_config": self.observation_config,
            "train_config": self.train_cfg,
            "environment_config": _config_dict(self.env.cfg) if hasattr(self.env, "cfg") else {},
            "control_config": self._control_config(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "student_optimizer_state_dict": self.alg.optimizer_stu_enc.state_dict(),
            "iter": self.current_learning_iteration,
            "next_iter": self.current_learning_iteration,
            "total_timesteps": self.tot_timesteps,
            "total_time": self.tot_time,
            "env_common_step_counter": getattr(self.env, "common_step_counter", 0),
            "infos": infos,
            "initialization": self.initialization,
        }
        if self._route_rng is not None:
            checkpoint["critic_routing_rng_state"] = self._route_rng.get_state()
        command_profile = self._stateful_command_curriculum_profile()
        if command_profile is not None:
            # Reward-driven ranges cannot be reconstructed from the iteration
            # clock, unlike WF's fixed-stage command curriculum.
            checkpoint["command_curriculum_state"] = {
                "profile": command_profile,
                "ranges": copy.deepcopy(self.env.command_ranges),
            }
        # Atomic replacement prevents a partial checkpoint being treated as latest.
        temporary = str(path) + ".tmp"
        torch.save(checkpoint, temporary)
        os.replace(temporary, path)

    def load(self, path, load_optimizer=True):
        checkpoint = load_cts_checkpoint(path, map_location=self.device)
        if checkpoint["policy_config"] != self.policy_config:
            raise ValueError("Policy configuration differs from checkpoint; restore it before constructing the runner")
        if checkpoint["observation_config"] != self.observation_config:
            raise ValueError("Observation configuration differs from checkpoint")
        if self.policy_config["critic_task_count"] == 3 and _saved_task_names(checkpoint) != self.alg.critic_task_names:
            raise ValueError("Critic task order differs from checkpoint; use --init_from to transfer weights")
        self.alg.actor_critic.load_state_dict(checkpoint["model_state_dict"], strict=True)
        if load_optimizer:
            self.alg.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            self.alg.optimizer_stu_enc.load_state_dict(checkpoint["student_optimizer_state_dict"])
            self.alg.learning_rate = self.alg.optimizer.param_groups[0]["lr"]
        self.initialization = checkpoint.get("initialization")
        if self._route_rng is not None:
            self._route_rng.set_state(checkpoint["critic_routing_rng_state"].cpu())
        self._restore_training_progress(checkpoint)
        return checkpoint.get("infos")

    def initialize_from(self, path):
        """Start a controlled fine-tuning run with fresh optimizers in every arm.

        Common weights, training clock and command ranges are inherited.
        Switching from a gated critic to independent task heads starts new value networks.
        """
        if (self.current_learning_iteration != 0 or self.alg.storage.step != 0
                or self.alg.optimizer.state or self.alg.optimizer_stu_enc.state):
            raise ValueError("initialize_from requires a fresh runner; use load to resume")
        checkpoint = load_cts_checkpoint(path, map_location=self.device)
        validate_initialization_source(checkpoint, self.policy_config)
        if checkpoint["train_config"]["runner"]["num_steps_per_env"] != self.num_steps_per_env:
            raise ValueError("Initialization must preserve the rollout length")
        current = self.alg.actor_critic.state_dict()
        source = checkpoint["model_state_dict"].copy()
        transfer_skill_inputs(source, checkpoint, self.policy_config, self.observation_config)
        replace_critic = checkpoint["policy_config"]["critic_type"] != self.policy_config["critic_type"]
        source_indices = None
        if replace_critic:
            source = {key: value for key, value in source.items() if not key.startswith("critic.")}
        elif checkpoint["policy_config"]["critic_task_count"] < self.policy_config["critic_task_count"]:
            expand_critic_outputs(source, checkpoint["policy_config"], self.policy_config)
        elif self.alg.critic_task_names == TERRAIN_TASK_NAMES and _saved_task_names(checkpoint) == TASK_NAMES:
            # Both stairs and ordinary terrain previously used value 0. The
            # maneuver-only value is no longer a good prior for all ordinary terrain.
            source_indices = [0, 1, 0]
            select_critic_outputs(source, checkpoint["policy_config"], source_indices)
        unexpected = set(source) - set(current)
        missing = set(current) - set(source)
        allowed = {key for key in current if key.startswith("actor.residual.")
                   or key == "actor.residual_action_scales"}
        if replace_critic:
            allowed.update(key for key in current if key.startswith("critic.heads."))
        if self.policy_config["teacher_map_attention"] and not checkpoint["policy_config"]["teacher_map_attention"]:
            allowed.update(key for key in current if key.startswith("teacher_encoder.map_attention."))
        map_prefix = "student_moe_encoder.terrain_encoder."
        if self.policy_config["student_frozen_terrain"]:
            if checkpoint["policy_config"]["student_frozen_terrain"]:
                if any(not torch.equal(source[k], current[k]) for k in current if k.startswith(map_prefix)):
                    raise ValueError("Initialization source and --map_encoder_checkpoint have different student geometry")
            else:
                allowed.update(key for key in current if key.startswith(map_prefix))
        if unexpected or missing - allowed:
            raise ValueError("Initialization weights differ beyond the action residual, map encoders or new critic heads")
        # New residual branches retain their zero-output initialization.
        current.update(source)
        self.alg.actor_critic.load_state_dict(current, strict=True)
        self.initialization = {
            **(self.initialization or {}),
            "source_checkpoint": os.path.abspath(os.fspath(path)),
            "source_iteration": int(checkpoint.get("next_iter", checkpoint["iter"])),
            "optimizer": "reset_both_adam",
            "curriculum": "restore_clock_and_command_ranges",
            "seed": int(self.train_cfg.get("seed", 10)),
        }
        if replace_critic:
            self.initialization["critic"] = "reinitialized_task_heads"
        if source_indices is not None:
            self.initialization["critic_source_indices"] = source_indices
        # Extra residual parameters must not change the random stream used to
        # reset the physical environments and collect the first rollout.
        seed = self.initialization["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self._restore_training_progress(checkpoint)
        return self.initialization

    def _stateful_command_curriculum_profile(self):
        curriculum = getattr(self.env, "wf_curriculum", None)
        if getattr(curriculum, "uses_reward_command_curriculum", False):
            return "nezha_reward"
        commands = getattr(getattr(self.env, "cfg", None), "commands", None)
        profile = getattr(commands, "curriculum_profile", None)
        if (hasattr(self.env, "command_ranges")
                and profile in ("dreamwaq_cts", "w1w2_stair_course")
                and commands.curriculum):
            return profile
        return None

    def _restore_training_progress(self, checkpoint):
        self.current_learning_iteration = int(checkpoint.get("next_iter", checkpoint["iter"]))
        self.tot_timesteps = int(checkpoint.get("total_timesteps", 0))
        self.tot_time = float(checkpoint.get("total_time", 0.0))
        if hasattr(self.env, "common_step_counter"):
            self.env.common_step_counter = int(checkpoint.get("env_common_step_counter", 0))
        command_profile = self._stateful_command_curriculum_profile()
        command_state = checkpoint.get("command_curriculum_state")
        if (command_profile is not None and command_state is not None
                and command_state.get("profile") == command_profile):
            ranges = copy.deepcopy(command_state["ranges"])
            if command_profile == "w1w2_stair_course":
                # Clearance is a task setting. Only speed limits evolve with training.
                ranges.pop("range_height", None)
            self.env.command_ranges.update(ranges)
            if command_profile == "nezha_reward":
                self.env.wf_curriculum.update_command_ranges()
        # Physics and per-environment histories are intentionally reinitialised.
        self.alg.storage.clear()
        if hasattr(self.alg.storage, "reset_temporal_history"):
            self.alg.storage.reset_temporal_history()
        self.alg.transition.clear()
        self.env.reset()
        if self._route_rng is not None:
            # Resuming also resets the simulator, so these are all new episodes.
            self._resample_critic_routes()

    def get_inference_policy(self, device=None):
        policy = self.alg.actor_critic.eval()
        if device is not None:
            policy.to(device)
        return policy.act_inference
