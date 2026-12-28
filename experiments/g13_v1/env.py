"""Combine two independent Nezha simulations into one on-policy batch."""

from copy import copy
from math import isclose

import torch

from experiments.g13_v1.config import split_env_counts
from rsl_rl.utils.recovery_observations import LEG_INDICES


class JointNezhaEnv:
    """Keep motion in the prefix and recovery in the suffix for the entire run."""

    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        from legged_gym.envs.nezha.mixed_course_env import MixedCourseNezhaEnv
        from experiments.g13_v1.recovery_worker import RecoveryWorker

        self.cfg = cfg
        self.num_envs = cfg.env.num_envs
        self.motion_count, recovery_count = split_env_counts(self.num_envs)
        motion = copy(cfg)
        del motion.joint_recovery
        motion.env = copy(cfg.env)
        motion.env.num_envs = self.motion_count
        recovery = cfg.joint_recovery
        recovery.env.num_envs = recovery_count
        recovery.seed = (cfg.seed + 1) % (2 ** 32) if cfg.seed != -1 else -1
        if (motion.env.observation_config != recovery.env.observation_config
                or (motion.env.num_actions, recovery.env.num_actions) != (16, 12)):
            raise ValueError("g13_v1 requires identical observation schemas and 16/12 motion/recovery actions")

        # PhysX supports one foundation per process. Keep both native simulators
        # intact, including their different terrain resolutions and reset rules.
        self.motion = MixedCourseNezhaEnv(motion, sim_params, physics_engine, sim_device, headless)
        for name in ("device", "dt", "num_obs", "num_privileged_obs", "num_one_step_obs", "num_actions",
                     "observation_config", "height_points", "dof_names", "default_dof_pos", "p_gains",
                     "d_gains", "torque_limits", "wheel_indices", "max_episode_length", "command_ranges",
                     "wf_curriculum", "terrain", "terrain_types", "terrain_levels"):
            setattr(self, name, getattr(self.motion, name))
        self.recovery_mask = torch.arange(self.num_envs, device=self.device) >= self.motion_count
        self.recovery = RecoveryWorker(recovery, sim_params, physics_engine, sim_device)
        # The mixed course reads PhysX's float32 dt, G7 uses the config float.
        if (torch.device(self.recovery.device) != torch.device(self.device)
                or not isclose(self.recovery.dt, self.dt, rel_tol=1e-6)
                or list(self.recovery.dof_names) != list(self.dof_names)):
            self.close()
            raise ValueError("Motion and recovery must use the same device, control period and joint order")

    @property
    def common_step_counter(self):
        return self.motion.common_step_counter

    @common_step_counter.setter
    def common_step_counter(self, value):
        # The runner restores this immediately before resetting both pools.
        self.motion.common_step_counter = value

    @property
    def episode_length_buf(self):
        return torch.cat((self.motion.episode_length_buf, self.recovery.episode_length_buf))

    @property
    def high_platform_mask(self):
        mask = torch.zeros_like(self.recovery_mask)
        mask[:self.motion_count] = self.motion.high_platform_mask
        return mask

    def get_reward_task_ids(self):
        ids = torch.full((self.num_envs,), 2, dtype=torch.long, device=self.device)
        ids[:self.motion_count] = self.motion.get_reward_task_ids()
        return ids

    def get_critic_task_ids(self):
        return self.get_reward_task_ids()

    def pop_rollout_metrics(self):
        return self.motion.pop_rollout_metrics()

    def get_observations(self):
        return self.obs_buf

    def get_privileged_observations(self):
        return self.privileged_obs_buf

    def _observations(self, motion, recovery):
        self.obs_buf = torch.cat((motion[0], recovery[0]))
        self.privileged_obs_buf = torch.cat((motion[1], recovery[1]))
        return self.obs_buf, self.privileged_obs_buf

    def reset(self):
        motion = self.motion.reset()
        # Match v14's randomized initial episode clocks. Recovery always
        # starts at release, with the full v4 settling interval ahead of it.
        self.motion.episode_length_buf.random_(int(self.motion.max_episode_length))
        recovery = self.recovery.reset(self.common_step_counter)
        return self._observations(motion, recovery)

    def step(self, actions):
        n = self.motion_count
        if actions.shape != (self.num_envs, self.num_actions):
            raise ValueError("g13_v1 expects 16 interleaved actions for each environment")
        self.recovery.step_async(actions[n:, LEG_INDICES])
        motion = self.motion.step(actions[:n])
        recovery = self.recovery.step_wait()
        obs, privileged = self._observations(motion, recovery)
        rewards = torch.cat((motion[2], recovery[2]))
        dones = torch.cat((motion[3], recovery[3]))
        info = dict(motion[4])
        info["time_outs"] = torch.cat((self.motion.time_out_buf, recovery[4]["time_outs"]))
        motion_episode = info.pop("episode", {})
        episode = motion_episode.copy() if motion[5].numel() else {}
        if recovery[5].numel():
            episode.update({"recovery_" + k: v for k, v in recovery[4].get("episode", {}).items()})
        if episode:
            info["episode"] = episode
        outcomes = recovery[4].get("recovery_outcomes")
        if outcomes is not None:
            info["recovery_outcomes"] = dict(outcomes, env_ids=outcomes["env_ids"] + n)
        terminal_ids = torch.cat((motion[5], recovery[5] + n))
        terminal_obs = torch.cat((motion[6], recovery[6]))
        return obs, privileged, rewards, dones, info, terminal_ids, terminal_obs

    def close(self):
        self.recovery.close()
