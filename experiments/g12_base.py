"""Shared dual-value G12 course with a fixed 0.53 m height command."""

from copy import copy

from experiments.g7_v1.config import configure_environment as configure_ordinary
from experiments.g7_v2.config import configure_platform_task
from experiments.moe_policy import POLICY as MOE_POLICY


POLICY = dict(MOE_POLICY, critic_task_count=2)


def set_target_height(cfg, height_m):
    cfg.rewards.base_height_target = height_m
    cfg.rewards.platform_base_height_target = height_m
    cfg.commands.ranges.range_height = [height_m, height_m]
    cfg.env.observation_config["height_command"]["default_m"] = height_m


def configure_environment(cfg):
    from legged_gym.terrains.g12_mixed import add_platform_course, remove_ordinary_obstacles
    from legged_gym.terrains.platform_rewards import platform_v1_reward_scales

    configure_platform_task(cfg)
    platform = copy(cfg.terrain)
    cfg.env.platform_episode_length_s = cfg.env.episode_length_s
    cfg.commands.platform_resampling_time = cfg.commands.resampling_time
    configure_ordinary(cfg)
    add_platform_course(cfg.terrain, platform)
    remove_ordinary_obstacles(cfg.terrain)
    cfg.terrain.max_init_terrain_level = 0
    cfg.terrain.platform_max_init_terrain_level = 0
    set_target_height(cfg, 0.53)
    cfg.rewards.platform_reward_profile = "m20_posture"
    cfg.rewards.platform_soft_dof_pos_limit = 0.90
    cfg.rewards.platform_scales = platform_v1_reward_scales()
    for term in ("stand_still", "hip_default"):
        cfg.rewards.platform_scales[term] *= 1.2
    cfg.rewards.platform_scales["run_still"] = -0.07
