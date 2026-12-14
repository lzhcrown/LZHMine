"""Train at 0.53 m clearance with a platform run_still weight of -0.07."""

from copy import copy

from experiments.g7_all_moe.config import POLICY as G7_POLICY
from experiments.g7_v1.config import configure_environment as configure_ordinary
from experiments.g7_v2.config import configure_platform_task
from experiments.registry import PLATFORM_V4_EXPERIMENT


KEY = PLATFORM_V4_EXPERIMENT
POLICY = dict(G7_POLICY, critic_task_count=2)
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
RUNNER = {
    "experiment_key": KEY,
    "experiment_revision": "m20_posture_height_0p53_run_still_0p07",
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2", "m20_posture_height_0p53_run_still_0p07"],
    "wandb_notes": "G12 mixed course with 0.53 m clearance on all terrains and a -0.07 platform run_still weight.",
}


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
