"""Mixed stair and platform course with three posture penalties at 1.2 times G12 v1."""

from copy import copy

from experiments.g12_v1.config import POLICY
from experiments.g7_v1.config import configure_environment as configure_ordinary
from experiments.g7_v2.config import configure_platform_task
from experiments.registry import PLATFORM_V2_EXPERIMENT


KEY = PLATFORM_V2_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
RUNNER = {
    "experiment_key": KEY,
    "experiment_revision": "m20_posture_1p2",
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2", "m20_posture_1p2"],
    "wandb_notes": "Mixed W1W2 course with 1.2 times the G12 v1 platform run_still, stand_still and hip_default penalties.",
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
    set_target_height(cfg, 0.52)
    cfg.rewards.platform_reward_profile = "m20_posture"
    cfg.rewards.platform_soft_dof_pos_limit = 0.90
    cfg.rewards.platform_scales = platform_v1_reward_scales()
    for term in ("run_still", "stand_still", "hip_default"):
        cfg.rewards.platform_scales[term] *= 1.2
