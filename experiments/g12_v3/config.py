"""Train on the W1W2 stair course with G12 v1 platform posture rewards."""

from copy import copy

from experiments.g12_v1.config import POLICY
from experiments.g7_v1.config import configure_environment as configure_ordinary
from experiments.g7_v2.config import configure_platform_task
from experiments.registry import PLATFORM_V3_EXPERIMENT


KEY = PLATFORM_V3_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
RUNNER = {
    "experiment_key": KEY,
    "experiment_revision": "m20_posture",
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "m20_posture"],
    "wandb_notes": "W1W2 stairs without rectangular obstacles and G12 v1 platform rewards with stronger posture penalties.",
}


def configure_platform_posture_course(cfg):
    """Set up the shared mixed course with the original G12 v1 platform rewards."""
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
    target_height = 0.52
    cfg.rewards.base_height_target = target_height
    cfg.rewards.platform_base_height_target = target_height
    cfg.commands.ranges.range_height = [target_height, target_height]
    cfg.env.observation_config["height_command"]["default_m"] = target_height
    cfg.rewards.platform_reward_profile = "m20_posture"
    cfg.rewards.platform_soft_dof_pos_limit = 0.90
    cfg.rewards.platform_scales = platform_v1_reward_scales()


def configure_environment(cfg):
    configure_platform_posture_course(cfg)
    cfg.rewards.platform_scales.update(run_still=-0.30, stand_still=-0.80, hip_default=-0.80)
