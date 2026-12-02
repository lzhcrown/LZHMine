"""G12 trained on the G7 v1 ordinary course and the G7 v2 platform rewards."""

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
    "experiment_revision": "w1w2_platform",
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2", "platform"],
    "wandb_notes": "G7 v1 ordinary locomotion and G7 v2 climbing on G12 v1 platforms.",
}


def configure_environment(cfg):
    from legged_gym.terrains.g12_mixed import add_platform_course

    configure_platform_task(cfg)
    platform = copy(cfg.terrain)
    cfg.env.platform_episode_length_s = cfg.env.episode_length_s
    cfg.commands.platform_resampling_time = cfg.commands.resampling_time
    configure_ordinary(cfg)
    add_platform_course(cfg.terrain, platform)
    cfg.terrain.max_init_terrain_level = 0
    cfg.terrain.platform_max_init_terrain_level = 0
    target_height = 0.52
    cfg.rewards.base_height_target = target_height
    cfg.rewards.platform_base_height_target = target_height
    cfg.commands.ranges.range_height = [target_height, target_height]
    # Keep the inherited observation scale for encoding the fixed command.
    cfg.env.observation_config["height_command"]["default_m"] = target_height
    # Both source experiments clip their per-step totals. Only platform samples
    # should use the platform table in a mixed rollout.
    cfg.rewards.platform_reward_profile = "g7_v2_platform"
