"""Train on the W1W2 stair course with G12 v1 platform posture rewards."""

from experiments.g12_v2.config import POLICY, configure_environment as configure_v2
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


def configure_environment(cfg):
    from legged_gym.terrains.g12_mixed import remove_ordinary_obstacles
    from legged_gym.terrains.platform_rewards import platform_v1_reward_scales

    configure_v2(cfg)
    remove_ordinary_obstacles(cfg.terrain)
    cfg.rewards.platform_reward_profile = "m20_posture"
    cfg.rewards.platform_soft_dof_pos_limit = 0.90
    cfg.rewards.platform_scales = platform_v1_reward_scales()
    cfg.rewards.platform_scales.update(run_still=-0.30, stand_still=-0.80, hip_default=-0.80)
