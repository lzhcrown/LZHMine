"""Train G12 with M20 platform rewards and MUJICA's roll/yaw rate penalty."""

from experiments.g7_all_moe.config import POLICY as G7_POLICY
from experiments.registry import PLATFORM_V1_EXPERIMENT


KEY = PLATFORM_V1_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
POLICY = dict(G7_POLICY, critic_task_count=2)
RUNNER = {
    "experiment_key": KEY,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY],
    "wandb_notes": "M20 terrain progression and high-platform rewards with MUJICA vertical speed and roll/yaw rate costs.",
}
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"


def configure_environment(cfg):
    from legged_gym.terrains.platform_rewards import platform_v1_reward_scales
    from legged_gym.terrains.wf import high_platform_wf_sub_terrains

    # A warm start may restore another platform task's reward settings and terrain cap.
    for name in ("platform_climb", "platform_climb_settings", "platform_base_height_target",
                 "platform_reward_profile", "platform_heading_target"):
        vars(cfg.rewards).pop(name, None)
    vars(cfg.terrain).pop("ordinary_max_level", None)
    vars(cfg.terrain).pop("terrain_max_levels", None)
    cfg.terrain.curriculum_rule = "dreamwaq"
    cfg.terrain.wf_sub_terrains = high_platform_wf_sub_terrains()
    cfg.terrain.terrain_proportions = [
        spec["proportion"] for spec in cfg.terrain.wf_sub_terrains.values()
    ]
    cfg.commands.wf_settings["terrain_max_command_ranges"]["high_platform"] = {
        "lin_vel_x": [0.5, 1.0], "lin_vel_y": [0.0, 0.0], "ang_vel_yaw": [0.0, 0.0],
        "heading_feedback": False,
    }
    cfg.rewards.platform_scales = platform_v1_reward_scales()
    cfg.rewards.base_height_target = 0.50
    cfg.rewards.platform_base_height_target = 0.52
