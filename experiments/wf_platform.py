"""Original WF pit/block course shared by G7 v2 and historical G12 checkpoints."""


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
