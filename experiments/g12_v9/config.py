"""G12 v8 with terrain-only task selection and Legbot WF-CTS-MOE locomotion."""

from experiments.g12_v8.config import POLICY, RUNNER as V8_RUNNER, configure_environment as configure_v8
from experiments.registry import PLATFORM_V9_EXPERIMENT


KEY = PLATFORM_V9_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "legbot_v3_speed_curriculum"
RUNNER = {
    **V8_RUNNER,
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "critic_task_names": ["stairs", "high_platform", "ordinary"],
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "legbot", REVISION],
    "wandb_notes": "G12 v3 velocity curriculum with Legbot sampling and rewards on ordinary terrain. "
                   "Stairs and platforms keep v3 sampling and v8 rewards.",
}


def configure_environment(cfg):
    configure_v8(cfg)
    # Keep the W1W2 ranges, maximum and stateful curriculum inherited from v3.
    # WF still draws ordinary commands on its own timer, with no terrain caps
    # or iteration-based overrides of the two v3 speed groups.
    commands = cfg.commands
    del commands.turn_in_place_ratio, commands.lateral_ratio, commands.maneuver_terrain_types
    platform = commands.wf_settings["terrain_max_command_ranges"]["high_platform"]
    commands.wf_settings = dict(commands.wf_settings, terrain_max_command_ranges={"high_platform": platform},
                                command_range_curriculum=[])
    commands.resampling_time = commands.wf_settings["resampling_time"]

    rewards = cfg.rewards
    # Keep v8's stair-specific hip smoothing thresholds. The legacy
    # scales table now applies exclusively to stairs, platform_scales to pit/block.
    del rewards.maneuver_scales
    del rewards.maneuver_swing_time_s, rewards.maneuver_clearance_m
    del rewards.maneuver_min_swing_distance_m, rewards.maneuver_step_cooldown_s
    del rewards.maneuver_contact_loss_scale

    # Robot-Nav/Legbot_lab 0318aee, tasks/legbot/env_cfg.py, RewardsCfg.
    # Per-second weights before the two linear schedules and control dt.
    rewards.legbot_scales = dict(
        track_lin_vel_xy_exp=2.0,
        track_ang_vel_z_exp=1.0,
        lin_vel_z_l2=-2.0,
        ang_vel_xy_l2=-0.05,
        joint_acc_l2=-1.0e-7,
        joint_power=-2.0e-5,
        joint_torques_l2=-1.0e-4,
        base_height_l2=-1.0,
        action_rate_l2=-0.01,
        action_smoothness_l2=-0.01,
        undesired_contacts=-1.0,
        joint_pos_limits=-2.0,
        hip_pos_penalty_l1=-0.08,
        joint_pos_penalty_l1=-0.01,
        wheel_axis_alignment_l2=-0.6,
        standing_joint_vel_l2=-0.02,
    )
    rewards.legbot = dict(
        steps_per_iteration=24,
        schedules=dict(
            lin_vel_z_l2=dict(final_weight=-1.0, end_it=1500),
            base_height_l2=dict(final_weight=-10.0, end_it=5000),
        ),
        tracking_std=0.5,
        contact_threshold=5.0,
        contact_history=3,
        stand_still_scale=2.0,
        linear_threshold=0.1,
        yaw_threshold=0.1,
        flatness_std=0.03,
        axle_std=0.2,
        deadzone_degrees=2.0,
        straight_scale=0.25,
        leg_std=1.0,
        wheel_std=5.0,
    )
