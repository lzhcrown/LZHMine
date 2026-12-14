"""G12 v3 with controlled stepping and trunk stabilization during turns and lateral motion."""

from experiments.g12_v3.config import POLICY, RUNNER as V3_RUNNER, configure_environment as configure_v3
from experiments.registry import PLATFORM_V1_EXPERIMENT


KEY = PLATFORM_V1_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "v3_slope_maneuver_ordinary_smoothing_0p01"
RUNNER = {
    **V3_RUNNER,
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2", REVISION],
    "wandb_notes": "G12 v3 with turn and strafe rewards on flat, uneven and sloped ground. "
                   "Stairs retain their original directional sampling and ordinary rewards. "
                   "Ordinary action_rate and smoothness are both -0.01. "
                   "Ordinary lin_vel_z is -0.8, wheel_vel_penalty is -0.02 with standard "
                   "stop handling, and platform trunk and hip collisions cost -1.8 per body.",
}


def configure_environment(cfg):
    configure_v3(cfg)
    cfg.commands.turn_in_place_ratio = 0.10
    cfg.commands.lateral_ratio = 0.10
    # Both slope generators start at zero grade. Stairs keep their own direction sampler.
    cfg.commands.maneuver_terrain_types = ["smooth_slope", "rough_slope", "gravel", "rubble"]

    rewards = cfg.rewards
    rewards.scales.action_rate = -0.01
    rewards.scales.smoothness = -0.01
    rewards.scales.lin_vel_z = -0.8
    rewards.scales.wheel_vel_penalty = -0.02
    rewards.wheel_stop_penalty_all_speeds = False
    rewards.scales.maneuver_orientation = -0.05
    rewards.scales.maneuver_ang_vel_xy = -0.03
    rewards.scales.maneuver_step = 0.04  # Per qualifying wheel touchdown.
    rewards.maneuver_swing_time_s = [0.10, 0.24]
    rewards.maneuver_clearance_m = [0.02, 0.05]
    rewards.maneuver_min_swing_distance_m = 0.02
    rewards.maneuver_step_cooldown_s = 0.30
    rewards.maneuver_contact_loss_scale = 0.25
    rewards.platform_scales.update(collision_trunk=-1.8, collision_hip=-1.8)
