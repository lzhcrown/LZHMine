"""Original dual-value maneuver configuration retained as the G12 v8 baseline."""

from experiments.g12_v3.config import POLICY, RUNNER as V3_RUNNER, configure_environment as configure_v3
from experiments.registry import PLATFORM_V1_EXPERIMENT


KEY = PLATFORM_V1_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "dual_maneuver_thresholds_0p10"
RUNNER = {
    **V3_RUNNER,
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2", REVISION],
    "wandb_notes": "Same effective reward weights as G12 v8. Turns and strafing share the ordinary "
                   "value output. Stairs keep ordinary rewards and platforms keep their own value.",
}


def configure_maneuver_course(cfg):
    """Shared sampling, contact rules and collision costs for v1 and the original v2."""
    configure_v3(cfg)
    cfg.commands.turn_in_place_ratio = 0.10
    cfg.commands.lateral_ratio = 0.10
    # Both slope generators start at zero grade. Stairs keep their own direction sampler.
    cfg.commands.maneuver_terrain_types = ["smooth_slope", "rough_slope", "gravel", "rubble"]

    rewards = cfg.rewards
    rewards.wheel_stop_penalty_all_speeds = False
    rewards.maneuver_swing_time_s = [0.10, 0.24]
    rewards.maneuver_clearance_m = [0.02, 0.05]
    rewards.maneuver_min_swing_distance_m = 0.02
    rewards.maneuver_step_cooldown_s = 0.30
    rewards.platform_scales.update(collision_trunk=-1.8, collision_hip=-1.8)


def configure_environment(cfg):
    configure_maneuver_course(cfg)
    cfg.commands.maneuver_turn_max_speed = 0.10  # planar speed, m/s
    cfg.commands.maneuver_turn_min_yaw = 0.20  # absolute yaw rate, rad/s
    cfg.commands.maneuver_lateral_min_speed = 0.10  # absolute lateral speed, m/s
    rewards = cfg.rewards
    rewards.scales.lin_vel_z = -0.5
    rewards.scales.action_rate = -0.01
    rewards.scales.smoothness = -0.01
    rewards.scales.wheel_vel_penalty = -0.03
    rewards.maneuver_contact_loss_scale = 0.20  # Eligible single-wheel swing only: -0.20 × 0.20.
    rewards.platform_scales.update(action_rate=-0.01, smoothness=-0.01)
    # Remain in the ordinary task. Only these three base costs change during a maneuver.
    rewards.maneuver_overrides = dict(lin_vel_z=-0.8, action_rate=-0.015, smoothness=-0.015)
    rewards.scales.maneuver_orientation = -0.20
    rewards.scales.maneuver_ang_vel_xy = -0.08
    rewards.scales.maneuver_step = 0.15  # Per qualifying wheel touchdown.
