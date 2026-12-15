"""G12 v1 with Genesis-inspired swing height and contact timing during maneuvers."""

from experiments.g12_v1.config import POLICY, RUNNER as V1_RUNNER, configure_maneuver_course
from experiments.registry import PLATFORM_V2_EXPERIMENT


KEY = PLATFORM_V2_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "v1_genesis_maneuver_gait"
RUNNER = {
    **V1_RUNNER,
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2", REVISION],
    "wandb_notes": "G12 v1 with four-beat sinusoidal swing height and contact timing for turns in place "
                   "and lateral motion on flat, uneven and sloped ground. Retains the original v1 reward weights.",
}


def configure_environment(cfg):
    configure_maneuver_course(cfg)
    # Keep the original Genesis experiment independent of the v1/v8 ablation.
    cfg.rewards.scales.wheel_vel_penalty = -0.02
    cfg.rewards.maneuver_contact_loss_scale = 0.25
    cfg.rewards.scales.lin_vel_z = -0.8
    cfg.rewards.scales.action_rate = -0.01
    cfg.rewards.scales.smoothness = -0.01
    cfg.rewards.scales.maneuver_orientation = -0.05
    cfg.rewards.scales.maneuver_ang_vel_xy = -0.03
    cfg.rewards.scales.maneuver_step = 0.04
    # Rates per second, with a combined ceiling equal to one wheel's ordinary contact cost.
    cfg.rewards.scales.maneuver_foot_height = 0.12
    cfg.rewards.scales.maneuver_contact_timing = 0.08
    cfg.rewards.maneuver_gait = {
        "frequency_hz": 1.25,  # One full cycle per wheel, four evenly spaced swings.
        "swing_time_s": 0.16,
        "height_m": 0.035,
        "height_sigma_m": 0.015,
        "initial_scale": 0.5,
        "ramp_steps": 24000,  # Control steps per environment, independent of batch size.
    }
