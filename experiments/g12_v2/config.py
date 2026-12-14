"""G12 v1 with Genesis-inspired swing height and contact timing during maneuvers."""

from experiments.g12_v1.config import POLICY, RUNNER as V1_RUNNER, configure_environment as configure_v1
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
                   "and lateral motion on flat, uneven and sloped ground. Stair and platform rewards match v1.",
}


def configure_environment(cfg):
    configure_v1(cfg)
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
