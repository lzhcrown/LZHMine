"""G12 v5 with stronger braking, action smoothing and per-body platform collision penalties."""

from experiments.g12_v5.config import POLICY, configure_environment as configure_v5
from experiments.registry import PLATFORM_V3_EXPERIMENT


KEY = PLATFORM_V3_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "v5_platform_collision_smoothing_0p015"
RUNNER = {
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2", REVISION],
    "wandb_notes": "G12 v5 with ordinary stop-command wheel braking at all body speeds, stronger action smoothing on "
                   "both terrains, extra hip smoothing on ordinary lateral and turning commands, and "
                   "per-body platform collision penalties.",
}


def configure_environment(cfg):
    configure_v5(cfg)
    rewards = cfg.rewards
    rewards.scales.wheel_vel_penalty = -0.03
    rewards.wheel_stop_penalty_all_speeds = True
    rewards.scales.smoothness = -0.015
    rewards.scales.hip_action_smoothness = -0.01
    rewards.scales.action_rate = -0.015
    del rewards.platform_scales["collision"]
    rewards.platform_scales.update(
        smoothness=-0.015, action_rate=-0.015,
        collision_trunk=-2.0, collision_hip=-2.0,
        collision_thigh=-1.5, collision_calf=-1.5,
    )
