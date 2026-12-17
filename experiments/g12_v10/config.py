"""G12 v4 with revised stability, action smoothing and contact costs."""

from experiments.g12_v4.config import POLICY, RUNNER as V4_RUNNER, configure_environment as configure_v4
from experiments.registry import PLATFORM_V10_EXPERIMENT


KEY = PLATFORM_V10_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "v4_stability_contact"
RUNNER = {
    **V4_RUNNER,
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2", REVISION],
    "wandb_notes": "G12 v4 with stronger ordinary posture and action penalties, lower wheel contact loss, "
                   "and separate platform collision costs for each body group.",
}


def configure_environment(cfg):
    configure_v4(cfg)
    ordinary = cfg.rewards.scales
    ordinary.orientation = -1.5
    ordinary.action_rate = -0.02
    ordinary.smoothness = -0.02
    ordinary.wheel_contact_loss = -0.01
    ordinary.termination = -1.0
    ordinary.collision = -1.0

    platform = cfg.rewards.platform_scales
    del platform["collision"]
    platform.update(
        action_rate=-0.008, smoothness=-0.008,
        collision_trunk=-2.0, collision_hip=-2.0,
        collision_thigh=-1.5, collision_calf=-1.5,
    )
