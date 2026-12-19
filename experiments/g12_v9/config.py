"""G12 v11 with stronger velocity tracking and a lower leg motion cost."""

from experiments.g12_v11.config import POLICY, RUNNER as V11_RUNNER, configure_environment as configure_v11
from experiments.registry import PLATFORM_V9_EXPERIMENT


KEY = PLATFORM_V9_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "v11_dog27_tracking_2_leg_motion_0p005"
RUNNER = {
    **V11_RUNNER,
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "dog27", REVISION],
    "wandb_notes": "G12 v11 with both velocity tracking weights at 2.0 and a uniform "
                   "leg motion weight of -0.005 on ordinary terrain and stairs.",
}


def configure_environment(cfg):
    configure_v11(cfg)
    ordinary = cfg.rewards.scales
    ordinary.track_linear_velocity = 2.0
    ordinary.track_angular_velocity = 2.0
    ordinary.leg_motion_penalty = -0.005
