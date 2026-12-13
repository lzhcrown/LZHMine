"""G12 v6 with extra ordinary-terrain tilt and angular velocity penalties during maneuvers."""

from experiments.g12_v6.config import POLICY, RUNNER as V6_RUNNER, configure_environment as configure_v6
from experiments.registry import PLATFORM_V2_EXPERIMENT


KEY = PLATFORM_V2_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "v6_turn_orientation_maneuver_ang_vel_xy"
RUNNER = {
    **V6_RUNNER,
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2", REVISION],
    "wandb_notes": "G12 v6 with extra -0.1 orientation during in-place turns and extra -0.1 ang_vel_xy "
                   "during in-place turns or lateral motion on ordinary terrain.",
}


def configure_environment(cfg):
    configure_v6(cfg)
    cfg.rewards.scales.turn_in_place_orientation = -0.1
    cfg.rewards.scales.maneuver_ang_vel_xy = -0.1
