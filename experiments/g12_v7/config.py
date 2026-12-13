"""G12 v6 with a high-frequency tilt penalty for lateral motion and in-place turns on ordinary terrain."""

from experiments.g12_v6.config import POLICY, RUNNER as V6_RUNNER, configure_environment as configure_v6
from experiments.registry import PLATFORM_V7_EXPERIMENT


KEY = PLATFORM_V7_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "v6_maneuver_tilt_high_freq"
RUNNER = {
    **V6_RUNNER,
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2", REVISION],
    "wandb_notes": "G12 v6 with a high-frequency body tilt penalty during lateral motion and in-place turns "
                   "on ordinary terrain.",
}


def configure_environment(cfg):
    configure_v6(cfg)
    cfg.rewards.scales.maneuver_tilt_high_freq = -0.2
    cfg.rewards.maneuver_tilt_cutoff_hz = 3.0
