"""Add W1W2 stair progress and stall terms to the G12 v9 Dog27 rewards."""

from experiments.g12_v9.config import POLICY, RUNNER as V9_RUNNER, configure_environment as configure_v9
from experiments.registry import PLATFORM_V12_EXPERIMENT


KEY = PLATFORM_V12_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "v9_dog27_stair_progress_stall_0p25"
RUNNER = {
    **V9_RUNNER,
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "dog27", "stairs", REVISION],
    "wandb_notes": "G12 v9 with supported stair progress (+0.25) and stall (-0.25) "
                   "on ascending and descending stairs.",
}


def configure_environment(cfg):
    configure_v9(cfg)
    cfg.rewards.scales.supported_stair_progress = 0.25
    cfg.rewards.scales.stair_stall = -0.25
