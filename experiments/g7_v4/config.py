"""Keep G7 v3 recovery dynamics and train with G12 v14 observations."""

from experiments.g7_v3.config import ALGORITHM, POLICY, RUNNER as V3_RUNNER, configure_environment as configure_v3
from experiments.registry import G7_V4_EXPERIMENT


KEY = G7_V4_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "recovery_unified_observations"
RUNNER = {
    **V3_RUNNER,
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "max_iterations": 20000,
    "wandb_tags": ["nezha", "cts", KEY, "dog27-recovery", REVISION],
    "wandb_notes": "G7 v3 self-righting with G12 v14's five-frame student history and single privileged frame.",
}


def configure_environment(cfg):
    from experiments.unified_observations import configure_unified_observations

    configure_v3(cfg)
    configure_unified_observations(cfg)
