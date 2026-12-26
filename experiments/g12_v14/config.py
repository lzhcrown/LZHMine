"""Evaluate the unified five-frame observations on the G12 v13 mixed course."""

from experiments.g12_v13.config import POLICY, RUNNER as V13_RUNNER, configure_environment as configure_v13
from experiments.registry import PLATFORM_V14_EXPERIMENT


KEY = PLATFORM_V14_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "v13_unified_observations"
RUNNER = {
    **V13_RUNNER,
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "max_iterations": 20000,
    "wandb_tags": ["nezha", "cts", KEY, "dog27", "stairs", REVISION],
    "wandb_notes": "G12 v13 rewards, terrain and control with the shared G7 v4 observation schema.",
}


def configure_environment(cfg):
    from experiments.unified_observations import configure_unified_observations

    configure_v13(cfg)
    configure_unified_observations(cfg)
