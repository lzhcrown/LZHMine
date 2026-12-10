"""G12 v4 with a hip-action smoothness penalty during lateral motion and turns."""

from experiments.g12_v4.config import POLICY, RUNNER as V4_RUNNER, configure_environment as configure_v4
from experiments.registry import PLATFORM_V5_EXPERIMENT


KEY = PLATFORM_V5_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "v4_hip_action_smoothness"
RUNNER = {
    **V4_RUNNER,
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2", REVISION],
    "wandb_notes": "G12 v4 with a -0.02 hip-action smoothness penalty on ordinary lateral and turning commands.",
}


def configure_environment(cfg):
    configure_v4(cfg)
    cfg.rewards.scales.hip_action_smoothness = -0.02
