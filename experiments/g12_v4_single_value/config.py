"""Use one shared value estimate for both G12 v4 reward tasks."""

from experiments.g12_v4.config import POLICY as V4_POLICY, RUNNER as V4_RUNNER, configure_environment
from experiments.registry import PLATFORM_V4_SINGLE_VALUE_EXPERIMENT


KEY = PLATFORM_V4_SINGLE_VALUE_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
POLICY = dict(V4_POLICY, critic_task_count=1)
REVISION = V4_RUNNER["experiment_revision"] + "_single_value"
RUNNER = {
    **V4_RUNNER,
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2", REVISION],
    "wandb_notes": "G12 v4 with a single shared critic output for ordinary and platform rewards.",
}
