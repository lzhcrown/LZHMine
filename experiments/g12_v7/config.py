"""G12 v8 control: only reserved turns and strafes use the maneuver reward and value."""

from experiments.g12_v8.config import POLICY, RUNNER as V8_RUNNER, configure_environment as configure_v8
from experiments.registry import PLATFORM_V7_EXPERIMENT


KEY = PLATFORM_V7_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "v8_reserved_maneuvers"
RUNNER = {
    **V8_RUNNER,
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2", REVISION],
    "wandb_notes": "G12 v8 with maneuver rewards and the third value restricted to reserved turns and "
                   "strafes. Random draws on ordinary terrain always retain the ordinary reward and value.",
}


def configure_environment(cfg):
    configure_v8(cfg)
    cfg.commands.maneuver_reserved_only = True
