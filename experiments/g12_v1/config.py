"""G12 v9 with the platform clearance cost on ordinary terrain and stairs."""

from experiments.g12_v4.config import set_target_height
from experiments.g12_v9.config import POLICY, RUNNER as V9_RUNNER, configure_environment as configure_v9
from experiments.registry import PLATFORM_V1_EXPERIMENT


KEY = PLATFORM_V1_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "v9_dog27_base_height_0p53"
RUNNER = {
    **V9_RUNNER,
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "dog27", "base_height", REVISION],
    "wandb_notes": "G12 v9 with the same 0.53 m clearance cost on ordinary terrain, stairs and platforms.",
}


def configure_environment(cfg):
    configure_v9(cfg)
    set_target_height(cfg, 0.53)
    cfg.rewards.scales.base_height = cfg.rewards.platform_scales["base_height"]
