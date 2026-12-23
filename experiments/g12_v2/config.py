"""G12 v12 with the platform clearance cost on ordinary terrain and stairs."""

from experiments.g12_v4.config import set_target_height
from experiments.g12_v12.config import POLICY, RUNNER as V12_RUNNER, configure_environment as configure_v12
from experiments.registry import PLATFORM_V2_EXPERIMENT


KEY = PLATFORM_V2_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "v12_dog27_base_height_0p53"
RUNNER = {
    **V12_RUNNER,
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "dog27", "stairs", "base_height", REVISION],
    "wandb_notes": "G12 v12 with the same 0.53 m clearance cost on ordinary terrain, stairs and platforms.",
}


def configure_environment(cfg):
    configure_v12(cfg)
    set_target_height(cfg, 0.53)
    cfg.rewards.scales.base_height = cfg.rewards.platform_scales["base_height"]
