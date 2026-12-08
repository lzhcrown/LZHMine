"""G12 v5 with the platform run_still weight set to -0.08."""

from experiments.g12_v5.config import POLICY, configure_environment as configure_v5
from experiments.registry import PLATFORM_V6_EXPERIMENT


KEY = PLATFORM_V6_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
RUNNER = {
    "experiment_key": KEY,
    "experiment_revision": "m20_posture_height_0p53_run_still_0p08",
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2", "m20_posture_height_0p53_run_still_0p08"],
    "wandb_notes": "G12 v5 course and rewards with platform run_still set to -0.08.",
}


def configure_environment(cfg):
    configure_v5(cfg)
    cfg.rewards.platform_scales["run_still"] = -0.08
