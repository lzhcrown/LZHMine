"""Train at 0.53 m clearance with a platform run_still weight of -0.07."""

from experiments.g12_v2.config import set_target_height
from experiments.g12_v3.config import POLICY, configure_environment as configure_v3
from experiments.registry import PLATFORM_V4_EXPERIMENT


KEY = PLATFORM_V4_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
RUNNER = {
    "experiment_key": KEY,
    "experiment_revision": "m20_posture_height_0p53_run_still_0p07",
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2", "m20_posture_height_0p53_run_still_0p07"],
    "wandb_notes": "G12 v3 course with 0.53 m clearance on all terrains and a -0.07 platform run_still weight.",
}


def configure_environment(cfg):
    configure_v3(cfg)
    set_target_height(cfg, 0.53)
    cfg.rewards.platform_scales["run_still"] = -0.07
