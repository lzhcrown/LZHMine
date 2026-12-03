"""G12 v3 course with three platform posture penalties at 1.2 times G12 v1."""

from experiments.g12_v3.config import POLICY, configure_platform_posture_course
from experiments.registry import PLATFORM_V2_EXPERIMENT


KEY = PLATFORM_V2_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
RUNNER = {
    "experiment_key": KEY,
    "experiment_revision": "m20_posture_1p2",
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2", "m20_posture_1p2"],
    "wandb_notes": "G12 v3 course with 1.2 times the G12 v1 platform run_still, stand_still and hip_default penalties.",
}


def configure_environment(cfg):
    configure_platform_posture_course(cfg)
    for term in ("run_still", "stand_still", "hip_default"):
        cfg.rewards.platform_scales[term] *= 1.2
