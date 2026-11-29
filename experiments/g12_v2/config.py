"""Train G12 v1 with a target base clearance of 0.55 m on all terrains."""

from experiments.g12_v1.config import POLICY, configure_environment as configure_v1
from experiments.registry import PLATFORM_V2_EXPERIMENT


KEY = PLATFORM_V2_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
RUNNER = {
    "experiment_key": KEY,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY],
    "wandb_notes": "G12 v1 with a 0.55 m target base clearance on both ordinary and high-platform terrain.",
}
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + "/policy.pt"


def configure_environment(cfg):
    configure_v1(cfg)
    cfg.rewards.base_height_target = 0.55
    cfg.rewards.platform_base_height_target = cfg.rewards.base_height_target
