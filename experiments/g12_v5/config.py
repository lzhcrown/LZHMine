"""G12 v4 with lower curriculum ceilings for stairs, gravel and rubble."""

from experiments.g12_v4.config import POLICY, configure_environment as configure_v4
from experiments.registry import PLATFORM_V5_EXPERIMENT


KEY = PLATFORM_V5_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
RUNNER = {
    "experiment_key": KEY,
    "experiment_revision": "v4_stairs12_gravel8_rubble8",
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2", "v4_stairs12_gravel8_rubble8"],
    "wandb_notes": "G12 v4 with stairs capped at level 12 and gravel and rubble capped at level 8.",
}


def configure_environment(cfg):
    configure_v4(cfg)
    cfg.terrain.terrain_max_levels = {"stairs_up": 12, "stairs_down": 12, "gravel": 8, "rubble": 8}
