"""G7 policy and scalar value with G12 v1 rewards on flat ground, pits and blocks."""

from experiments.g7_all_moe.config import POLICY
from experiments.g12_v1.config import configure_environment as configure_g12_v1
from experiments.registry import G7_PLATFORM1_EXPERIMENT


KEY = G7_PLATFORM1_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
RUNNER = {
    "experiment_key": KEY,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY],
    "wandb_notes": "G7 on flat ground, platform pits and blocks with the G12 v1 high-platform reward.",
}
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + "/policy.pt"


def configure_platform_terrain(terrain):
    # Keep equal numbers of pits and blocks in the existing 20-column grid.
    proportions = {"flat": 0.4, "platform_pit": 0.3, "platform_block": 0.3}
    terrain.wf_sub_terrains = {
        name: dict(terrain.wf_sub_terrains[name], proportion=weight)
        for name, weight in proportions.items()
    }
    terrain.terrain_proportions = list(proportions.values())


def configure_environment(cfg):
    configure_g12_v1(cfg)
    configure_platform_terrain(cfg.terrain)
