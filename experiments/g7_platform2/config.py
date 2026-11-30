"""G7 on the same flat/pit/block curriculum with Dreamwaq highplatform rewards."""

from experiments.g7_all_moe.config import POLICY
from experiments.g7_platform1.config import configure_platform_terrain
from experiments.g12_v2.config import configure_environment as configure_dreamwaq
from experiments.registry import G7_PLATFORM2_EXPERIMENT


KEY = G7_PLATFORM2_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
RUNNER = {
    "experiment_key": KEY,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY],
    "wandb_notes": "G7 on flat ground, platform pits and blocks with the Dreamwaq highplatform reward.",
}
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + "/policy.pt"


def configure_environment(cfg):
    configure_dreamwaq(cfg)
    configure_platform_terrain(cfg.terrain)
