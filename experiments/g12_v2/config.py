"""Compare Dreamwaq's highplatform reward against G12 v1."""

from experiments.g12_v1.config import POLICY, configure_environment as configure_v1
from experiments.registry import PLATFORM_V2_EXPERIMENT
from legged_gym.terrains.platform_rewards import dreamwaq_highplatform_reward_scales


KEY = PLATFORM_V2_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
ARTIFACT_NAME = "g12_v2_dreamwaq_highplatform"
RUNNER = {
    "experiment_key": KEY,
    "experiment_revision": "dreamwaq_highplatform",
    "experiment_name": "nezha_moe_cts/" + ARTIFACT_NAME,
    "run_name": ARTIFACT_NAME,
    "wandb_group": ARTIFACT_NAME,
    "wandb_tags": ["nezha", "cts", ARTIFACT_NAME],
    "wandb_notes": "G12 v1 with the signed M20 highplatform reward on platform blocks and pits.",
}
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + ARTIFACT_NAME + "/policy.pt"


def configure_environment(cfg):
    configure_v1(cfg)
    cfg.rewards.platform_reward_profile = "dreamwaq_highplatform"
    cfg.rewards.platform_scales = dreamwaq_highplatform_reward_scales()
    cfg.rewards.platform_heading_target = 0.0
    cfg.rewards.platform_base_height_target = 0.55
