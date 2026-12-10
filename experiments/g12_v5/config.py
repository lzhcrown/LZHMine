"""G12 v4 with ordinary and platform action smoothing and extra hip smoothing on ordinary terrain."""

from experiments.g12_v4.config import POLICY, RUNNER as V4_RUNNER, configure_environment as configure_v4
from experiments.registry import PLATFORM_V5_EXPERIMENT


KEY = PLATFORM_V5_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "v4_platform_smoothness_hip_0p01"
RUNNER = {
    **V4_RUNNER,
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2", REVISION],
    "wandb_notes": "Ordinary action_rate and smoothness are -0.01, with extra -0.01 hip smoothing on lateral "
                   "and turning commands. Platform smoothness is -0.01.",
}


def configure_environment(cfg):
    configure_v4(cfg)
    cfg.rewards.scales.action_rate = -0.01
    cfg.rewards.scales.smoothness = -0.01
    cfg.rewards.scales.hip_action_smoothness = -0.01
    cfg.rewards.platform_scales["smoothness"] = -0.01
