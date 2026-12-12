"""G12 v4 with thigh/calf action smoothing during lateral motion and turns, and stronger platform collision penalties."""

from experiments.g12_v4.config import POLICY, configure_environment as configure_v4
from experiments.registry import PLATFORM_V2_EXPERIMENT


KEY = PLATFORM_V2_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "v4_thigh_calf_smoothness_wheel_0p02"
RUNNER = {
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2", REVISION],
    "wandb_notes": "G12 v4 with a -0.02 ordinary wheel velocity penalty, extra thigh and calf smoothing on "
                   "ordinary lateral and turning commands, and a -1.5 collision penalty per body on high platforms.",
}


def configure_environment(cfg):
    configure_v4(cfg)
    cfg.rewards.scales.wheel_vel_penalty = -0.02
    cfg.rewards.scales.thigh_calf_action_smoothness = -0.006
    cfg.rewards.platform_scales["collision"] = -1.5
