"""G12 v1 with a third critic output and a dedicated table for turns and strafing."""

from experiments.g12_v1.config import (
    POLICY as V1_POLICY, RUNNER as V1_RUNNER, configure_environment as configure_v1,
)
from experiments.registry import PLATFORM_V8_EXPERIMENT


KEY = PLATFORM_V8_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "three_task_maneuver_thresholds_0p10"
POLICY = dict(V1_POLICY, critic_task_count=3)
RUNNER = {
    **V1_RUNNER,
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2", REVISION],
    "wandb_notes": "Shared MoE actor with separate ordinary, high-platform and maneuver values. "
                   "Stair strafing uses ordinary rewards. Eligible turns and strafing use v1 touchdown events.",
}


def configure_environment(cfg):
    configure_v1(cfg)
    rewards = cfg.rewards
    # Expand v1's conditional weights into the independent maneuver task.
    rewards.maneuver_scales = {
        name: scale for name, scale in vars(rewards.scales).items()
        if name not in ("supported_stair_progress", "stair_stall")
    }
    rewards.maneuver_scales.update(rewards.maneuver_overrides)
    del rewards.maneuver_overrides
    for name in rewards.maneuver_scales:
        if name.startswith("maneuver_"):
            delattr(rewards.scales, name)
