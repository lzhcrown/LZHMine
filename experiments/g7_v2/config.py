"""Train a G7 policy on the original WF pit and block curricula."""

from experiments.g7_all_moe.config import POLICY
from experiments.registry import G7_V2_EXPERIMENT
from experiments.wf_platform import configure_environment as configure_wf_platform


KEY = G7_V2_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
RUNNER = {
    "experiment_key": KEY,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY],
    "wandb_notes": "G7 on platform pits and blocks with MUJICA climbing costs and a 0.52 m clearance target.",
}


def configure_platform_task(cfg):
    """Apply the original WF platform terrain with G7 v2 rewards and commands."""
    from legged_gym.terrains.g7_v2_rewards import configure_platform_rewards

    configure_wf_platform(cfg)
    cfg.commands.wf_settings["terrain_max_command_ranges"]["high_platform"]["standing_probability"] = 0.1
    configure_platform_rewards(cfg.rewards)


def configure_environment(cfg):
    from legged_gym.terrains.wf import PLATFORM_TYPES

    configure_platform_task(cfg)
    cfg.terrain.wf_sub_terrains = {
        kind: dict(cfg.terrain.wf_sub_terrains[kind], proportion=0.5)
        for kind in PLATFORM_TYPES
    }
    cfg.terrain.terrain_proportions = [0.5, 0.5]
