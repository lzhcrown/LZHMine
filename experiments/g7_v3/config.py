"""Flat-ground fall recovery for Nezha with the G7 MoE policy."""

from types import SimpleNamespace

from experiments.g7_all_moe.config import POLICY
from experiments.registry import G7_V3_EXPERIMENT


KEY = G7_V3_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
RUNNER = {
    "experiment_key": KEY,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "fall-recovery"],
    "wandb_notes": "Recover from a passive fall using Nezha proprioception on flat ground.",
    "max_iterations": 10000,
    "init_at_random_ep_len": False,
}


def configure_environment(cfg):
    from legged_gym.terrains.recovery_rewards import configure_recovery_rewards

    cfg.env.episode_length_s = 5.0
    cfg.terrain.mesh_type = "plane"
    cfg.terrain.generator_profile = "recovery_plane"
    cfg.terrain.curriculum = False
    cfg.terrain.measure_heights = True
    cfg.commands.curriculum = False
    cfg.commands.curriculum_profile = "recovery"
    cfg.commands.heading_command = False
    for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw", "heading"):
        setattr(cfg.commands.ranges, axis, [0.0, 0.0])
    cfg.asset.terminate_after_contacts_on = []
    cfg.asset.penalize_contacts_on = ["trunk", "thigh", "calf"]
    cfg.domain_rand.push_robots = False
    cfg.domain_rand.disturbance = False
    cfg.recovery = SimpleNamespace(
        initial_pose="random", drop_height=1.1, leg_angle_noise=0.3,
        passive_steps=100, hold_steps=50, fallen_tilt_deg=45.0,
        prone_height=0.35, contact_force=1.0, steps_per_iteration=24,
    )
    configure_recovery_rewards(cfg.rewards)
