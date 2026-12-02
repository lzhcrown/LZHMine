"""Recovery Method 1 on Nezha with the G7 concurrent teacher/student policy."""

from experiments.g7_all_moe.config import POLICY
from experiments.g7_v3.config import configure_environment as configure_recovery_plane
from experiments.registry import G7_V4_EXPERIMENT


KEY = G7_V4_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
SEED = 42
RUNNER = {
    "experiment_key": KEY,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "fall-recovery", "method1"],
    "wandb_notes": "Method 1 recovery observations and rewards on Nezha with G7 MoE-CTS.",
    "num_steps_per_env": 48,
    "save_interval": 200,
    "max_iterations": 10000,
    "init_at_random_ep_len": False,
}
ALGORITHM = {"entropy_coef": 0.0, "max_grad_norm": 10.0}


def configure_environment(cfg):
    from legged_gym.terrains.recovery_v4_rewards import configure_recovery_v4_rewards
    from rsl_rl.utils.cts_observations import observation_dimensions
    from rsl_rl.utils.recovery_observations import recovery_method1_observation_config

    configure_recovery_plane(cfg)
    configure_recovery_v4_rewards(cfg.rewards)
    cfg.env.env_spacing = 2.5
    cfg.env.observation_config = recovery_method1_observation_config()
    current, history, privileged = observation_dimensions(cfg.env.observation_config)
    cfg.env.frame_stack = cfg.env.observation_config["history_length"]
    cfg.env.num_one_step_observations = current
    cfg.env.num_observations = history
    cfg.env.num_one_step_privileged_obs = cfg.env.num_privileged_obs = privileged
    cfg.recovery.steps_per_iteration = RUNNER["num_steps_per_env"]

    cfg.control.hip_action_scale = 0.125
    cfg.control.action_scale = 0.25
    cfg.control.vel_scale = 0.8
    cfg.control.target_clip = 100.0

    # Material buckets and held external wrench are implemented by the Method 1 environment.
    dr = cfg.domain_rand
    dr.randomize_recovery_mass = True
    dr.randomize_reset_wrench = True
    dr.randomize_payload_mass = False
    dr.randomize_com_displacement = False
    dr.randomize_joint_friction = False
    dr.joint_friction_range = [1.0, 1.0]
    dr.randomize_torque_scale = False
    dr.randomize_friction = True
    dr.friction_range = [0.3, 0.8]
    dr.randomize_restitution = True
    dr.restitution_range = [0.0, 0.5]
    dr.push_robots = True
    dr.recovery_mass_scale_range = [0.9, 1.1]
    dr.reset_force_range = [-10.0, 10.0]
    dr.reset_torque_range = [-10.0, 10.0]
    dr.push_interval_range_s = [10.0, 15.0]
    dr.max_push_vel_xy = 0.5
