"""Nezha G7 MoE trained on the W1W2 supported-stair curriculum."""

from experiments.g7_all_moe.config import POLICY
from legged_gym.terrains.w1w2 import configure_terrain
from legged_gym.terrains.w1w2_rewards import configure_rewards


KEY = "g7_v1"
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/g7_v1.pt"
RUNNER = {
    "experiment_key": KEY,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2"],
    "wandb_notes": "G7 MoE with the W1W2 mixed-terrain map and verified stair landings.",
    "num_steps_per_env": 24,
    "max_iterations": 10000,
}


def configure_environment(cfg):
    from rsl_rl.utils.cts_observations import default_observation_config, observation_dimensions

    configure_terrain(cfg.terrain)
    configure_rewards(cfg.rewards)
    cfg.env.num_envs = 4096
    cfg.env.episode_length_s = 20.
    cfg.commands.curriculum_profile = "w1w2_stair_course"
    cfg.commands.curriculum = True
    cfg.commands.max_curriculum = 3.
    cfg.commands.num_commands = 5
    cfg.commands.resampling_time = 10.
    cfg.commands.heading_command = False
    cfg.commands.standing_env_ratio = .15
    cfg.commands.ranges.lin_vel_x = [-2., 2.]
    cfg.commands.ranges.lin_vel_y = [-1., 1.]
    cfg.commands.ranges.ang_vel_yaw = [-2., 2.]
    cfg.commands.ranges.range_height = [.40, .62]

    # Both CTS pathways need the clearance setpoint used by the reward.
    schema = default_observation_config(cfg.env.frame_stack)
    schema["height_command"] = {"range_m": list(cfg.commands.ranges.range_height),
                                "default_m": cfg.rewards.base_height_target}
    for group in ("proprioceptive_terms", "privileged_terms"):
        schema[group].append({"name": "height_command", "dim": 1, "scale": 1., "noise": 0., "clip": [-1., 1.]})
    cfg.env.observation_config = schema
    current, history, privileged = observation_dimensions(schema)
    cfg.env.num_one_step_observations = current
    cfg.env.num_observations = history
    cfg.env.num_one_step_privileged_obs = cfg.env.num_privileged_obs = privileged

    cfg.asset.penalize_contacts_on = ["hip", "thigh", "calf", "trunk"]
    cfg.asset.terminate_after_contacts_on = ["trunk"]
    cfg.sim.dt = .005
    cfg.sim.substeps = 1
    cfg.control.decimation = 4
    rand = cfg.domain_rand
    rand.payload_mass_range = [-1., 2.]
    rand.randomize_motor_strength = rand.randomize_kp = rand.randomize_kd = True
    rand.randomize_initial_joint_pos = True
    rand.initial_joint_pos_range = [.9, 1.1]
    rand.randomize_joint_friction = False
    rand.randomize_torque_scale = False
    rand.delay = True
    rand.disturbance = True
    rand.disturbance_interval = round(8. / (cfg.sim.dt * cfg.control.decimation))
    rand.push_robots = True
    rand.push_interval_s = 16.
    rand.max_push_vel_xy = 1.
