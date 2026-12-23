"""Dog27 Recovery adapted to Nezha's interleaved leg/wheel asset and G7 MoE-CTS."""

from types import SimpleNamespace

from experiments.g7_all_moe.config import POLICY as G7_POLICY
from experiments.registry import G7_V3_EXPERIMENT


KEY = G7_V3_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
POLICY = dict(G7_POLICY, init_noise_std=0.6, actor_obs_normalization=True, critic_obs_normalization=True)
ALGORITHM = dict(learning_rate=5.e-4, entropy_coef=0.005, max_grad_norm=0.5)
RUNNER = {
    "experiment_key": KEY,
    "experiment_revision": "dog27_recovery_nezha",
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "dog27-recovery"],
    "wandb_notes": "Leg-only self-righting on flat terrain, stairs and slopes.",
    "max_iterations": 10001,
    "num_steps_per_env": 24,
    "save_interval": 100,
    "init_at_random_ep_len": False,
}


def configure_environment(cfg):
    from legged_gym.terrains.recovery_rewards import configure_recovery_rewards
    from rsl_rl.utils.cts_observations import observation_dimensions
    from rsl_rl.utils.recovery_observations import recovery_observation_config

    cfg.env.episode_length_s = 8.0
    cfg.env.num_actions = 12
    cfg.env.observation_config = recovery_observation_config()
    current, history, privileged = observation_dimensions(cfg.env.observation_config)
    cfg.env.frame_stack = cfg.env.observation_config["history_length"]
    cfg.env.num_one_step_observations = current
    cfg.env.num_observations = history
    cfg.env.num_one_step_privileged_obs = cfg.env.num_privileged_obs = privileged
    cfg.normalization.clip_actions = 1.
    # Inherit the G12 reference and PD gains from NezhaRobotCfg.
    cfg.init_state.rand_init_dof = False
    cfg.asset.terminate_after_contacts_on = []
    cfg.asset.penalize_contacts_on = ["trunk", "thigh", "calf"]
    cfg.commands.curriculum = False
    cfg.commands.curriculum_profile = "recovery"
    cfg.commands.heading_command = False
    for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw", "heading"):
        setattr(cfg.commands.ranges, axis, [0.0, 0.0])

    terrain = cfg.terrain
    terrain.mesh_type = "trimesh"
    terrain.generator_profile = "dog27_recovery"
    terrain.num_rows = terrain.num_cols = 3
    terrain.terrain_length = terrain.terrain_width = 8.
    terrain.horizontal_scale = .05
    terrain.vertical_scale = .001
    terrain.border_size = 1.
    terrain.curriculum = False
    terrain.max_init_terrain_level = terrain.num_rows - 1
    terrain.measure_heights = True
    terrain.spawn_xy_range = .16
    terrain.spawn_z_range = [.03, .08]

    dr = cfg.domain_rand
    dr.push_robots = dr.disturbance = False
    dr.randomize_joint_friction = dr.randomize_torque_scale = False
    dr.joint_friction_range = [1., 1.]
    dr.randomize_friction = True
    dr.friction_feet_only = True
    dr.friction_range = [.3, 1.6]
    dr.randomize_payload_mass = False
    dr.randomize_recovery_mass = True
    dr.recovery_mass_scale_range = [.9, 1.1]
    dr.randomize_com_displacement = True
    dr.com_displacement_range = [-.03, .03]
    dr.randomize_kp = dr.randomize_kd = dr.randomize_motor_strength = True
    dr.kp_range = dr.kd_range = [.8, 1.2]
    dr.motor_strength_range = [.9, 1.1]
    dr.randomize_encoder_bias = True
    dr.encoder_bias_range = [-.015, .015]
    dr.delay = True
    dr.max_delay_substeps = 4

    cfg.recovery = SimpleNamespace(
        initial_pose="random", terrain_kind="mixed", max_xy=2.5, min_z=-.6, spawn_xy_range=terrain.spawn_xy_range,
        spawn_clearance_range=terrain.spawn_z_range, target_speed=2.5, settle_steps=15,
        # Match G12's Nezha URDF effort limits in hip, thigh, calf, wheel order.
        torque_limits=[150., 150., 225., 56.] * 4, scan_distance=5.,
        hold_steps=50, fallen_tilt_deg=45., prone_height=.35, contact_force=1.,
        steps_per_iteration=RUNNER["num_steps_per_env"],
    )
    configure_recovery_rewards(cfg.rewards, effort_reference=max(cfg.recovery.torque_limits))
