"""M20 CTS physics randomization expressed in Nezha's configuration fields."""


def configure_dynamics(cfg):
    cfg.sim.dt = 0.005
    cfg.sim.substeps = 1
    cfg.sim.physx.bounce_threshold_velocity = 0.5
    cfg.control.decimation = 4
    cfg.asset.self_collisions = 0

    rand = cfg.domain_rand
    rand.randomize_friction = True
    rand.friction_range = [0.2, 1.25]
    rand.randomize_restitution = True
    rand.restitution_range = [0.0, 1.0]
    rand.randomize_payload_mass = True
    rand.payload_mass_range = [-1.0, 5.0]
    rand.randomize_link_mass = True
    rand.link_mass_range = [0.9, 1.1]
    rand.randomize_com_displacement = True
    rand.com_displacement_range = [-0.05, 0.05]
    rand.randomize_rigids_after_start = False

    rand.randomize_joint_friction = False
    rand.joint_friction_range = [1.0, 1.0]
    rand.randomize_kp = True
    rand.kp_range = [0.9, 1.1]
    rand.randomize_kd = True
    rand.kd_range = [0.9, 1.1]
    rand.randomize_motor_strength = True
    rand.motor_strength_range = [0.8, 1.2]
    rand.randomize_torque_scale = False
    rand.delay = True
    rand.disturbance = False
    rand.push_robots = True
    rand.push_interval_s = 4.0
    rand.max_push_vel_xy = 1.0
    rand.max_push_ang_vel = 0.6

    rand.randomize_initial_joint_pos = True
    rand.initial_joint_pos_range = [0.5, 1.5]
    cfg.init_state.rand_init_dof = False  # Nezha's separate additive DOF offset
    cfg.terrain.spawn_xy_range = 0.5
    cfg.terrain.spawn_z_range = [0.0, 0.0]
    cfg.terrain.yaw_init_range = 0.0
