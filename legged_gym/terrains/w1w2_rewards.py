"""Per-second reward coefficients for the W1W_2 landed-stair course."""

from types import SimpleNamespace


def configure_rewards(rewards):
    rewards.only_positive_rewards = True
    rewards.tracking_sigma = 0.25
    rewards.base_height_target = 0.45
    rewards.height_tracking_sigma = 0.0025
    rewards.terrain_posture_relief = 0.5
    rewards.reward_command_threshold = 0.1
    rewards.max_contact_force = 250.0
    rewards.max_wheel_speed = 45.0
    rewards.soft_dof_pos_limit = 1.0
    rewards.soft_dof_vel_limit = 1.0
    rewards.soft_torque_limit = 1.0
    rewards.joint_pos_velocity_threshold = 100.0
    rewards.wheel_vel_velocity_threshold = 0.5
    rewards.joint_pos_stand_still_scale = 5.0

    # Replace the entire table so G7's air-time, contact uniformity and other
    # ordinary-terrain terms cannot remain active through inheritance.
    rewards.scales = SimpleNamespace(
        supported_stair_progress=0.5,
        stair_stall=-0.5,
        termination=-0.5,
        tracking_lin_vel=3.0,
        tracking_ang_vel=2.0,
        lin_vel_z=-0.5,
        ang_vel_xy=-0.1,
        orientation=-0.5,
        base_height=-2.0,
        height_tracking=1.5,
        torques=-5e-6,
        joint_power=-2e-6,
        leg_dof_acc=-1e-7,
        wheel_dof_acc=-2.5e-9,
        action_rate=-0.005,
        smoothness=-0.005,
        collision=-0.5,
        stand_still=-2.0,
        moving_hip_default=-1.0,
        joint_pos_penalty=-0.5,
        wheel_speed=-2e-4,
        wheel_vel_penalty=-0.01,
        wheel_contact_loss=-0.2,
    )
