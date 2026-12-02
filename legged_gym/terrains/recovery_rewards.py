"""Method 1 reward rates and standing criteria for the Nezha recovery task."""
from types import SimpleNamespace


def configure_recovery_rewards(rewards):
    rewards.only_positive_rewards = False
    rewards.platform_scales = {}
    rewards.platform_reward_profile = None
    rewards.base_height_target = 0.52
    rewards.height_sigma = 0.10
    rewards.leg_posture_sigma = 0.50
    rewards.support_height_min = 0.40
    rewards.support_load_min = 1.0           # N per wheel, world vertical
    rewards.coordination_speed_sum = 40.0    # rad/s summed over four wheels
    rewards.collision_force_clip = 50.0      # N per body before squaring
    rewards.cw_initial = 0.30
    rewards.cw_decay = 0.968

    # Used for evaluation only. Environment code measures uninterrupted hold time.
    rewards.success_height_range = [0.48, 0.58]
    rewards.success_tilt_deg = 15.0
    rewards.success_leg_rmse = 0.20          # rad across 12 leg joints
    rewards.success_base_lin_speed = 0.15    # m/s
    rewards.success_base_ang_speed = 0.35    # rad/s
    rewards.success_leg_speed = 0.50         # rad/s, each leg joint
    rewards.success_wheel_speed = 1.0        # rad/s, each wheel
    rewards.success_wheel_load_min = 5.0     # N per wheel, world vertical
    rewards.success_body_force_max = 5.0     # N per trunk/thigh/calf link

    rewards.scales = SimpleNamespace(
        recovery_stand_joint_pos=42.0,
        recovery_base_height=120.0,
        recovery_base_orientation=50.0,
        recovery_body_collision=-1.0e-2,
        recovery_action_rate_legs=-2.0e-3,
        recovery_support_state=5.0,
        recovery_wheel_leg_coord=5.0,
        recovery_joint_deviation=-2.0e-3,
        recovery_joint_velocity=-3.0e-3,
        recovery_torques=-5.0e-6,
        recovery_joint_acceleration=-5.0e-8,
        recovery_wheel_velocity=-3.0e-3,
    )
