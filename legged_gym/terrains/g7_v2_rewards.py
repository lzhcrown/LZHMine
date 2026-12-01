"""Reward rates for Nezha G7 v2 platform training."""


def configure_platform_rewards(rewards):
    """Apply the same profile on the approach, platform and landing."""
    rewards.platform_reward_profile = "shared_platform"
    rewards.only_positive_rewards = True
    rewards.tracking_sigma = 0.25
    rewards.base_height_target = rewards.platform_base_height_target = 0.52
    rewards.platform_standing_speed_m_s = 0.1

    # Match the average costs of Dreamwaq/main M20 (27ef380) on one prior
    # Nezha rollout: g12_v1_mirror_review.zip, platform_100cm, seed 10.
    # The 565 original decisions contain noise-free joint rates. At each
    # decision reconstruct the first substep torque from clipped original
    # actions, nominal Nezha PD gains, current state and URDF effort limits.
    # Mean sum(tau²) = 25357.06 (N m)², mean sum(|tau*qdot|) = 513.12 W.
    # For 564 successive velocity differences over 0.020 s, mean sum(a²)
    # = 102134.98 (rad/s²)² and mean sum(|a|) = 470.34 rad/s².
    # Round -5e-6 * 25357.06 / 513.12 and -1e-7 * 102134.98 / 470.34
    # to two significant figures. These are initial estimates for G7 v2.
    rewards.platform_scales = {
        "tracking_lin_vel": 3.0,
        "lin_vel_z": -2.0,
        "ang_vel_xz": -0.05,
        "joint_power": -2.5e-4,
        "joint_acc_l1": -2.2e-5,
        "moving_leg_posture": -0.6,
        "standing_leg_posture": -1.5,
        "hip_default": -1.0,
        "base_height": -10.0,
    }
