"""Dog27 Recovery reward rates and Nezha's separate hold evaluation."""
import math
from types import SimpleNamespace


def configure_recovery_rewards(rewards, *, effort_reference=40.0):
    """Use the largest actuator limit (Nm) as the shared effort denominator."""
    if not math.isfinite(effort_reference) or effort_reference <= 0:
        raise ValueError("Recovery effort_reference must be finite and positive")
    rewards.only_positive_rewards = False
    rewards.platform_scales = {}
    rewards.platform_reward_profile = None
    rewards.soft_dof_pos_limit = 0.9
    rewards.effort_reference = effort_reference
    rewards.scales = SimpleNamespace(
        upright=1.2,
        stand=3.0,
        stable=1.5,
        standing_spin=-0.40,
        standing_drift=-0.35,
        standing_target_rate=-0.25,
        effort=-0.60,
        action_rate=-0.06,
        joint_limits=-2.0,
        body_spin=-0.04,
    )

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
