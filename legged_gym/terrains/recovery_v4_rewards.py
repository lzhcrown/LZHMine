"""Method 1 reward rates and evaluation thresholds for the G7 v4 transfer."""

from legged_gym.terrains.recovery_rewards import configure_recovery_rewards


def configure_recovery_v4_rewards(rewards):
    configure_recovery_rewards(rewards)
    # Use Nezha's standing height and the Method 1 four-wheel support threshold.
    rewards.base_height_target = 0.52
    rewards.support_height_min = 0.30

    # Thunder Method 1 last-second frame indicator, independent of G7's
    # continuous standing criterion. The upstream indicator includes wheel angles.
    rewards.source_success_height = 0.30
    rewards.source_success_joint_error = 0.50
    rewards.source_success_joint_speed = 0.10
    rewards.source_success_gravity_error = 0.10
    rewards.scales.recovery_step_counter = 1.0e-6
    rewards.scales.recovery_success_rate = 1.0e-6
