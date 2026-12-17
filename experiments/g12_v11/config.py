"""G12 v4 with Dog27 locomotion on all non-platform terrain, including stairs."""

from types import SimpleNamespace

from experiments.g12_v4.config import POLICY, RUNNER as V4_RUNNER, configure_environment as configure_v4
from experiments.registry import PLATFORM_V11_EXPERIMENT


KEY = PLATFORM_V11_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "v4_dog27_platform_smoothing_0p008"
RUNNER = {
    **V4_RUNNER,
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "dog27", REVISION],
    "wandb_notes": "G12 v4 dual critic and commands. Dog27 on ordinary terrain and stairs. "
                   "Platform action rate and smoothness both use -0.008.",
}


def configure_environment(cfg):
    configure_v4(cfg)
    rewards = cfg.rewards
    # Keep v4's summation order for the existing terms and append smoothness.
    platform = rewards.platform_scales
    shared = sorted(vars(rewards.scales).keys() & platform.keys())
    rewards.platform_scales = {**{name: platform[name] for name in shared}, **platform}
    rewards.platform_scales.update(action_rate=-0.008, smoothness=-0.008)
    curriculum_tracking_scale = rewards.scales.tracking_lin_vel

    # uwvwko-zzz/uw_rl_mjlab 94636af, Dog27-Rough-Blind. No thin walls on this map.
    rewards.scales = SimpleNamespace(
        track_linear_velocity=1.0,
        track_angular_velocity=1.0,
        body_orientation_l2=-2.5,
        pose=0.5,
        body_ang_vel=-0.1,
        is_terminated=-200.0,
        joint_acc_l2=-2.5e-7,
        joint_pos_limits=-10.0,
        action_rate_l2=-0.05,
        stand_still=-1.0,
        wheel_roll_tracking=0.35,
        wheel_contact_bonus=0.05,
        leg_motion_penalty=-0.01,
        commanded_uphill_progress=3.0,
    )
    rewards.dog27 = dict(
        curriculum_tracking_scale=curriculum_tracking_scale,
        linear_std=0.5,
        yaw_variance=0.5,
        yaw_xy_factor=0.05,
        # Hip, thigh, calf (rad). Dog27 uses identical walking/running tolerances.
        pose_standing_std=[0.05, 0.10, 0.15],
        pose_moving_std=[0.15, 0.35, 0.50],
        standing_threshold=0.10,
        soft_joint_limit_factor=0.90,
        wheel_speed_std=8.0,
        lateral_fade_speed=0.25,
        contact_force_threshold=1.0,
        leg_motion_threshold=0.05,
        tilt_relax_start=0.08,
        tilt_relax_end=0.30,
        contact_target=0.85,
        min_penalty_scale=0.20,
        uphill_min_outward_speed=0.10,
    )
