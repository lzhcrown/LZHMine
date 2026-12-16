"""G12 v8 with Genesis rewards and the third value reserved for dedicated draws."""

from experiments.g12_v8.config import POLICY, RUNNER as V8_RUNNER, configure_environment as configure_v8
from experiments.registry import PLATFORM_V2_EXPERIMENT


KEY = PLATFORM_V2_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "v8_genesis_nezha_raw_reserved"
RUNNER = {
    **V8_RUNNER,
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2", REVISION],
    "wandb_notes": "Raw Genesis rewards only on reserved in-place turns and strafes. Random draws "
                   "use the ordinary reward and value. Stairs and platforms retain their v8 rules.",
}


def configure_environment(cfg):
    configure_v8(cfg)
    cfg.commands.maneuver_reserved_only = True
    # EmberLuo/wheel_quadruped_genesis@79a5ea6, REWARD_ENTRIES and wheel_legged.yaml.
    # These are positive magnitudes. Only the mixer subtracts the energy group.
    layers = {
        "task": dict(tracking_lin_x_vel=.25, tracking_lin_y_vel=.25, tracking_ang_vel=.15,
                     tracking_lin_xy_yaw_frame=.20, upright=.10, feet_distance_xy_exp=.05,
                     feet_air_time=.20, tracking_leg_length=.10, survive=.02),
        "style": dict(smooth=.10, symmetry=.20, air_time_adjusted=.30, sinusoid_foot_height=.20,
                      sinusoid_contact_timing=.20, anti_phase_diagonal=.15),
        "safety": dict(lin_vel_z=.30, ang_vel_xy=.20, collision=.30, dof_acc=.05,
                       dof_force=.05, projected_gravity=.10, feet_contact=.15, feet_stumble=.15),
        "energy": dict(joint_action_rate=.05, wheel_action_rate=.05),
    }
    cfg.rewards.maneuver_scales = {name: w for layer in layers.values() for name, w in layer.items()}
    cfg.rewards.genesis_maneuver = dict(
        adapter="nezha_raw",
        source_revision="79a5ea6481321ab9de3c01ad21feb763d97a4953",
        layers={group: list(weights) for group, weights in layers.items()},
        mix_weights=dict(task=1., style=.6, safety=.8, energy=.3),
        middle_weights=dict(feet_air_time=.10, air_time_adjusted=.15, sinusoid_foot_height=.10,
                            sinusoid_contact_timing=.10, anti_phase_diagonal=.07),
        # Genesis applies these directly per policy step, independently of the other tables.
        output_scale=3., survival_bonus=.02,
        ramp_steps=48000,  # 2,000 G12 rollouts of 24 control steps
        tracking_linx_sigma=.2, tracking_liny_sigma=.1, tracking_ang_sigma=.6,
        tracking_xy_sigma=.10, upright_sigma=.25, stance_sigma=.10, symmetry_sigma=1.,
        # The leg-length channel follows the single clearance command visible to the actor.
        height_sigma_m=cfg.rewards.height_tracking_sigma ** .5,
        gait_freq=1.5, gait_lift_amp=.05, gait_height_sigma=.25, gait_contact_sigma=.5,
        gait_same_sigma=.15, gait_anti_sigma=.15, obstacle_thr=.04, obstacle_kappa=.02,
        swing_time_s=.20, swing_sigma_s=.06, min_lift_m=.01, max_lift_m=.065,
        min_shift_m=cfg.rewards.maneuver_min_swing_distance_m, min_contact_n=1.,
        lin_vel_z_sigma=.2, ang_vel_xy_sigma=.5, collision_sigma=10.,
        velocity_change_sigma=.25, effort_sigma=.35, gravity_gate_ceil=.7,
        reference_leg_scale=.5, reference_wheel_scale=10., smooth_sigma=.5, stumble_sigma=4.,
    )
