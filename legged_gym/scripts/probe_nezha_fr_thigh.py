"""Paired Isaac Gym experiment on a frozen G12 policy's right-front thigh target."""

import argparse
import json
import math
import multiprocessing
from datetime import datetime
from pathlib import Path

if __package__:
    from ._bootstrap import configure_runtime
else:
    from _bootstrap import configure_runtime

configure_runtime(isaac_gym=True)

from experiments.registry import DEFAULT_EXPERIMENT, MIXED_COURSE_EXPERIMENT_KEYS, REPO_ROOT
from legged_gym.evaluation.config import parse_args as evaluation_args, resolve_checkpoint
from legged_gym.scripts.evaluate_nezha_moe_cts import prepare_evaluation, sha256, write_json


TERRAINS = ("platform_100cm", "flat")
ARMS = ("baseline", "sham", "intervention")
STABILITY = dict(earliest_s=5.0, consecutive_s=0.4, edge_margin_m=1.1,
                 wheel_bottom_tolerance_m=0.08, min_supported_wheels=3, min_fz_N=1.0,
                 vx_range_m_s=[0.55, 1.1], max_abs_vy_m_s=0.15, max_abs_vz_m_s=0.30,
                 max_abs_yaw_rate_rad_s=0.35, max_tilt_deg=15.0, max_tilt_rate_rad_s=1.0)


def driving_state(env, terrain):
    """Classify the live wheel footprints without advancing the traversal detector."""
    from legged_gym.evaluation.traversal import wheel_centers_and_extents

    state = env.rigid_body_states.view(1, env.num_bodies, 13)[:, env.measurement_wheel_indices]
    centers, extents = wheel_centers_and_extents(
        state, env._wheel_collision_offsets, env._wheel_collision_axes, env._wheel_radii, env._wheel_widths)
    low, high = (centers - extents)[0], (centers + extents)[0]
    xmin, xmax, ymin, ymax = env.patch_bounds[0].tolist()
    z = 0.
    if terrain == "platform_100cm":
        half = float(env.middle_half_width[0, 0])
        cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
        xmin, xmax, ymin, ymax = cx - half, cx + half, cy - half, cy + half
        z = float(env.middle_height[0, 0])
    on_surface = bool(((low[:, 0] >= xmin) & (high[:, 0] <= xmax) &
                       (low[:, 1] >= ymin) & (high[:, 1] <= ymax) &
                       ((low[:, 2] - z).abs() <= STABILITY["wheel_bottom_tolerance_m"])).all())
    load = env.contact_forces[0, env.measurement_wheel_indices, 2]
    vx, vy = env.base_lin_vel[0, :2].tolist()
    omega = env.base_ang_vel[0]
    stable = (on_surface and xmax - float(high[:, 0].max()) >= STABILITY["edge_margin_m"]
              and int((load > STABILITY["min_fz_N"]).sum()) >= STABILITY["min_supported_wheels"]
              and STABILITY["vx_range_m_s"][0] <= vx <= STABILITY["vx_range_m_s"][1]
              and abs(vy) <= STABILITY["max_abs_vy_m_s"]
              and abs(float(env.root_states[0, 9])) <= STABILITY["max_abs_vz_m_s"]
              and abs(float(omega[2])) <= STABILITY["max_abs_yaw_rate_rad_s"]
              and float(omega[:2].norm()) <= STABILITY["max_tilt_rate_rad_s"]
              and float(env.projected_gravity[0, 2]) <= -math.cos(math.radians(STABILITY["max_tilt_deg"])))
    return stable, on_surface


def run_arm(output, terrain, arm, options):
    from isaacgym import gymapi
    import torch
    from legged_gym.evaluation.paired_target_env import PairedTargetEnv
    from legged_gym.evaluation.target_probe_trace import ProbeTrace

    torch.set_num_threads(1)
    args = evaluation_args(["--group", options.group, "--checkpoint-path", str(options.checkpoint),
                            "--terrain-types", terrain, "--speed", "0.8", "--seed", str(options.seed),
                            "--sim-device", "cpu", "--num-threads", "1", "--no-record", "--episodes-per-env", "1"])
    path = resolve_checkpoint(args, options.group)
    cfg, policy, sim, _, _, _ = prepare_evaluation(args, options.group, path)
    policy.requires_grad_(False)
    output.mkdir(parents=True, exist_ok=False)
    env = PairedTargetEnv(cfg, sim, gymapi.SIM_PHYSX, "cpu", True)
    try:
        dt = float(env.dt)
        pulse_steps = max(1, round(options.duration / dt))
        required = max(1, round(STABILITY["consecutive_s"] / dt))
        earliest_step = round(STABILITY["earliest_s"] / dt)
        planned_step = None
        if arm != "baseline":
            baseline = json.loads((output.parent / "baseline/run.json").read_text())
            planned_step = baseline["trigger_step"]
        trigger, consecutive, step = None, 0, 0
        env.reset()
        with torch.inference_mode(), ProbeTrace(env, terrain, output) as trace:
            env.substep_sink = trace.sample_substep
            while not env.evaluation_complete:
                stable, on_surface = driving_state(env, terrain)
                consecutive = consecutive + 1 if stable else 0
                ready = step >= earliest_step and consecutive >= required
                if trigger is None and (ready if planned_step is None else step == planned_step):
                    if not ready:
                        raise RuntimeError("Replay did not reproduce stable trigger conditions")
                    trigger = step
                window = trigger is not None and trigger <= step < trigger + pulse_steps
                active = window and arm == "intervention"
                env.set_fr_thigh_correction(options.max_correction if active else 0.)
                obs = env.get_observations()
                actions, student, actor, _, _ = policy.act_inference_with_diagnostics(obs)
                trace.begin_step(step, actions, student, actor, window, active, stable, on_surface)
                env.step(actions)
                step += 1
            env.substep_sink = None
        episode = env.completed_episodes[-1]
        metadata = dict(group=options.group, terrain=terrain, arm=arm, checkpoint=str(path),
                        checkpoint_sha256=sha256(path), seed=args.seed, command_vx_m_s=args.speed,
                        stability=STABILITY, trigger_step=trigger, pulse_steps=pulse_steps,
                        max_correction_rad=options.max_correction, control_dt_s=dt,
                        action_scale=cfg.control.action_scale, clip_actions=cfg.normalization.clip_actions,
                        physics_dt_s=float(sim.dt), physx_solver_threads=sim.physx.num_threads,
                        isaac_gym_device="cpu", physics_engine="PhysX", torch_version=torch.__version__,
                        step_count=step, default_angles_rad={name[:-6]: float(value) for name, value
                            in zip(env.dof_names, env.default_dof_pos[0]) if name.endswith("_joint")},
                        outcome=episode["status"], termination_reason=episode["reason"],
                        elapsed_s=episode["trial_elapsed_s"])
        write_json(output / "run.json", metadata)
        if trigger is None or trigger + pulse_steps > step:
            raise RuntimeError("The episode ended without a complete pulse at stable driving speed")
        print(f"{terrain} {arm}: trigger {trigger * dt:.2f}s, {step} control intervals, {episode['reason']}",
              flush=True)
    finally:
        env.gym.destroy_sim(env.sim)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=MIXED_COURSE_EXPERIMENT_KEYS, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--terrains", nargs="+", choices=TERRAINS, default=TERRAINS)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--max-correction", type=float, default=0.08, help="Maximum target shift in radians")
    parser.add_argument("--duration", type=float, default=0.20, help="Requested pulse duration in seconds")
    opts = parser.parse_args()
    if not all(math.isfinite(v) and v > 0 for v in (opts.duration, opts.max_correction)) or opts.seed < 0:
        parser.error("Pulse duration and correction must be finite and positive, and seed nonnegative")
    if len(set(opts.terrains)) != len(opts.terrains):
        parser.error("Specify each terrain only once")
    selection = evaluation_args(["--group", opts.group])
    selection.checkpoint_path = opts.checkpoint
    opts.checkpoint = resolve_checkpoint(selection, opts.group)
    root = opts.output_dir or REPO_ROOT / "evaluations" / datetime.now().strftime(f"{opts.group}_fr_thigh_%Y%m%d_%H%M%S")
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    ctx = multiprocessing.get_context("spawn")
    for terrain in opts.terrains:
        for arm in ARMS:
            # Fresh single-env processes recreate the solver contact history as well as the policy history.
            process = ctx.Process(target=run_arm, args=(root / terrain / arm, terrain, arm, opts))
            process.start()
            process.join()
            if process.exitcode:
                raise RuntimeError(f"{terrain}/{arm} failed (exit {process.exitcode}); traces in {root}")
        from legged_gym.evaluation.verify_target_probe import verify_pair
        write_json(root / terrain / "verification.json", verify_pair(root, terrain))
    print(f"Verified paired traces: {root}")


if __name__ == "__main__":
    main()
