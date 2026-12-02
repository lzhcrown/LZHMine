"""MuJoCo playback for a zero-command recovery policy exported from Isaac Gym."""

import math
from contextlib import nullcontext
import time

import numpy as np


def release_quaternion(pose, rng):
    """MJCF free joints store orientation in wxyz order."""
    half = math.sqrt(.5)
    if pose == "random":
        q = rng.normal(size=4)
        return q / np.linalg.norm(q)
    return {"left": (half, -half, 0., 0.), "right": (half, half, 0., 0.),
            "back": (0., 1., 0., 0.), "prone": (1., 0., 0., 0.)}[pose]


def replay_fall_recovery(mujoco, model, data, runtime, args, cfg, root_id, root_qpos,
                         qpos_ids, dof_ids, gyro, dt, substeps):
    settings = runtime.control_config["recovery"]
    pose = args.recovery_pose or settings["initial_pose"]
    rng = np.random.default_rng(args.recovery_seed)
    defaults = np.array(cfg["default_dof_pos"])
    leg = np.ones(len(defaults), dtype=bool)
    leg[runtime.observation_config["wheel_indices"]] = False
    leg_ranges = model.jnt_range[model.dof_jntid[dof_ids[leg]]]
    noise = settings["leg_angle_noise"]
    passive_steps = settings["passive_steps"]
    episode_steps = int(round(settings["episode_length_s"] / dt))
    commands = np.zeros(3)
    if not 0 < passive_steps < episode_steps:
        raise ValueError("Recovery export must leave time to act after the passive drop")
    print(f"Recovery on plane | release={pose} | passive={passive_steps * dt:.2f}s | episode={episode_steps * dt:.2f}s")
    with (nullcontext() if args.headless else mujoco.viewer.launch_passive(model, data)) as viewer:
        total = 0
        while viewer is None or viewer.is_running():
            step = total % episode_steps
            wall = time.perf_counter()
            if step == 0:
                mujoco.mj_resetData(model, data)
                data.qpos[root_qpos:root_qpos + 3] = [-10., 0., settings["drop_height"]]
                data.qpos[root_qpos + 3:root_qpos + 7] = release_quaternion(pose, rng)
                pos = defaults.copy()
                pos[leg] = np.clip(pos[leg] + rng.uniform(-noise, noise, leg.sum()), *leg_ranges.T)
                data.qpos[qpos_ids] = pos
                runtime.reset()
            # Read sensors and transforms at the current integration endpoint.
            mujoco.mj_forward(model, data)
            gravity = -data.xmat[root_id].reshape(3, 3)[2]
            sensors = (data.sensordata[gyro].copy(), gravity, commands,
                       data.qpos[qpos_ids].copy(), data.qvel[dof_ids].copy())
            if step < passive_steps and not runtime.recovery_method1:
                runtime.observations.update(runtime.build_one_step(*sensors))
            else:
                if step == passive_steps:
                    print(f"takeover episode={1 + total // episode_steps} at {step * dt:.2f}s | "
                          f"base_z={data.qpos[root_qpos + 2]:.3f}m | projected_gravity={gravity.round(3)}")
                # Method 1 observes previous policy commands during free fall.
                # Commands still produce zero applied torque until takeover.
                actions, _ = runtime.step(*sensors)
            for _ in range(substeps):
                data.qfrc_applied[:] = 0.
                if step >= passive_steps:
                    torques = runtime.compute_torques(actions, data.qpos[qpos_ids], data.qvel[dof_ids])
                    data.qfrc_applied[dof_ids] = torques.cpu().numpy()
                mujoco.mj_step(model, data)
            if viewer is not None:
                with viewer.lock():
                    viewer.cam.lookat[:] = data.xpos[root_id]
                    viewer.cam.distance = 2.5
                viewer.sync()
                time.sleep(max(0., dt - (time.perf_counter() - wall)))
            total += 1
            if args.duration > 0 and total * dt + 1e-12 >= args.duration:
                break
    print(f"Recovery replay ended | simulated_time={total * dt:.2f}s | final base_z={data.qpos[root_qpos+2]:.3f}m")
