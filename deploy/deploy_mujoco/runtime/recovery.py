"""MuJoCo flat-ground replay for a Nezha leg-only recovery student."""

from contextlib import nullcontext
import time
from types import SimpleNamespace

import numpy as np
import torch

from legged_gym.terrains.recovery_terrain import RecoverySpawn


def replay_fall_recovery(mujoco, model, data, runtime, args, cfg, root_id, root_qpos,
                         qpos_ids, dof_ids, gyro, dt, substeps):
    settings = runtime.control_config["recovery"]
    pose = args.recovery_pose or settings["initial_pose"]
    defaults = np.array(cfg["default_dof_pos"])
    # The flat part of scene.xml is west of the stairs and platforms.
    origin = torch.tensor([[-10., 0., 0.]])
    rng = torch.Generator().manual_seed(args.recovery_seed)
    plane = torch.zeros(1, dtype=torch.long)
    spawn_cfg = SimpleNamespace(
        recovery=SimpleNamespace(**settings),
        init_state=SimpleNamespace(default_joint_angles=dict(zip(cfg["joint_names"], defaults))),
    )
    spawn = RecoverySpawn(spawn_cfg, device="cpu")
    episode_steps = int(round(settings["episode_length_s"] / dt))
    settle_steps = settings["settle_steps"]
    commands = np.zeros(3)
    if not 0 <= settle_steps < episode_steps:
        raise ValueError("Recovery export must leave time for the policy after settling")
    print(f"Recovery on plane | release={pose} | settling={settle_steps * dt:.2f}s | episode={episode_steps * dt:.2f}s")
    with (nullcontext() if args.headless else mujoco.viewer.launch_passive(model, data)) as viewer:
        total = step = episode = 0
        while viewer is None or viewer.is_running():
            wall = time.perf_counter()
            if step == 0:
                mujoco.mj_resetData(model, data)
                state = spawn.sample(origin, plane, plane, pose=pose, generator=rng)[0].numpy()
                # Isaac Gym stores xyzw, while MuJoCo free joints use wxyz.
                data.qpos[root_qpos:root_qpos + 7] = state[[0, 1, 2, 6, 3, 4, 5]]
                data.qpos[qpos_ids] = defaults
                runtime.reset()
                episode += 1
            mujoco.mj_forward(model, data)
            gravity = -data.xmat[root_id].reshape(3, 3)[2]
            if step == settle_steps:
                print(f"takeover episode={episode} at {step * dt:.2f}s | "
                      f"base_z={data.qpos[root_qpos + 2]:.3f}m | projected_gravity={gravity.round(3)}")
            # Observe and control throughout settling. Only the requested leg
            # target changes from following measured angles to policy commands.
            actions, _ = runtime.step(data.sensordata[gyro], gravity, commands,
                                      data.qpos[qpos_ids], data.qvel[dof_ids])
            for _ in range(substeps):
                data.qfrc_applied[:] = 0.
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
            step += 1
            relative = data.qpos[root_qpos:root_qpos + 3] - origin[0].numpy()
            if step >= episode_steps or abs(relative[:2]).max() > settings["max_xy"] or relative[2] < settings["min_z"]:
                step = 0
            if args.duration > 0 and total * dt + 1e-12 >= args.duration:
                break
    print(f"Recovery replay ended | simulated_time={total * dt:.2f}s | final base_z={data.qpos[root_qpos+2]:.3f}m")
