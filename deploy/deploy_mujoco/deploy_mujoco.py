"""MuJoCo deployment runner for an exported Nezha WF-CTS student.

The model must expose a free base and the 16 joints listed in the YAML file.
Torques are written through ``qfrc_applied``, so dedicated MJCF actuators are
not required.
"""

import argparse
import os
import sys
import threading
import time

import numpy as np
import torch
import yaml


DEPLOY_DIR = os.path.dirname(os.path.realpath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(DEPLOY_DIR))
# The local package lives under rsl_rl/rsl_rl; adding only REPO_ROOT
# exposes the outer directory as a namespace without rsl_rl.utils.
for source_root in (REPO_ROOT, os.path.join(REPO_ROOT, "rsl_rl")):
    if source_root not in sys.path:
        sys.path.insert(0, source_root)

from deploy.deploy_mujoco.runtime import NezhaCTSPolicyRuntime


# Keep interactive commands inside the ranges used during training.
COMMAND_MIN = np.asarray([-1.0, -0.6, -1.0], dtype=np.float32)
COMMAND_MAX = np.asarray([1.0, 0.6, 1.0], dtype=np.float32)


TERRAIN_NAMES = ("stairs_25cm", "stairs_30cm", "platform_90cm", "platform_100cm")


class KeyboardCommandController:
    """Thread-safe velocity commands updated by MuJoCo's viewer callback."""

    def __init__(self, initial, linear_step=0.1, yaw_step=0.1):
        self._lock = threading.Lock()
        self._commands = np.clip(
            np.asarray(initial, dtype=np.float32), COMMAND_MIN, COMMAND_MAX
        )
        self._linear_step = float(linear_step)
        self._yaw_step = float(yaw_step)
        self._reset_requested = False
        self.quit_requested = threading.Event()
        self._terrain_requested = None

    def get(self):
        with self._lock:
            return self._commands.copy()

    def consume_reset_request(self):
        with self._lock:
            requested = self._reset_requested
            terrain_index = self._terrain_requested
            self._reset_requested = False
            self._terrain_requested = None
            return requested, terrain_index

    def on_key(self, keycode):
        if keycode == 256:  # GLFW_KEY_ESCAPE
            self.quit_requested.set()
            return
        key = chr(keycode).upper() if 0 <= keycode < 256 else ""
        with self._lock:
            if key == "W":
                self._commands[0] += self._linear_step
            elif key == "S":
                self._commands[0] -= self._linear_step
            elif key == "A":
                self._commands[1] += self._linear_step
            elif key == "D":
                self._commands[1] -= self._linear_step
            elif key == "Q":
                self._commands[2] += self._yaw_step
            elif key == "E":
                self._commands[2] -= self._yaw_step
            elif keycode == 32:  # Space
                self._commands.fill(0.0)
            elif key == "R":
                self._commands.fill(0.0)
                self._reset_requested = True
                self._terrain_requested = None
            elif key in ("1", "2", "3", "4"):
                self._commands.fill(0.0)
                self._terrain_requested = int(key) - 1
                self._reset_requested = True
            else:
                return
            np.clip(self._commands, COMMAND_MIN, COMMAND_MAX, out=self._commands)
            commands = self._commands.copy()
        print(
            f"command [vx, vy, yaw] = "
            f"[{commands[0]:+.2f}, {commands[1]:+.2f}, {commands[2]:+.2f}]"
        )


def _resolve(path):
    if path is None:
        return None
    return path if os.path.isabs(path) else os.path.normpath(
        os.path.join(DEPLOY_DIR, path)
    )


def _resolve_config(path):
    if os.path.isabs(path):
        return path
    if os.path.dirname(path):
        return os.path.normpath(os.path.join(DEPLOY_DIR, path))
    config_name = path if path.endswith(".yaml") else f"{path}.yaml"
    return os.path.join(DEPLOY_DIR, "configs", config_name)


def _require_file(path, description):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{description} does not exist: {path}\n"
            "Paths may be absolute or relative to deploy/deploy_mujoco."
        )


def _load_config(path):
    with open(path, "r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def _terrain_spawns(model, base_height):
    """Use the ground-level sites in the MJCF as the lane starting positions."""
    positions = {}
    for name in TERRAIN_NAMES:
        site = model.site(f"spawn_{name}")
        if site.bodyid[0] != 0:
            raise ValueError(f"Lane spawn_{name} must be a fixed world site")
        positions[name] = site.pos + [0., 0., base_height]
    return positions


def _joint_addresses(mujoco, model, joint_names):
    qpos_addresses = []
    dof_addresses = []
    for name in joint_names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise ValueError(f"MuJoCo model is missing joint: {name}")
        qpos_addresses.append(int(model.jnt_qposadr[joint_id]))
        dof_addresses.append(int(model.jnt_dofadr[joint_id]))
    return np.asarray(qpos_addresses), np.asarray(dof_addresses)


def _find_free_joint(mujoco, model):
    for joint_id in range(model.njnt):
        if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
            return joint_id
    raise ValueError(
        "Nezha sim-to-sim requires a floating-base MJCF/URDF. "
        "The supplied model has no free joint."
    )


def _sensor_slice(mujoco, model, name, expected_dim):
    sensor_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SENSOR, name
    )
    if sensor_id < 0:
        raise ValueError(f"MuJoCo model is missing sensor: {name}")
    dimension = int(model.sensor_dim[sensor_id])
    if dimension != expected_dim:
        raise ValueError(
            f"Sensor {name} has dimension {dimension}, expected {expected_dim}"
        )
    address = int(model.sensor_adr[sensor_id])
    return slice(address, address + dimension)


def _reset_robot(
    mujoco,
    model,
    data,
    runtime,
    root_qpos_address,
    qpos_addresses,
    default_dof_pos,
    initial_base_position,
):
    """Restore the nominal standing pose and clear policy/control history."""
    mujoco.mj_resetData(model, data)
    data.qpos[root_qpos_address : root_qpos_address + 7] = [
        initial_base_position[0],
        initial_base_position[1],
        initial_base_position[2],
        1.0,
        0.0,
        0.0,
        0.0,
    ]
    data.qpos[qpos_addresses] = np.asarray(default_dof_pos)
    data.qvel[:] = 0.0
    data.qfrc_applied[:] = 0.0
    runtime.reset()
    mujoco.mj_forward(model, data)


def _settle_robot(
    mujoco,
    model,
    data,
    runtime,
    qpos_addresses,
    dof_addresses,
    settle_time_s,
):
    """Settle the nominal pose under zero-action PD before opening the viewer."""
    zero_actions = torch.zeros(16, dtype=torch.float32, device=runtime.device)
    settle_steps = max(0, int(round(settle_time_s / model.opt.timestep)))
    for _ in range(settle_steps):
        torques = runtime.compute_torques(
            zero_actions,
            data.qpos[qpos_addresses],
            data.qvel[dof_addresses],
        )
        data.qfrc_applied[:] = 0.0
        data.qfrc_applied[dof_addresses] = torques.cpu().numpy()
        mujoco.mj_step(model, data)
    data.qvel[:] = 0.0
    data.qfrc_applied[:] = 0.0
    runtime.reset()
    mujoco.mj_forward(model, data)


def run(args):
    if args.headless and args.duration <= 0:
        raise ValueError(
            "Headless simulation requires --duration to be greater than zero."
        )
    try:
        import mujoco
        import mujoco.viewer
    except ImportError as exc:
        raise RuntimeError("Install the optional MuJoCo dependency: pip install mujoco") from exc
    if not hasattr(mujoco, "MjModel"):
        raise RuntimeError(
            "The official mujoco package is not installed; the local mujoco directory "
            "was imported as a namespace instead. Run: pip install mujoco"
        )

    config_path = _resolve_config(args.config)
    _require_file(config_path, "Deployment config")
    cfg = _load_config(config_path)
    model_path = _resolve(cfg.get("model_path"))
    policy_path = _resolve(getattr(args, "policy", None) or cfg.get("policy_path"))
    if not model_path:
        raise ValueError("Set model_path in the deployment YAML")
    if not policy_path:
        raise ValueError("Set policy_path in the deployment YAML")
    _require_file(model_path, "MuJoCo model")
    _require_file(policy_path, "Exported policy")

    if args.device == "cpu" and "OMP_NUM_THREADS" not in os.environ:
        # A single robot runs inference on a small observation at 50 Hz.
        torch.set_num_threads(1)
    print(f"Loading policy: {policy_path}", flush=True)
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    free_joint_id = _find_free_joint(mujoco, model)
    root_qpos_address = int(model.jnt_qposadr[free_joint_id])
    root_body_id = int(model.jnt_bodyid[free_joint_id])
    qpos_addresses, dof_addresses = _joint_addresses(
        mujoco, model, cfg["joint_names"]
    )
    gyro_slice = _sensor_slice(mujoco, model, "base_gyro", 3)

    runtime = NezhaCTSPolicyRuntime(
        policy_path=policy_path,
        default_dof_pos=cfg["default_dof_pos"],
        p_gains=cfg["p_gains"],
        d_gains=cfg["d_gains"],
        action_scale=cfg["action_scale"],
        wheel_velocity_scale=cfg["wheel_velocity_scale"],
        history_steps=cfg.get("history_steps"),
        control_dt=1.0 / float(cfg.get("control_frequency_hz", 50)),
        joint_names=cfg["joint_names"],
        torque_limits=cfg["torque_limits"],
        device=args.device,
    )
    policy_dt = 1.0 / float(cfg.get("control_frequency_hz", 50))
    sim_steps_per_policy = max(1, int(round(policy_dt / model.opt.timestep)))
    if not np.isclose(sim_steps_per_policy * model.opt.timestep, policy_dt, atol=1e-9):
        raise ValueError("Control period must be an integer multiple of the MuJoCo timestep")
    recovery = runtime.control_config.get("recovery")
    if recovery is not None:
        if any((args.vx, args.vy, args.yaw)):
            raise ValueError("Recovery requires zero velocity commands")
        from deploy.deploy_mujoco.runtime.recovery import replay_fall_recovery
        return replay_fall_recovery(
            mujoco, model, data, runtime, args, cfg, root_body_id, root_qpos_address,
            qpos_addresses, dof_addresses, gyro_slice, policy_dt, sim_steps_per_policy,
        )
    if getattr(args, "recovery_pose", None) is not None:
        raise ValueError("--recovery-pose requires a G7 v3 recovery student export")
    scanner = None
    if runtime.student_frozen_terrain:
        from deploy.deploy_mujoco.runtime.terrain_scan import TerrainHeightScanner
        scanner = TerrainHeightScanner(mujoco, model, runtime.observation_config["height_offset"])
    print(f"CTS student: {runtime.student_encoder_type}, {runtime.num_experts} experts, observation schema loaded from model")
    initial_base_height = float(cfg.get("initial_base_height", 0.60))
    spawns = _terrain_spawns(model, initial_base_height)
    selected_terrain = args.terrain
    initial_base_position = spawns[selected_terrain]
    _reset_robot(
        mujoco,
        model,
        data,
        runtime,
        root_qpos_address,
        qpos_addresses,
        cfg["default_dof_pos"],
        initial_base_position,
    )
    settle_time_s = float(cfg.get("settle_time_s", 2.0))
    _settle_robot(
        mujoco,
        model,
        data,
        runtime,
        qpos_addresses,
        dof_addresses,
        settle_time_s,
    )

    command_controller = KeyboardCommandController(
        initial=[args.vx, args.vy, args.yaw],
        linear_step=args.linear_step,
        yaw_step=args.yaw_step,
    )
    viewer_context = (
        mujoco.viewer.launch_passive(
            model,
            data,
            key_callback=command_controller.on_key,
        )
        if not args.headless
        else None
    )
    print(f"Selected terrain: {selected_terrain}", flush=True)
    if viewer_context is not None:
        with viewer_context.lock():
            viewer_context.cam.lookat[:] = data.xpos[root_body_id]
            viewer_context.cam.distance = 8.0
            course_geom_groups = viewer_context.opt.geomgroup.copy()
        print("Terrain keys: " + ", ".join(f"{i}={name}" for i, name in enumerate(TERRAIN_NAMES, 1)))
        print("Keyboard: W/S=vx  A/D=vy  Q/E=yaw  Space=stop  R=reset current lane  Esc=quit", flush=True)
    simulated_time = 0.0
    policy_step = 0
    gate_log_interval = (
        args.gate_log_interval
        if args.gate_log_interval is not None
        else int(cfg.get("gate_log_interval", 100))
    )
    standby_enabled = bool(cfg.get("standby_at_zero_command", True)) and not (
        args.run_zero_policy
    )
    standby_qpos = data.qpos.copy()
    in_standby = standby_enabled and np.allclose(
        command_controller.get(), 0.0, atol=1e-8
    )
    try:
        while not command_controller.quit_requested.is_set() and (viewer_context is None or viewer_context.is_running()):
            reset_requested, terrain_index = command_controller.consume_reset_request()
            if reset_requested:
                if terrain_index is not None:
                    selected_terrain = TERRAIN_NAMES[terrain_index]
                    initial_base_position = spawns[selected_terrain]
                    if viewer_context is not None:
                        with viewer_context.lock():
                            # MuJoCo also binds number keys to geometry visibility.
                            # Keep the robot/course visible when selecting a lane.
                            viewer_context.opt.geomgroup[:] = course_geom_groups
                    print(f"Selected terrain: {selected_terrain}", flush=True)
                _reset_robot(
                    mujoco,
                    model,
                    data,
                    runtime,
                    root_qpos_address,
                    qpos_addresses,
                    cfg["default_dof_pos"],
                    initial_base_position,
                )
                _settle_robot(
                    mujoco,
                    model,
                    data,
                    runtime,
                    qpos_addresses,
                    dof_addresses,
                    settle_time_s,
                )
                standby_qpos = data.qpos.copy()
                in_standby = standby_enabled
                policy_step = 0
                print("Robot reset to its settled standby pose; command is zero.")

            step_start = time.perf_counter()
            commands = command_controller.get()
            zero_command = np.allclose(commands, 0.0, atol=1e-8)
            if standby_enabled and zero_command:
                if not in_standby:
                    standby_qpos = data.qpos.copy()
                    runtime.reset()
                    in_standby = True
                data.qpos[:] = standby_qpos
                data.qvel[:] = 0.0
                data.qfrc_applied[:] = 0.0
                mujoco.mj_forward(model, data)
                if viewer_context is not None:
                    viewer_context.cam.lookat[:] = data.xpos[root_body_id]
                    viewer_context.sync()
                    remaining = policy_dt - (time.perf_counter() - step_start)
                    if remaining > 0:
                        time.sleep(remaining)
                simulated_time += policy_dt
                if args.duration > 0 and simulated_time + 1e-12 >= args.duration:
                    break
                continue
            if in_standby:
                runtime.reset()
                in_standby = False

            scan = None
            if scanner is not None:
                # mj_step integrated qpos. Refresh Cartesian transforms and sensors at that same endpoint.
                mujoco.mj_forward(model, data)
                scan = scanner.scan(data, data.xpos[root_body_id], data.xquat[root_body_id])
            rotation = data.xmat[root_body_id].reshape(3, 3)
            projected_gravity = rotation.T @ np.array([0.0, 0.0, -1.0])
            # MuJoCo's gyro sensor is already expressed in the IMU/site body
            # frame, matching Isaac Gym's quat_rotate_inverse observation.
            angular_velocity = data.sensordata[gyro_slice].copy()
            dof_pos = data.qpos[qpos_addresses].copy()
            dof_vel = data.qvel[dof_addresses].copy()
            actions, _ = runtime.step(
                angular_velocity,
                projected_gravity,
                commands,
                dof_pos,
                dof_vel,
                height_scan=scan,
            )
            if runtime.num_experts > 0 and gate_log_interval > 0 and policy_step % gate_log_interval == 0:
                expert_probs = runtime.expert_probabilities().cpu().numpy()
                selected_expert = runtime.expert_names[int(np.argmax(expert_probs))]
                print(
                    f"step {policy_step:6d} | highest_weight={selected_expert} "
                    f"expert_weights={np.array2string(expert_probs, precision=3)}"
                )
            for _ in range(sim_steps_per_policy):
                # Isaac Gym recomputes PD torque at every 5 ms physics step
                # while keeping the 50 Hz policy action fixed.
                torques = runtime.compute_torques(
                    actions,
                    data.qpos[qpos_addresses],
                    data.qvel[dof_addresses],
                )
                data.qfrc_applied[:] = 0.0
                data.qfrc_applied[dof_addresses] = torques.cpu().numpy()
                mujoco.mj_step(model, data)
            if viewer_context is not None:
                viewer_context.cam.lookat[:] = data.xpos[root_body_id]
                viewer_context.sync()
                remaining = policy_dt - (time.perf_counter() - step_start)
                if remaining > 0:
                    time.sleep(remaining)
            simulated_time += sim_steps_per_policy * model.opt.timestep
            policy_step += 1
            if args.duration > 0 and simulated_time + 1e-12 >= args.duration:
                break
    finally:
        if viewer_context is not None:
            viewer_context.close()
    base_position = data.qpos[root_qpos_address : root_qpos_address + 3]
    print(
        f"Simulation finished: simulated_time={simulated_time:.2f}s, "
        f"policy_steps={policy_step}, "
        f"base_xyz={np.array2string(base_position, precision=3)}"
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-c",
        "--config",
        default="nezha_moe_cts.yaml",
        help=(
            "YAML file name in configs/ (default: nezha_moe_cts.yaml), or a "
            "path relative to deploy/deploy_mujoco."
        ),
    )
    parser.add_argument(
        "--terrain", choices=TERRAIN_NAMES, default=TERRAIN_NAMES[0],
        help="Starting lane (default: stairs_25cm). Keys 1-4 switch lanes.",
    )
    parser.add_argument("--policy", help="Override the YAML export path, relative to deploy/deploy_mujoco or absolute.")
    parser.add_argument("--recovery-pose", choices=("random", "left", "right", "back", "prone"),
                        help="Release orientation for a recovery student on flat ground.")
    parser.add_argument("--recovery-seed", type=int, default=10, help="Seed for recovery drops and joint perturbations.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--vx", type=float, default=0.0)
    parser.add_argument("--vy", type=float, default=0.0)
    parser.add_argument("--yaw", type=float, default=0.0)
    parser.add_argument(
        "--linear-step",
        type=float,
        default=0.1,
        help="Velocity increment for W/S/A/D in m/s.",
    )
    parser.add_argument(
        "--yaw-step",
        type=float,
        default=0.1,
        help="Yaw-rate increment for Q/E in rad/s.",
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help=(
            "Simulated seconds to run; by default the simulation runs until "
            "the viewer closes. Headless mode requires a value greater than zero."
        ),
    )
    parser.add_argument(
        "--run-zero-policy",
        action="store_true",
        help="Disable zero-command standby and expose the policy's raw zero-command behavior.",
    )
    parser.add_argument(
        "--gate-log-interval",
        type=int,
        default=None,
        help="Print MoE expert weights every N policy steps; 0 disables it.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
