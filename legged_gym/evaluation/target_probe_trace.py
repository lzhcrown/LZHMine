"""Synchronized actuator and robot measurements for a one-robot paired trial."""
import csv
import hashlib
import math
from contextlib import ExitStack
from pathlib import Path

from isaacgym.torch_utils import quat_rotate_inverse


LEGS = ("FL", "FR", "RL", "RR")
LEG_JOINTS = tuple(f"{leg}_{joint}" for leg in LEGS for joint in ("hip", "thigh", "calf"))
FLAGS = ("intervention_active", "pulse_window", "stable_start", "all_wheels_on_top_start")
JOINT_QUANTITIES = ("policy_target_rad", "applied_target_rad", "actual_rad", "torque_Nm")
MEASUREMENTS = (
    "base_x_m", "base_y_m", "base_z_m", "base_roll_rad", "base_pitch_rad", "base_yaw_rad",
    "base_vx_body_m_s", "base_vy_body_m_s", "base_vz_body_m_s",
    "base_roll_rate_body_rad_s", "base_pitch_rate_body_rad_s", "base_yaw_rate_body_rad_s",
    *(f"{joint}_{quantity}" for joint in LEG_JOINTS for quantity in JOINT_QUANTITIES),
    *(f"{leg}_wheel_fz_N" for leg in LEGS),
)


def _state_digest(env, actions):
    """Hash exposed integration state, actor inputs and command/action history before stepping."""
    digest = hashlib.sha256()
    fields = (
        "root_states", "dof_pos", "dof_vel", "rigid_body_states", "contact_forces",
        "torques", "dof_acc", "physics_dof_vel", "wheel_contact_history", "commands",
        "obs_buf", "current_obs", "actions", "last_actions", "last_last_actions",
        "joint_pos_target", "last_joint_pos_target", "last_last_joint_pos_target",
        "last_dof_vel", "last_root_vel", "episode_length_buf",
    )
    values = [(name, getattr(env, name)) for name in fields]
    values.extend((("observation_history", env.observation_history.buffer),
                   ("history_initialized", env.observation_history.initialized),
                   ("raw_action", actions)))
    for name, tensor in values:
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(f"{name}:{array.shape}:{array.dtype}\n".encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


class ProbeTrace:
    """Times start at control step zero. Measurements are written before possible Gym resets."""

    def __init__(self, env, terrain, directory):
        if env.num_envs != 1:
            raise ValueError("Each paired-trial trace requires exactly one simulated robot")
        self.env = env
        self.terrain = terrain
        self.directory = Path(directory)
        self.joint_ids = [env.dof_names.index(name + "_joint") for name in LEG_JOINTS]
        names = list(env.wheel_geometry["wheel_names"])
        self.wheel_ids = env.measurement_wheel_indices[[names.index(f"{leg}_foot") for leg in LEGS]]
        self.action_names = [name.rsplit("_joint", 1)[0] for name in env.dof_names]
        self.dt = float(env.dt)
        self.decimation = int(env.cfg.control.decimation)
        self._control_header_written = False
        self._step = None
        self.files = ExitStack()

    def __enter__(self):
        self.directory.mkdir(exist_ok=True, parents=True)
        try:
            control = self.files.enter_context((self.directory / "control.csv").open("x", newline="", encoding="utf-8"))
            physics = self.files.enter_context((self.directory / "physics.csv").open("x", newline="", encoding="utf-8"))
            self.control = csv.writer(control)
            self.physics = csv.writer(physics)
            self.physics.writerow(("terrain", "step", "substep", "t_start_s", "t_end_s", *FLAGS, *MEASUREMENTS))
        except BaseException:
            self.files.close()
            raise
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.files.close()

    def begin_step(self, step, actions, student, actor, pulse_window, active, stable_start, all_wheels_on_top_start):
        if self._step is not None:
            raise RuntimeError("Previous control interval has incomplete physics samples")
        self._step = step
        self._next_substep = 0
        self._flags = tuple(int(bool(flag)) for flag in (active, pulse_window, stable_start, all_wheels_on_top_start))
        if not self._control_header_written:
            self.control.writerow((
                "terrain", "step", "t_start_s", "t_end_s", *FLAGS, *MEASUREMENTS, "start_state_sha256",
                "command_vx_body_m_s", "command_vy_body_m_s", "command_yaw_rate_rad_s",
                *(f"{name}_actor_raw_action" for name in self.action_names),
                *(f"student_expert_{i:02d}_weight" for i in range(student.shape[1])),
                *(f"actor_expert_{i:02d}_weight" for i in range(actor.shape[1])),
            ))
            self._control_header_written = True
        self._inputs = (_state_digest(self.env, actions), *self.env.commands[0, :3].tolist(),
                        *actions[0].tolist(), *student[0].tolist(), *actor[0].tolist())

    def sample_substep(self, env, substep):
        if self._step is None or substep != self._next_substep:
            raise RuntimeError("Physics sample does not belong to the expected control interval")
        root = env.root_states[:1]
        quat = root[:, 3:7]
        x, y, z, w = quat[0].tolist()  # Isaac Gym stores xyzw.
        roll = math.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y))
        pitch = math.asin(max(-1., min(1., 2 * (w*y - z*x))))
        yaw = math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        linear = quat_rotate_inverse(quat, root[:, 7:10])[0].tolist()
        angular = quat_rotate_inverse(quat, root[:, 10:13])[0].tolist()

        applied = env.joint_pos_target[0, self.joint_ids].tolist()
        policy = applied.copy()
        policy[LEG_JOINTS.index("FR_thigh")] = float(env.fr_thigh_policy_target[0])
        joints = zip(policy, applied, env.dof_pos[0, self.joint_ids].tolist(),
                     env.torques[0, self.joint_ids].tolist())
        measurements = (*root[0, :3].tolist(), roll, pitch, yaw, *linear, *angular,
                        *(value for joint in joints for value in joint),
                        *env.contact_forces[0, self.wheel_ids, 2].tolist())
        start = self._step * self.dt
        h = self.dt / self.decimation
        self.physics.writerow((self.terrain, self._step, substep, start + substep*h, start + (substep+1)*h,
                               *self._flags, *measurements))
        self._next_substep += 1
        if self._next_substep == self.decimation:
            self.control.writerow((self.terrain, self._step, start, (self._step+1)*self.dt,
                                   *self._flags, *measurements, *self._inputs))
            self._step = None
