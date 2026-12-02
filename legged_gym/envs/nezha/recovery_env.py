"""Independent fall-and-recover episodes on a plane, using the G7 controller."""

import math

import torch
from isaacgym import gymtorch

from legged_gym.envs.nezha.nezha_moe_cts_env import NezhaMoECTSEnv
from legged_gym.envs.nezha.recovery_rewards import RecoveryRewardsMixin


class NezhaRecoveryEnv(RecoveryRewardsMixin, NezhaMoECTSEnv):
    def _parse_cfg(self, cfg):
        super()._parse_cfg(cfg)
        if cfg.terrain.mesh_type != "plane":
            raise ValueError("The recovery task requires a plane")
        # Use the configured timebase: Gym exposes sim_params.dt as a C float.
        self.dt = cfg.control.decimation * cfg.sim.dt
        self.max_episode_length = round(self.max_episode_length_s / self.dt)
        if not 0 < cfg.recovery.passive_steps < self.max_episode_length:
            raise ValueError("The passive fall must end within the recovery episode")
        if not 0 < cfg.recovery.hold_steps <= self.max_episode_length - cfg.recovery.passive_steps:
            raise ValueError("The stability hold must fit in the active recovery window")

    def _init_buffers(self):
        super()._init_buffers()
        # Use the loaded asset's handles; the URDF also contains fixed links.
        names = ["trunk"] + [f"{leg}_{part}" for part in ("thigh", "calf")
                             for leg in ("FL", "FR", "RL", "RR")]
        indices = [self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)
                   for name in names]
        missing = [name for name, index in zip(names, indices) if index < 0]
        if missing or len(set(indices)) != len(names):
            raise ValueError(f"Recovery requires distinct trunk, thigh and calf bodies: {missing}")
        self.recovery_body_indices = torch.tensor(indices, device=self.device)
        self.recovery_group = torch.full_like(self.episode_length_buf, -1)
        self.recovery_stable_steps = torch.zeros_like(self.episode_length_buf)

    def reset(self):
        # Supply a fresh history at t=0. BaseTask.reset advances the simulator.
        self.extras.pop("recovery_outcomes", None)
        self.time_out_buf.zero_()
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        self.compute_observations()
        return self.obs_buf, self.privileged_obs_buf

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        self.recovery_group[env_ids] = -1
        self.recovery_stable_steps[env_ids] = 0

    def _resample_commands(self, env_ids):
        self.commands[env_ids] = 0.0

    def _reset_dofs(self, env_ids):
        pose = self.default_dof_pos.expand(len(env_ids), -1).clone()
        legs = self.LEG_JOINT_IDS
        limits = self.dof_pos_limits[legs]
        noise = self.cfg.recovery.leg_angle_noise
        jitter = pose.new_empty((len(env_ids), len(legs))).uniform_(-noise, noise)
        pose[:, legs] = (pose[:, legs] + jitter).clamp(min=limits[:, 0], max=limits[:, 1])
        self.dof_pos[env_ids] = pose
        self.dof_vel[env_ids] = 0.0
        indices = env_ids.to(torch.int32)
        self.gym.set_dof_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.dof_state), gymtorch.unwrap_tensor(indices), len(indices))

    def _release_quaternions(self, count):
        pose = self.cfg.recovery.initial_pose
        if pose == "random":
            # A normalized isotropic 4-D Gaussian is uniform on S³ and hence SO(3).
            samples = self.root_states.new_empty((count, 4)).normal_()
            return torch.nn.functional.normalize(samples, dim=-1)
        half = math.sqrt(0.5)
        # Gym uses xyzw; a negative roll turns the left side (+Y) down.
        rotations = {"left": (-half, 0., 0., half), "right": (half, 0., 0., half),
                     "back": (1., 0., 0., 0.), "prone": (0., 0., 0., 1.)}
        if pose not in rotations:
            raise ValueError(f"Unknown recovery release posture: {pose}")
        return self.root_states.new_tensor(rotations[pose]).expand(count, -1)

    def _reset_root_states(self, env_ids):
        self.root_states[env_ids, :3] = self.env_origins[env_ids]
        self.root_states[env_ids, 2] += self.cfg.recovery.drop_height
        self.root_states[env_ids, 3:7] = self._release_quaternions(len(env_ids))
        self.root_states[env_ids, 7:13] = 0.0
        indices = env_ids.to(torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.root_states), gymtorch.unwrap_tensor(indices), len(indices))

    def step(self, actions):
        passive = self.episode_length_buf < self.cfg.recovery.passive_steps
        # Last-action observations must agree with the unactuated release.
        return super().step(actions.to(self.device).masked_fill(passive[:, None], 0.0))

    def _compute_torques(self, actions):
        torques = super()._compute_torques(actions)
        # Even zero policy output normally applies PD torques towards standing.
        # Mask the final effort on every physics substep, including wheel damping.
        passive = self.episode_length_buf < self.cfg.recovery.passive_steps
        return torques.masked_fill_(passive[:, None], 0.0)

    def _settled_groups(self, env_ids):
        """-1 unqualified, 0 left, 1 right, 2 back, 3 belly/fore-aft collapse."""
        cfg = self.cfg.recovery
        gravity = self.projected_gravity[env_ids]
        gx, gy, gz = gravity.unbind(dim=1)
        vertical_force = self.contact_forces[env_ids, :, 2]
        supported = vertical_force.sum(dim=1) > cfg.contact_force
        body_supported = (vertical_force[:, self.recovery_body_indices] > cfg.contact_force).any(dim=1)
        tilted = -gz <= math.cos(math.radians(cfg.fallen_tilt_deg))
        collapsed = (self.base_height[env_ids] <= cfg.prone_height) & body_supported
        fallen = supported & (tilted | collapsed)
        back = gz >= torch.maximum(gx.abs(), gy.abs())
        side = (gy.abs() >= gx.abs()) & (gy.abs() > gz.abs())
        group = torch.full_like(env_ids, 3)
        group[side] = (gy[side] < 0).long()
        group[back] = 2
        return group.masked_fill_(~fallen, -1)

    def check_termination(self):
        # The final passive endpoint is the initial condition for the controller.
        # A robot already standing at this point cannot earn a recovery success.
        handover = self.cfg.recovery.passive_steps
        starts = (self.episode_length_buf == handover).nonzero(as_tuple=False).flatten()
        if starts.numel():
            self.recovery_group[starts] = self._settled_groups(starts)
        eligible = (self.episode_length_buf > handover) & (self.recovery_group >= 0)
        stable = eligible & self.recovery_stable()
        self.recovery_stable_steps.add_(1).masked_fill_(~stable, 0)

        self.time_out_buf.copy_(self.episode_length_buf >= self.max_episode_length)
        self.reset_buf.copy_(self.time_out_buf)
        self.extras.pop("episode", None)
        self.extras.pop("recovery_outcomes", None)
        finished = self.time_out_buf.nonzero(as_tuple=False).flatten()
        if finished.numel():
            # Require the last full second to be stable. A temporary hold followed
            # by another fall does not count. Report when the lasting hold qualified.
            hold = self.cfg.recovery.hold_steps
            stable_steps = self.recovery_stable_steps[finished]
            success = stable_steps >= hold
            times = (self.episode_length_buf[finished] - handover - stable_steps + hold) * self.dt
            self.extras["recovery_outcomes"] = {
                "env_ids": finished, "group": self.recovery_group[finished],
                "success": success, "time_s": times.masked_fill(~success, math.nan),
            }
