"""Nezha robot dynamics, randomization and rewards shared by the CTS task."""

import numpy as np
import torch

from isaacgym import gymapi, gymtorch
from isaacgym.torch_utils import (
    quat_apply,
    quat_from_angle_axis,
    quat_rotate,
    quat_rotate_inverse,
    torch_rand_float,
)

from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.evaluation.presets import PATCH_HIGH_PLATFORM_HEIGHTS_M
from legged_gym.terrains.wf import PLATFORM_TYPES, terrain_level_count
from legged_gym.utils.math import wrap_to_pi
from rsl_rl.utils.wf_curriculum import WFCurriculum, configure_wf_timing, is_wf_profile


class NezhaRobot(LeggedRobot):
    """Nezha mixed leg-position and wheel-velocity control."""

    LEG_JOINT_IDS = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]
    grade_before_resampling = False
    clip_ordinary_reward_terms = True

    @property
    def _uses_dreamwaq_highplatform_rewards(self):
        return (getattr(self.cfg.rewards, "platform_reward_profile", None) in ("dreamwaq_highplatform", "dreamwaq_cts")
                and bool(self.platform_scales))

    @property
    def uses_shared_platform_rewards(self):
        return getattr(self.cfg.rewards, "platform_reward_profile", None) in ("shared_platform", "dreamwaq_cts")

    def _parse_cfg(self, cfg):
        super()._parse_cfg(cfg)
        configure_wf_timing(self)
        cfg.domain_rand.rand_interval = np.ceil(
            cfg.domain_rand.rand_interval_s / self.dt
        )

    def _get_env_origins(self):
        super()._get_env_origins()
        terrain_cfg = self.cfg.terrain
        if not terrain_cfg.curriculum or not getattr(self.cfg.rewards, "platform_scales", None):
            return
        columns = getattr(getattr(self, "terrain", None), "column_types", [])
        if self.num_envs < terrain_cfg.num_cols:
            self._include_platform_columns(columns)
        if getattr(terrain_cfg, "ordinary_max_level", None) is not None:
            counts = torch.tensor([terrain_level_count(terrain_cfg, kind) for kind in columns],
                                  device=self.device, dtype=torch.long)
            self.terrain_level_counts = counts[self.terrain_types]
            if terrain_cfg.max_init_terrain_level > 0:
                # Redraw only out-of-range starts so the allowed levels remain equiprobable.
                outside = self.terrain_levels >= self.terrain_level_counts
                count = self.terrain_level_counts[outside]
                self.terrain_levels[outside] = (torch.rand_like(count, dtype=torch.float32) * count).long()
        self.env_origins.copy_(self.terrain_origins[self.terrain_levels, self.terrain_types])

    def _include_platform_columns(self, columns):
        # A small G12 batch samples only some map columns. Include a climb
        # alongside ordinary terrain, and both shapes when at least 3 slots fit.
        if not all(kind in columns for kind in PLATFORM_TYPES):
            return
        selected = self.terrain_types.tolist()
        for kind in PLATFORM_TYPES:
            if any(columns[col] == kind for col in selected):
                continue
            ordinary = [i for i, col in enumerate(selected) if columns[col] not in PLATFORM_TYPES]
            if len(ordinary) < 2:
                break
            target = columns.index(kind)
            nearest = min(ordinary, key=lambda i: abs(selected[i] - target))
            selected[nearest] = target
        self.terrain_types.copy_(torch.as_tensor(selected, device=self.device))

    def _init_buffers(self):
        super()._init_buffers()
        self.fail_buf = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.envs_steps_buf = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.joint_pos_target = torch.zeros_like(self.dof_pos)
        self.last_joint_pos_target = torch.zeros_like(self.dof_pos)
        self.last_last_joint_pos_target = torch.zeros_like(self.dof_pos)
        self.dof_acc = torch.zeros_like(self.dof_vel)
        self.base_height = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device
        )
        self.rigid_body_external_forces = torch.zeros(
            self.num_envs,
            self.num_bodies,
            3,
            dtype=torch.float,
            device=self.device,
        )
        self.rigid_body_external_torques = torch.zeros_like(
            self.rigid_body_external_forces
        )
        wheel_names = list(self.cfg.asset.feet_names)
        indices = [self.gym.find_actor_rigid_body_handle(
            self.envs[0], self.actor_handles[0], name
        ) for name in wheel_names]
        if any(index < 0 for index in indices) or len(set(indices)) != len(indices):
            raise ValueError("Nezha wheel contact bodies must be distinct valid rigid bodies")
        self.wheel_body_indices = torch.tensor(indices, dtype=torch.long, device=self.device)
        self.num_wheels = len(wheel_names)
        self.platform_scales = {
            name: scale * self.dt
            for name, scale in getattr(self.cfg.rewards, "platform_scales", {}).items()
            if scale != 0.0
        }
        self.high_platform_mask = None
        tile_types = getattr(getattr(self, "terrain", None), "tile_types", None)
        self.block_tiles = None
        if tile_types is not None and np.any(tile_types == "platform_block"):
            self.block_tiles = torch.as_tensor(tile_types == "platform_block", device=self.device)
        if self.platform_scales:
            self._init_platform_terrain_mask()
        if self.platform_scales and not self._uses_dreamwaq_highplatform_rewards:
            self.trunk_body_index = self.gym.find_actor_rigid_body_handle(
                self.envs[0], self.actor_handles[0], "trunk"
            )
            if self.trunk_body_index < 0:
                raise ValueError("Platform collision penalties require the Nezha trunk body")
        if "collision_hip" in self.platform_scales:
            self.platform_hip_indices = self._leg_body_indices("hip")
        if "collision_thigh" in self.platform_scales:
            self.platform_thigh_indices = self._leg_body_indices("thigh")
        if "collision_calf" in self.platform_scales:
            self.platform_calf_indices = self._leg_body_indices("calf")
        self.wf_curriculum = (
            WFCurriculum(self)
            if is_wf_profile(self.cfg)
            else None
        )

    def _leg_body_indices(self, part):
        names = [f"{leg}_{part}" for leg in ("FL", "FR", "RL", "RR")]
        indices = [self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)
                   for name in names]
        if min(indices) < 0 or len(set(indices)) != len(names):
            raise ValueError(f"Expected four distinct Nezha {part} bodies: {dict(zip(names, indices))}")
        return torch.tensor(indices, dtype=torch.long, device=self.device)

    def _init_platform_terrain_mask(self):
        self.high_platform_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        terrain = getattr(self, "terrain", None)
        # The WF generator records the actual type of each random or curriculum
        # tile. The fixed evaluation generator instead stores one type per column.
        names = getattr(terrain, "tile_types", None)
        if names is None:
            columns = getattr(terrain, "column_types", getattr(terrain, "type_names", None))
            if columns is None:  # Plane or custom terrain without task annotations.
                self.platform_tiles = None
                return
            names = np.broadcast_to(columns, (self.cfg.terrain.num_rows, len(columns)))
        self.platform_tiles = torch.as_tensor(
            np.isin(names, (*PLATFORM_TYPES, "high_platform", *PATCH_HIGH_PLATFORM_HEIGHTS_M)), device=self.device
        )
        self.high_platform_mask.copy_(self.platform_tiles[self.terrain_levels, self.terrain_types])

    def _prepare_reward_function(self):
        if self.uses_shared_platform_rewards:
            # The base class registers these terms and converts their coefficients to step units.
            self.reward_scales = self.cfg.rewards.platform_scales.copy()
        super()._prepare_reward_function()
        self._register_extra_terms(self.platform_scales)
        if self.platform_scales and not self._uses_dreamwaq_highplatform_rewards:
            self.episode_sums["platform_positive_clip"] = torch.zeros_like(self.rew_buf)
        if self.wf_curriculum is not None:
            self.wf_curriculum.update_reward_curriculum()

    def _register_extra_terms(self, scales):
        # A stateful reward (e.g. wheel contact history) must run only once per step.
        for name in scales:
            if name not in self.episode_sums:
                self.episode_sums[name] = torch.zeros_like(self.rew_buf)
                if name != "termination":
                    self.reward_names.append(name)
                    self.reward_functions.append(getattr(self, "_reward_" + name))

    def _nonplatform_scale(self, name):
        return self.reward_scales.get(name, 0.0)

    def check_termination(self):
        fail = torch.any(
            torch.norm(
                self.contact_forces[:, self.termination_contact_indices, :],
                dim=-1,
            )
            > 1.0,
            dim=1,
        )
        failed = self._delayed_fall(fail)
        self.time_out_buf.copy_(
            self.episode_length_buf >= self.max_episode_length
            if self.wf_curriculum is not None
            else self.episode_length_buf > self.max_episode_length
        )
        if self.platform_scales and self.wf_curriculum is not None and self.cfg.terrain.curriculum:
            # The episode label belongs to its spawn tile. Truncate at its
            # boundary; a simultaneous fall is a failure.
            # A raised platform's spawn is on the approach, off the tile center.
            length, width = self.cfg.terrain.terrain_length, self.cfg.terrain.terrain_width
            center_x = (self.terrain_levels + 0.5) * length
            center_y = (self.terrain_types + 0.5) * width
            offset_x = (self.root_states[:, 0] - center_x).abs()
            offset_y = (self.root_states[:, 1] - center_y).abs()
            if self._uses_dreamwaq_terrain_curriculum:
                # A centered robot going straight must get to cross the strict half-length threshold.
                reached_edge = (offset_x > 0.5 * length) | (offset_y > 0.5 * width)
            else:
                reached_edge = (offset_x >= 0.5 * length - 0.2) | (offset_y >= 0.5 * width - 0.2)
            self.time_out_buf |= reached_edge
            self.time_out_buf &= ~failed
        self.reset_buf.copy_(failed | self.time_out_buf)

    def _delayed_fall(self, contact_failure):
        # Preserve the snapshot's double increment for contact failures.
        self.fail_buf += contact_failure
        unstable = contact_failure | (self.projected_gravity[:, 2] > -0.5)
        self.fail_buf *= unstable
        self.fail_buf += unstable
        return self.fail_buf > self.cfg.env.fail_to_terminal_time_s / self.dt

    def compute_reward(self):
        self.rew_buf[:] = 0.0
        clip = self.cfg.rewards.clip_single_reward * self.dt
        shared = self.uses_shared_platform_rewards
        for name, reward_function in zip(
            self.reward_names, self.reward_functions
        ):
            raw = reward_function()
            reward = raw * self._nonplatform_scale(name)
            if not shared:
                if self.clip_ordinary_reward_terms:
                    reward = torch.clip(reward, -clip, clip)
                if self.platform_scales:
                    platform_reward = raw * self.platform_scales[name] if name in self.platform_scales else 0.0
                    reward = torch.where(self.high_platform_mask, platform_reward, reward)
            self.rew_buf += reward
            self.episode_sums[name] += reward
        if self.platform_scales and not self._uses_dreamwaq_highplatform_rewards:
            adjustment = (-self.rew_buf).clamp_min(0.0)
            if not shared:
                adjustment = torch.where(self.high_platform_mask, adjustment, 0.0)
            self.episode_sums["platform_positive_clip"] += adjustment
            self.rew_buf += adjustment
        if self.cfg.rewards.only_positive_rewards:
            clipped = self.rew_buf.clamp_min(0.0)
            if self._uses_dreamwaq_highplatform_rewards:
                clipped = torch.where(self.high_platform_mask, self.rew_buf, clipped)
            self.rew_buf[:] = clipped
        if "termination" in self.episode_sums:
            rate = self._nonplatform_scale("termination")
            if self.platform_scales and not shared:
                rate = torch.where(self.high_platform_mask, self.platform_scales.get("termination", 0.0), rate)
            reward = self._reward_termination() * rate
            self.rew_buf += reward
            self.episode_sums["termination"] += reward

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return

        resample_after_grading = self.wf_curriculum is None and (
            self._uses_dreamwaq_terrain_curriculum or self.grade_before_resampling)
        if self.wf_curriculum is None and not resample_after_grading:
            self._resample_commands(env_ids)
        if self.cfg.terrain.curriculum:
            self._update_terrain_curriculum(env_ids)
        if self.wf_curriculum is not None:
            self.wf_curriculum.update_reward_curriculum()
        if self.cfg.commands.curriculum and (
            self.wf_curriculum is None or self.wf_curriculum.uses_reward_command_curriculum
        ) and (
            self.common_step_counter % self.max_episode_length == 0
        ):
            self.update_command_curriculum(env_ids)

        if getattr(self, "platform_tiles", None) is not None:
            self.high_platform_mask[env_ids] = self.platform_tiles[
                self.terrain_levels[env_ids], self.terrain_types[env_ids]
            ]
        self._randomize_dof_props(env_ids)
        self._refresh_actor_dof_props(env_ids)
        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)

        self.last_last_actions[env_ids] = 0.0
        self.actions[env_ids] = 0.0
        self.last_actions[env_ids] = 0.0
        self.last_joint_pos_target[env_ids] = 0.0
        self.last_last_joint_pos_target[env_ids] = 0.0
        self.last_dof_vel[env_ids] = 0.0
        self.feet_air_time[env_ids] = 0.0
        if self.wf_curriculum is not None:
            # Isaac Lab resets CommandManager before the episode clock. The
            # first sample therefore still sees the completed episode length.
            self.wf_curriculum.reset(env_ids)
        elif resample_after_grading:
            # Grade the completed episode before sampling its replacement command.
            self._resample_commands(env_ids)
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 1
        self.fail_buf[env_ids] = 0
        self.envs_steps_buf[env_ids] = 0

        self.extras["episode"] = {}
        duration = self._reward_log_duration(env_ids)
        for key in self.episode_sums:
            self.extras["episode"]["rew_" + key] = (self.episode_sums[key][env_ids] / duration).mean()
            self.episode_sums[key][env_ids] = 0.0
        if self.cfg.terrain.mesh_type == "trimesh":
            self.extras["episode"]["terrain_level"] = torch.mean(
                self.terrain_levels.float()
            )
        if self.cfg.commands.curriculum:
            self.extras["episode"]["max_command_x"] = self.command_ranges[
                "lin_vel_x"
            ][1]
            self.extras["episode"]["max_command_yaw"] = self.command_ranges[
                "ang_vel_yaw"
            ][1]
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf

        self.obs_buf[env_ids] = 0.0
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf[env_ids] = 0.0

    def _reward_log_duration(self, env_ids):
        return self.max_episode_length_s

    def _reset_dofs(self, env_ids):
        self.dof_pos[env_ids] = self.default_dof_pos
        self.dof_vel[env_ids] = 0.0
        if self.cfg.init_state.rand_init_dof:
            self.dof_pos[env_ids] += torch_rand_float(
                -self.cfg.init_state.rand_init_dof_range,
                self.cfg.init_state.rand_init_dof_range,
                (len(env_ids), self.num_dof),
                device=self.device,
            )
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.dof_state),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )

    def _reset_root_states(self, env_ids):
        self.root_states[env_ids] = self.base_init_state
        self.root_states[env_ids, :3] += self.env_origins[env_ids]
        self._apply_spawn_jitter(env_ids)
        self.root_states[env_ids, 7:13] = torch_rand_float(
            -0.5, 0.5, (len(env_ids), 6), device=self.device
        )
        initial_yaws = self._sample_spawn_yaws(env_ids)
        yaw_axis = torch.tensor([0.0, 0.0, 1.0], device=self.device)
        self.root_states[env_ids, 3:7] = quat_from_angle_axis(
            initial_yaws, yaw_axis
        )[:, 0, :]
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.root_states),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )

    def _apply_spawn_jitter(self, env_ids):
        if self.custom_origins:
            xy_range = (
                self.cfg.terrain.spawn_xy_range
                if self.wf_curriculum is not None else 1.0
            )
            self.root_states[env_ids, :2] += torch_rand_float(
                -xy_range, xy_range, (len(env_ids), 2), device=self.device
            )
        if self.wf_curriculum is not None:
            self.root_states[env_ids, 2] += torch_rand_float(
                *self.cfg.terrain.spawn_z_range,
                (len(env_ids), 1), device=self.device,
            ).squeeze(1)

    def _sample_spawn_yaws(self, env_ids):
        yaws = torch_rand_float(
            -self.cfg.terrain.yaw_init_range,
            self.cfg.terrain.yaw_init_range,
            (len(env_ids), 1),
            device=self.device,
        )
        if self.block_tiles is not None:
            on_block = self.block_tiles[self.terrain_levels[env_ids], self.terrain_types[env_ids]]
            yaws.masked_fill_(on_block[:, None], 0.0)  # approach the near face along +X
        return yaws

    def _resample_commands(self, env_ids):
        if self.wf_curriculum is not None:
            self.wf_curriculum.resample(env_ids)
            return
        self.commands[env_ids, 0] = torch_rand_float(
            self.command_ranges["lin_vel_x"][0],
            self.command_ranges["lin_vel_x"][1],
            (len(env_ids), 1),
            device=self.device,
        ).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(
            self.command_ranges["lin_vel_y"][0],
            self.command_ranges["lin_vel_y"][1],
            (len(env_ids), 1),
            device=self.device,
        ).squeeze(1)
        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = torch_rand_float(
                self.command_ranges["heading"][0],
                self.command_ranges["heading"][1],
                (len(env_ids), 1),
                device=self.device,
            ).squeeze(1)
        else:
            self.commands[env_ids, 2] = torch_rand_float(
                self.command_ranges["ang_vel_yaw"][0],
                self.command_ranges["ang_vel_yaw"][1],
                (len(env_ids), 1),
                device=self.device,
            ).squeeze(1)
        self._filter_sampled_commands(env_ids)

    def _filter_sampled_commands(self, env_ids):
        self.commands[env_ids, :2] *= (
            torch.norm(self.commands[env_ids, :2], dim=1) > 0.2
        ).unsqueeze(1)

    @property
    def _uses_dreamwaq_terrain_curriculum(self):
        return getattr(self.cfg.terrain, "curriculum_rule", None) == "dreamwaq"

    def _terrain_move_masks(self, env_ids):
        if self._uses_dreamwaq_terrain_curriculum:
            move_up, move_down = super()._terrain_move_masks(env_ids)
            # Initializing or restoring the CTS runner can reset twice before a physics step.
            played = self.episode_length_buf[env_ids] > 0
            return move_up & played, move_down & played
        if self.wf_curriculum is not None:
            return self.wf_curriculum.terrain_move_masks(env_ids)
        distance = torch.norm(self.root_states[env_ids, :2] - self.env_origins[env_ids, :2], dim=1)
        move_up = distance > self.terrain.env_length / 2
        move_down = (
            self.episode_sums["tracking_lin_vel"][env_ids] / self.max_episode_length_s
            < (self.reward_scales["tracking_lin_vel"] / self.dt) * 0.5
        ) & ~move_up
        return move_up, move_down

    def update_command_curriculum(self, env_ids):
        if getattr(self, "high_platform_mask", None) is not None:
            # The completed episode's mask is still current here. Only
            # ordinary episodes track both XY and yaw for the global gates.
            env_ids = env_ids[~self.high_platform_mask[env_ids]]
            if len(env_ids) == 0:
                return
        if self.wf_curriculum is not None:
            if self.wf_curriculum.uses_reward_command_curriculum:
                self.wf_curriculum.update_reward_command_ranges(env_ids)
            else:
                self.wf_curriculum.update_command_ranges()
            return
        if (
            torch.mean(self.episode_sums["tracking_lin_vel"][env_ids])
            / self.max_episode_length
            > 0.8 * self.reward_scales["tracking_lin_vel"]
        ):
            self.command_ranges["lin_vel_x"][0] = np.clip(
                self.command_ranges["lin_vel_x"][0] - 0.2,
                -self.cfg.commands.max_curriculum,
                0.0,
            )
            self.command_ranges["lin_vel_x"][1] = np.clip(
                self.command_ranges["lin_vel_x"][1] + 0.2,
                0.0,
                self.cfg.commands.max_curriculum,
            )
        if (
            torch.mean(self.episode_sums["tracking_ang_vel"][env_ids])
            / self.max_episode_length
            > 0.8 * self.reward_scales["tracking_ang_vel"]
        ):
            self.command_ranges["ang_vel_yaw"][0] = np.clip(
                self.command_ranges["ang_vel_yaw"][0] - 0.1,
                -self.cfg.commands.max_curriculum_yaw,
                0.0,
            )
            self.command_ranges["ang_vel_yaw"][1] = np.clip(
                self.command_ranges["ang_vel_yaw"][1] + 0.1,
                0.0,
                self.cfg.commands.max_curriculum_yaw,
            )

    def _post_physics_step_callback(self):
        if self.wf_curriculum is None:
            env_ids = (
                self.episode_length_buf
                % int(self.cfg.commands.resampling_time / self.dt)
                == 0
            ).nonzero(as_tuple=False).flatten()
            self._resample_commands(env_ids)
        else:
            self.wf_curriculum.resample_platform_commands_if_due()
        if self.cfg.commands.heading_command:
            forward = quat_apply(self.base_quat, self.forward_vec)
            heading = torch.atan2(forward[:, 1], forward[:, 0])
            self.commands[:, 2] = torch.clip(
                0.5 * (self.commands[:, 3] - heading), -1.0, 1.0
            )
        self._update_platform_heading_command()
        if self.cfg.terrain.measure_heights:
            self.measured_heights = self._get_heights()
        if self.cfg.domain_rand.push_robots:
            self._push_robots()
        randomize_ids = (
            self.episode_length_buf % int(self.cfg.domain_rand.rand_interval)
            == 0
        ).nonzero(as_tuple=False).flatten()
        self._randomize_dof_props(randomize_ids)
        self.base_height = torch.mean(
            self.root_states[:, 2].unsqueeze(1) - self.measured_heights,
            dim=1,
        )

    def _update_wf_commands_after_reset(self):
        # Isaac Lab evaluates reward/terrain curriculum using the command and
        # metrics from the completed step, then advances command.compute.
        if self.wf_curriculum is not None:
            self.wf_curriculum.step()

    def _push_robots(self):
        env_ids = (
            self.envs_steps_buf
            % int(self.cfg.domain_rand.push_interval_s / self.cfg.sim.dt)
            == 0
        ).nonzero(as_tuple=False).flatten()
        if len(env_ids) == 0:
            return
        max_push_force = (
            self.robot_base_mass.mean().item()
            * self.cfg.domain_rand.max_push_vel_xy
            / self.sim_params.dt
        )
        self.rigid_body_external_forces[:] = 0.0
        random_forces = torch_rand_float(
            -max_push_force,
            max_push_force,
            (self.num_envs, 3),
            device=self.device,
        )
        self.rigid_body_external_forces[env_ids, 0, 0:3] = quat_rotate(
            self.base_quat[env_ids], random_forces[env_ids]
        )
        self.rigid_body_external_forces[env_ids, 0, 2] *= 0.5
        self.gym.apply_rigid_body_force_tensors(
            self.sim,
            gymtorch.unwrap_tensor(self.rigid_body_external_forces),
            gymtorch.unwrap_tensor(self.rigid_body_external_torques),
            gymapi.ENV_SPACE,
        )

    def _process_dof_props(self, props, env_id):
        if env_id == 0:
            self.dof_pos_limits = torch.zeros(
                self.num_dof, 2, dtype=torch.float, device=self.device
            )
            self.dof_vel_limits = torch.zeros(
                self.num_dof, dtype=torch.float, device=self.device
            )
            self.torque_limits = torch.zeros(
                self.num_dof, dtype=torch.float, device=self.device
            )
            low, high = self.cfg.domain_rand.joint_friction_range
            self.joint_friction_coeffs = torch_rand_float(
                low, high, (self.num_envs, 1), device=self.device
            )
            for index in range(len(props)):
                self.dof_pos_limits[index, 0] = props["lower"][index].item()
                self.dof_pos_limits[index, 1] = props["upper"][index].item()
                self.dof_vel_limits[index] = props["velocity"][index].item()
                self.torque_limits[index] = props["effort"][index].item()
                midpoint = torch.mean(self.dof_pos_limits[index])
                width = (
                    self.dof_pos_limits[index, 1]
                    - self.dof_pos_limits[index, 0]
                )
                self.dof_pos_limits[index, 0] = midpoint - (
                    0.5 * width * self.cfg.rewards.soft_dof_pos_limit
                )
                self.dof_pos_limits[index, 1] = midpoint + (
                    0.5 * width * self.cfg.rewards.soft_dof_pos_limit
                )
        for index in range(len(props)):
            props["friction"][index] = (
                self.cfg.domain_rand.default_joint_friction[index]
                * self.joint_friction_coeffs[env_id, 0].item()
            )
            props["damping"][index] = self.cfg.domain_rand.default_joint_damping[
                index
            ]
            props["armature"][index] = self.cfg.domain_rand.default_joint_armature[
                index
            ]
        return props

    def _randomize_dof_props(self, env_ids):
        if len(env_ids) == 0 or not self.cfg.domain_rand.randomize_joint_friction:
            return
        low, high = self.cfg.domain_rand.joint_friction_range
        self.joint_friction_coeffs[env_ids] = torch_rand_float(
            low, high, (len(env_ids), 1), device=self.device
        )

    def _refresh_actor_dof_props(self, env_ids):
        if not self.cfg.domain_rand.randomize_joint_friction:
            return
        for env_id_tensor in env_ids:
            env_id = int(env_id_tensor.item())
            props = self.gym.get_actor_dof_properties(
                self.envs[env_id], self.actor_handles[env_id]
            )
            for index in range(self.num_dof):
                props["friction"][index] = (
                    self.cfg.domain_rand.default_joint_friction[index]
                    * self.joint_friction_coeffs[env_id, 0].item()
                )
            self.gym.set_actor_dof_properties(
                self.envs[env_id], self.actor_handles[env_id], props
            )

    def _process_rigid_body_props(self, props, env_id):
        # Add displacement to the URDF COM, as in wheel_gym_CQ.
        if self.cfg.domain_rand.randomize_payload_mass:
            props[0].mass += self.payload[env_id, 0].item()
        if self.cfg.domain_rand.randomize_com_displacement:
            props[0].com = gymapi.Vec3(
                props[0].com.x + self.com_displacement[env_id, 0].item(),
                props[0].com.y + self.com_displacement[env_id, 1].item(),
                props[0].com.z + self.com_displacement[env_id, 2].item(),
            )
        if not hasattr(self, "robot_base_mass"):
            self.robot_base_mass = torch.zeros(
                self.num_envs, 1, dtype=torch.float32, device=self.device
            )
            self.robot_base_com = torch.zeros(
                self.num_envs, 3, dtype=torch.float32, device=self.device
            )
        self.robot_base_mass[env_id, 0] = props[0].mass
        self.robot_base_com[env_id] = torch.tensor(
            [props[0].com.x, props[0].com.y, props[0].com.z],
            dtype=torch.float32,
            device=self.device,
        )
        return props

    def _compute_torques(self, actions):
        dof_error = self.default_dof_pos - self.dof_pos
        dof_error[:, self.wheel_indices] = 0.0
        actions_scaled = actions * self.cfg.control.action_scale
        actions_scaled[:, self.wheel_indices] = 0.0
        self.joint_pos_target.copy_(self.default_dof_pos + actions_scaled)
        velocity_reference = torch.zeros_like(actions_scaled)
        wheel_velocity = actions * self.cfg.control.vel_scale
        velocity_reference[:, self.wheel_indices] = wheel_velocity[
            :, self.wheel_indices
        ]
        if self.cfg.control.control_type == "P":
            torques = self.p_gains * (actions_scaled + dof_error) + self.d_gains * (
                velocity_reference - self.dof_vel
            )
        elif self.cfg.control.control_type == "V":
            torques = self.p_gains * (
                actions_scaled - self.dof_vel
            ) - self.d_gains * (self.dof_vel - self.last_dof_vel) / self.sim_params.dt
        elif self.cfg.control.control_type == "T":
            torques = actions_scaled
        else:
            raise NameError(
                f"Unknown controller type: {self.cfg.control.control_type}"
            )

        # Keep legacy training behavior; fixed-protocol evaluation disables it.
        if getattr(self.cfg.domain_rand, "randomize_torque_scale", True):
            torque_scale = torch_rand_float(
                0.8,
                1.1,
                (self.num_envs, self.num_dof),
                device=self.device,
            )
            torques *= torque_scale
        if self.cfg.domain_rand.randomize_motor_strength:
            torques *= self.motor_strength_factors
        return torch.clip(torques, -self.torque_limits, self.torque_limits)

    def _reward_ang_vel_xz(self):
        return self.base_ang_vel[:, 0].square() + self.base_ang_vel[:, 2].square()

    def _reward_joint_acc_l1(self):
        return (self.dof_vel - self.last_dof_vel).abs().sum(dim=1) / self.dt

    def _platform_leg_posture(self, moving):
        leg_error = self.dof_pos[:, self.LEG_JOINT_IDS] - self.default_dof_pos[:, self.LEG_JOINT_IDS]
        moving_command = self.commands[:, :2].norm(dim=1) > self.cfg.rewards.platform_standing_speed_m_s
        return leg_error.square().sum(dim=1) * (moving_command if moving else ~moving_command)

    def _reward_moving_leg_posture(self):
        return self._platform_leg_posture(moving=True)

    def _reward_standing_leg_posture(self):
        return self._platform_leg_posture(moving=False)

    def _platform_heading_error(self):
        forward = quat_apply(self.root_states[:, 3:7], self.forward_vec)
        heading = torch.atan2(forward[:, 1], forward[:, 0])
        target = (self.commands[:, 3] if getattr(self.cfg.rewards, "platform_reward_profile", None) == "dreamwaq_cts"
                  else self.cfg.rewards.platform_heading_target)
        return wrap_to_pi(target - heading)

    def _update_platform_heading_command(self):
        # Fixed-command play and benchmark rollouts take an explicit body yaw rate.
        if not self.cfg.commands.curriculum or "highplatform_yaw" not in self.platform_scales:
            return
        if getattr(self.cfg.rewards, "platform_reward_profile", None) == "dreamwaq_cts":
            # M20 updates heading once before scoring, including on the reset step.
            return
        platform_commands = self.cfg.commands.wf_settings["terrain_max_command_ranges"]["high_platform"]
        # Older v2 checkpoints enabled heading feedback together with the yaw reward.
        if not platform_commands.get("heading_feedback", True):
            return
        rate = (0.5 * self._platform_heading_error()).clamp(-1.0, 1.0)
        self.commands[:, 2] = torch.where(self.high_platform_mask, rate, self.commands[:, 2])

    def _reward_highplatform_yaw(self):
        return self.high_platform_mask * self._platform_heading_error().square()

    def _reward_base_height(self):
        target = self.cfg.rewards.base_height_target
        platform_target = getattr(self.cfg.rewards, "platform_base_height_target", None)
        if platform_target is not None and self.high_platform_mask is not None:
            target = torch.where(self.high_platform_mask, platform_target, target)
        return (self.base_height - target).square()

    def _reward_collision(self):
        contacts = super()._reward_collision()
        if self.platform_scales and not self._uses_dreamwaq_highplatform_rewards:
            # The original M20 profile also counts trunk contact.
            trunk_contact = self.contact_forces[:, self.trunk_body_index].norm(dim=1) > 0.1
            if not self.uses_shared_platform_rewards:
                trunk_contact = self.high_platform_mask & trunk_contact
            contacts = contacts + trunk_contact
        return contacts

    def _reward_collision_trunk(self):
        return self._count_body_contacts(slice(self.trunk_body_index, self.trunk_body_index + 1))

    def _reward_collision_hip(self):
        return self._count_body_contacts(self.platform_hip_indices)

    def _reward_collision_thigh(self):
        return self._count_body_contacts(self.platform_thigh_indices)

    def _reward_collision_calf(self):
        return self._count_body_contacts(self.platform_calf_indices)

    def _reward_dof_vel(self):
        cost = self.dof_vel[:, self.LEG_JOINT_IDS].square().sum(dim=1)
        if self._uses_dreamwaq_highplatform_rewards:
            wheel_cost = (0.1 * self.dof_vel[:, self.wheel_indices]).square().sum(dim=1)
            cost = cost + (wheel_cost if self.uses_shared_platform_rewards else self.high_platform_mask * wheel_cost)
        return cost

    def _reward_dof_vel_limits(self):
        if not self._uses_dreamwaq_highplatform_rewards or self.uses_shared_platform_rewards:
            return super()._reward_dof_vel_limits()
        fraction = torch.where(self.high_platform_mask[:, None], 0.95, self.cfg.rewards.soft_dof_vel_limit)
        return (self.dof_vel.abs() - fraction * self.dof_vel_limits).clamp(0.0, 1.0).sum(dim=1)

    def _reward_run_still(self):
        if not self._uses_dreamwaq_highplatform_rewards:
            return super()._reward_run_still()
        leg_error = (self.dof_pos - self.default_dof_pos)[:, self.LEG_JOINT_IDS]
        cost = leg_error.norm(dim=1)
        if not self.uses_shared_platform_rewards:
            cost = torch.where(self.high_platform_mask, cost, leg_error.abs().sum(dim=1))
        return cost * (self.commands[:, :2].norm(dim=1) > 0.1)

    def _reward_dof_pos_limits(self):
        out_of_limits = -(
            self.dof_pos - self.dof_pos_limits[:, 0]
        ).clip(max=0.0)
        out_of_limits += (
            self.dof_pos - self.dof_pos_limits[:, 1]
        ).clip(min=0.0)
        out_of_limits[:, self.wheel_indices] = 0.0
        return torch.sum(out_of_limits, dim=1)

    def _reward_feet_stumble(self):
        return torch.any(
            torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2)
            > 5.0
            * torch.abs(self.contact_forces[:, self.feet_indices, 2]),
            dim=1,
        )

    def _reward_feet_air_time(self):
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        contact_filtered = torch.logical_or(contact, self.last_contacts)
        self.last_contacts.copy_(contact)
        first_contact = (self.feet_air_time > 0.0) * contact_filtered
        self.feet_air_time += self.dt
        reward = torch.sum(
            (self.feet_air_time - 0.6) * first_contact, dim=1
        )
        reward *= torch.norm(self.commands[:, :2], dim=1) > 0.1
        self.feet_air_time *= ~contact_filtered
        return reward

    def _reward_feet_contact_uniform(self):
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        contact_mean = torch.mean(contact.float(), dim=1)
        return torch.sum(
            torch.abs(contact.float() - contact_mean.unsqueeze(1)), dim=1
        )

    def _reward_smoothness(self):
        difference = torch.square(
            self.joint_pos_target
            - 2.0 * self.last_joint_pos_target
            + self.last_last_joint_pos_target
        )
        difference *= self.last_actions != 0.0
        difference *= self.last_last_actions != 0.0
        return torch.sum(difference, dim=1)

    def _reward_joint_power(self):
        return torch.sum(
            torch.abs(self.dof_vel) * torch.abs(self.torques), dim=1
        )

    def _reward_wheel_contact_vel_y(self):
        if self.num_wheels == 0:
            return torch.zeros(
                self.num_envs, dtype=torch.float, device=self.device
            )
        contact = self.contact_forces[:, self.wheel_body_indices, 2] > 1.0
        rigid_body_states = self.rigid_body_states.view(
            self.num_envs, self.num_bodies, 13
        )
        wheel_velocity_y = rigid_body_states[
            :, self.wheel_body_indices, 8
        ]
        penalty = torch.square(wheel_velocity_y) * contact.float()
        return torch.mean(penalty, dim=1)
