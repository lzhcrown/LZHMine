"""W1W2 mixed-terrain training for the Nezha CTS policy."""

import math

import torch
from isaacgym import gymtorch

from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.envs.nezha.nezha_moe_cts_env import NezhaMoECTSEnv
from legged_gym.envs.nezha.w1w2_rewards import W1W2Rewards
from legged_gym.terrains.w1w2_stair_course import StairCourse


class W1W2NezhaEnv(W1W2Rewards, NezhaMoECTSEnv):
    _maneuver_rewards = frozenset((
        "hip_action_smoothness", "thigh_calf_action_smoothness", "maneuver_tilt_high_freq",
        "turn_in_place_orientation", "maneuver_ang_vel_xy", "maneuver_step", "maneuver_orientation",
        "maneuver_foot_height", "maneuver_contact_timing",
    ))
    grade_before_resampling = True
    refresh_kinematics_after_callback = False
    _tilt_rate_state = None
    _reserved_velocity = None
    compute_reward = LeggedRobot.compute_reward
    update_command_curriculum = LeggedRobot.update_command_curriculum
    _push_robots = LeggedRobot._push_robots

    def _init_buffers(self):
        super()._init_buffers()
        self.stair_course = None
        if getattr(getattr(self, "terrain", None), "w1w2_stair_course", False):
            self.stair_course = StairCourse(self)
        self.commands[:, 4] = self.cfg.rewards.base_height_target

    def _prepare_reward_function(self):
        super()._prepare_reward_function()
        if "maneuver_tilt_high_freq" in self.reward_scales:
            cutoff = self.cfg.rewards.maneuver_tilt_cutoff_hz
            if not 0. < cutoff < 0.5 / self.dt:
                raise ValueError("maneuver_tilt_cutoff_hz must be positive and below half the control rate")
            # First-order high-pass, bilinear transform with the cutoff prewarped for the control period.
            k = math.tan(math.pi * cutoff * self.dt)
            self._tilt_rate_gain = 1. / (1. + k)
            self._tilt_rate_update = 2. * k
            self._tilt_rate_state = self.rew_buf.new_zeros((self.num_envs, 2))

    def _update_tilt_rate_filter(self):
        # Track all commands continuously. Rebase only the environments starting a new episode.
        rates = self.base_ang_vel[:, :2]
        first = self.envs_steps_buf <= self.cfg.control.decimation
        state = torch.where(first[:, None], rates, self._tilt_rate_state)
        self._tilt_rate_high_freq = (rates - state) * self._tilt_rate_gain
        self._tilt_rate_state.copy_(state + self._tilt_rate_update * self._tilt_rate_high_freq)

    def check_termination(self):
        # PPO rollouts use inference_mode; retain the buffers for later indexed resets.
        contact = self.contact_forces[:, self.termination_contact_indices].norm(dim=-1)
        self.time_out_buf.copy_(self.episode_length_buf > self.max_episode_length)
        self.reset_buf.copy_((contact > 1.).any(dim=1) | self.time_out_buf)

    def _resample_commands(self, ids):
        if not len(ids):
            return
        commands = self.commands
        size = len(ids)
        speeds = self.command_ranges
        commands[ids, 0] = commands.new_empty(size).uniform_(-1., 1.)
        commands[ids, 1] = commands.new_empty(size).uniform_(*speeds["lin_vel_y"])
        commands[ids, 2] = commands.new_empty(size).uniform_(*speeds["ang_vel_yaw"])
        fast = ids[ids < self.num_envs * .2]
        commands[fast, 0] = commands.new_empty(len(fast)).uniform_(*speeds["lin_vel_x"])
        commands[fast, 1] *= commands[fast, 0].abs() < 1.
        commands[ids, 4] = commands.new_empty(size).uniform_(*speeds["range_height"])
        draw = torch.rand(size, device=self.device)
        standing = draw < self.cfg.commands.standing_env_ratio
        commands[ids[standing], :3] = 0.
        commands[ids[standing], 4] = self.cfg.rewards.base_height_target
        allowed = self._filter_sampled_commands(ids)
        self._sample_maneuver_commands(ids, draw, allowed)
        course = self.stair_course
        if course is None:
            return
        moving = ids[course.is_stair[ids] & ~standing]
        n = len(moving)
        if getattr(self.cfg.commands, "maneuver_flat_rough_only", False):
            # Archived flat-only v1 used forward commands on every stair flight.
            commands[moving, 0] = commands.new_empty(n).uniform_(.3, .8)
            commands[moving, 1:3] = 0.
        else:
            draw = torch.rand(n, device=self.device)
            speed = commands.new_empty(n).uniform_(.3, .8)
            angle = commands.new_empty(n).uniform_(-math.pi, math.pi)
            angle[draw < .5] = 0.
            side = torch.where(torch.rand(n, device=self.device) < .5, -1., 1.)
            angle = torch.where((draw >= .5) & (draw < .75), side * (math.pi / 2), angle)
            commands[moving, 0] = speed * angle.cos()
            commands[moving, 1] = speed * angle.sin()
            commands[moving, 2] = torch.where(draw >= .75, commands.new_empty(n).uniform_(-.4, .4), 0.)
        fixed = torch.rand(n, device=self.device) < .75
        commands[moving[fixed], 4] = self.cfg.rewards.base_height_target

    @property
    def _uses_maneuver_terrain_mask(self):
        cfg = self.cfg.commands
        return (getattr(cfg, "maneuver_terrain_types", None) is not None
                or getattr(cfg, "maneuver_flat_rough_only", False))

    def _maneuver_terrain_mask(self, ids):
        allowed = ~self.high_platform_mask[ids]
        if self.cfg.terrain.mesh_type == "plane":
            if self.stair_course is not None:
                allowed &= ~self.stair_course.is_stair[ids]
            return allowed
        if self.stair_course is None:
            return torch.zeros_like(allowed)
        return allowed & self.stair_course.maneuver_allowed(ids)

    def _filter_sampled_commands(self, ids):
        """Apply the same dead band and terrain restrictions with or without curriculum."""
        if not self._uses_maneuver_terrain_mask:
            return super()._filter_sampled_commands(ids)
        allowed = self._maneuver_terrain_mask(ids)
        velocities = self.commands[ids, :3]
        speed = velocities[:, :2].norm(dim=1)
        translate = speed > .2
        minimum = getattr(self.cfg.commands, "maneuver_lateral_min_speed", None)
        if minimum is not None:
            # Keep low-speed strafes and avoid turning a travelling command into pure yaw.
            translate |= allowed & (speed >= minimum)
        velocities[:, :2] *= translate[:, None]
        vx, vy, yaw = velocities.unbind(1)
        # A travelling stair command may include lateral speed without activating
        # maneuver rewards. This also applies to random draws with curriculum off.
        keep = allowed
        if self.stair_course is not None and not getattr(self.cfg.commands, "maneuver_flat_rough_only", False):
            stair = self.stair_course.is_stair[ids] & ~self.high_platform_mask[ids]
            keep = allowed | (stair & (speed > .2))
        # Keep stops and travelling turns. Replace low-speed turns and sideways draws
        # with longitudinal motion outside the 0.2 m/s translation dead band.
        redirect = ~keep & (vx.abs() <= .2) & ((vy != 0.) | (yaw != 0.))
        velocities[:, 0] = torch.where(redirect, torch.where(vx < 0., -.3, .3), vx)
        velocities[:, 1].masked_fill_(~keep, 0.)
        velocities[:, 2].masked_fill_(redirect, 0.)
        self.commands[ids, :3] = velocities
        return allowed

    def _sample_maneuver_commands(self, ids, draw, allowed=None):
        """Reserve disjoint fractions of eligible moving commands for pure maneuvers."""
        cfg = self.cfg.commands
        turn = getattr(cfg, "turn_in_place_ratio", 0.)
        lateral = getattr(cfg, "lateral_ratio", 0.)
        if not (0. <= turn and 0. <= lateral and turn + lateral <= 1.):
            raise ValueError("turn_in_place_ratio and lateral_ratio must be nonnegative and sum to at most 1")
        if not (turn or lateral) or cfg.standing_env_ratio == 1.:
            if self._reserved_velocity is not None:
                self._reserved_velocity[ids] = 0.
            return
        # MixedCourse already excludes platforms. Reuse the standing draw so the
        # original random commands and subsequent stair/platform draws stay intact.
        moving = (draw - cfg.standing_env_ratio) / (1. - cfg.standing_env_ratio)
        if allowed is not None:
            moving.masked_fill_(~allowed, -1.)
        elif self.stair_course is not None:
            moving.masked_fill_(self.stair_course.is_stair[ids], -1.)
        velocities = self.commands[ids, :3]
        reserved = None
        if getattr(cfg, "maneuver_reserved_only", False):
            # Record the actual draw, including when a random command happens to
            # equal a reserved one. No additional random numbers or policy inputs.
            reserved = torch.zeros_like(draw, dtype=torch.bool)
            if self._reserved_velocity is None:
                # A rollout can allocate this buffer before a reset outside inference mode.
                with torch.inference_mode(False):
                    self._reserved_velocity = torch.zeros_like(self.commands[:, :3])
        for start, ratio, axis, name, minimum in (
            (0., turn, 2, "ang_vel_yaw", getattr(cfg, "maneuver_turn_min_yaw", .25)),
            (turn, lateral, 1, "lin_vel_y", getattr(cfg, "maneuver_lateral_min_speed", .20)),
        ):
            if not ratio:
                continue
            mask = (moving >= start) & (moving < start + ratio)
            if reserved is not None:
                reserved |= mask
            # The draw within each reserved interval is uniform. Split it in
            # half for equal odds of both signs, even with asymmetric limits.
            u = ((moving - start) / ratio).clamp_(0., 1.)
            lo, hi = self.command_ranges[name]
            if lo <= -minimum and hi >= minimum:
                s = 2. * u - 1.
                speed = torch.where(s < 0., -minimum + s * (-lo - minimum), minimum + s * (hi - minimum))
            elif hi >= minimum:
                lo = max(lo, minimum)
                speed = lo + u * (hi - lo)
            elif lo <= -minimum:
                hi = min(hi, -minimum)
                speed = hi + u * (lo - hi)
            else:
                raise ValueError(f"{name} must allow a magnitude of at least {minimum}")
            velocities.masked_fill_(mask[:, None], 0.)
            velocities[:, axis] = torch.where(mask, speed.clamp_(lo, hi), velocities[:, axis])
        self.commands[ids, :3] = velocities
        if reserved is not None:
            # Only nonzero pure commands are reserved. A zero row denotes an
            # ordinary draw. Saving the velocity also excludes manual overrides.
            self._reserved_velocity[ids] = torch.where(reserved[:, None], velocities, 0.)

    def _commands_due(self):
        due = self.episode_length_buf % int(self.cfg.commands.resampling_time / self.dt) == 0
        if self.stair_course is not None:
            due &= ~self.stair_course.is_stair
        return due

    def _maneuver_commands(self):
        """Classify the live command, including ordinary draws that meet the thresholds."""
        cfg = self.cfg.commands
        vx, vy, yaw_rate = self.commands[:, :3].abs().unbind(dim=1)
        lateral = (vy >= getattr(cfg, "maneuver_lateral_min_speed", .20)) & (vy >= vx)
        turn = ((self.commands[:, :2].norm(dim=1) <= getattr(cfg, "maneuver_turn_max_speed", .15))
                & (yaw_rate >= getattr(cfg, "maneuver_turn_min_yaw", .25)))
        # At the shared boundary, use yaw for the step target and count the sample once.
        return turn, lateral | turn

    def _active_maneuvers(self, command):
        if getattr(self.cfg.commands, "maneuver_reserved_only", False):
            if self._reserved_velocity is None:
                return torch.zeros_like(command)
            # Leave the command predicate intact for ordinary hip smoothing.
            command = command & (self.commands[:, :3] == self._reserved_velocity).all(dim=1)
        if self._uses_maneuver_terrain_mask:
            return command & self._maneuver_terrain_mask(slice(None))
        # Archived maneuver checkpoints excluded only stairs and platforms.
        active = command & ~self.high_platform_mask
        if self.stair_course is not None:
            active &= ~self.stair_course.is_stair
        return active

    def _store_actions(self, actions):
        super()._store_actions(actions)
        rewards = self.cfg.rewards
        restricted = self._uses_maneuver_terrain_mask
        dedicated = restricted or "maneuver_step" in self.reward_scales or "maneuver_orientation" in self.reward_scales
        if (dedicated or getattr(rewards, "wheel_stop_penalty_all_speeds", False)
                or getattr(rewards, "wheel_stop_speed_threshold", None) is not None):
            # Resampling can change the command between this action and its reward.
            self.wheel_command_norm = self.commands[:, :3].norm(dim=1)
        if restricted or not self._maneuver_rewards.isdisjoint(self.reward_scales):
            # Reward the command the policy saw, even if the callback resamples it this step.
            self.turning_in_place_command, self.maneuver_command = self._maneuver_commands()
            if dedicated:
                self.maneuver_active = self._active_maneuvers(self.maneuver_command)
                self.maneuver_target = torch.where(
                    self.turning_in_place_command, self.commands[:, 2], self.commands[:, 1])

    def _post_physics_step_callback(self):
        if self._tilt_rate_state is not None:
            self._update_tilt_rate_filter()
        self._resample_commands(self._commands_due().nonzero(as_tuple=False).flatten())
        self.measured_heights = self._get_heights()
        self.base_height = self._get_base_heights()
        rand = self.cfg.domain_rand
        if rand.push_robots and self.common_step_counter % rand.push_interval == 0:
            self._push_robots()
        if rand.disturbance and self.common_step_counter % rand.disturbance_interval == 0:
            self._disturbance_robots()
        if self.stair_course is not None:
            self.stair_course.update()

    def _update_terrain_curriculum(self, ids):
        if not self.init_done:
            return
        ids = ids[self.episode_length_buf[ids] > 0]
        if not len(ids):
            return
        distance = (self.root_states[ids, :2] - self.env_origins[ids, :2]).norm(dim=1)
        failed = (self.contact_forces[ids][:, self.termination_contact_indices].norm(dim=-1) > 1.).any(dim=1)
        up = (distance > self.terrain.env_length / 2) & ~failed
        short = distance < self.commands[ids, :2].norm(dim=1) * self.max_episode_length_s * .5
        down = (short | failed) & ~up
        levels = self.terrain_levels[ids] + up.long() - down.long()
        # This distance rule grades non-stairs; stair levels below use supported landings.
        if getattr(self.cfg.terrain, "terrain_max_levels", None):
            count = self.terrain_level_counts[ids]
            random_levels = (torch.rand_like(levels, dtype=torch.float32) * count).long()
        else:
            ordinary_cap = getattr(self.cfg.terrain, "ordinary_max_level", None)
            if ordinary_cap is None:
                ordinary_cap = len(self.cfg.terrain.required_stair_steps) - 1
            count = min(self.max_terrain_level, ordinary_cap + 1)
            random_levels = torch.randint_like(levels, count)
        levels = torch.where(levels >= count, random_levels, levels.clamp_min(0))
        course = self.stair_course
        if course is not None:
            unstable = -self.projected_gravity[ids, 2] < .85
            stair_levels = course.stair_levels(ids, failed | unstable)
            levels = torch.where(course.is_stair[ids], stair_levels, levels)
        self.terrain_levels[ids] = levels
        self.env_origins[ids] = self.terrain_origins[levels, self.terrain_types[ids]]

    def reset_idx(self, ids):
        if not len(ids):
            return
        super().reset_idx(ids)
        course = self.stair_course
        if course is None:
            return
        # Report the finished flight before clearing its per-wheel records.
        stair_ids = ids[course.is_stair[ids]]
        episode = self.extras["episode"]
        attempted = stair_ids[course.requested_distance[stair_ids] >= 2.]
        episode["stair_attempted_episodes"] = self.rew_buf.new_tensor(len(attempted))
        if len(stair_ids):
            episode["stair_landed_wheel_risers"] = course.wheel_best[stair_ids].mean()
            episode["stair_supported_risers"] = course.best[stair_ids].mean()
            episode["stair_full_flight_rate"] = (course.best[stair_ids] >= course.risers).float().mean()
        if len(attempted):
            episode["stair_promotion_rate"] = course.last_promoted[attempted].float().mean()
            episode["stair_demotion_rate"] = course.last_demoted[attempted].float().mean()
            episode["stair_failure_rate"] = course.last_failed[attempted].float().mean()
        course.reset(ids)

    def _reset_dofs(self, ids):
        self.dof_pos[ids] = self.default_dof_pos
        rand = self.cfg.domain_rand
        if rand.randomize_initial_joint_pos:
            self.dof_pos[ids] *= self.dof_pos.new_empty(len(ids), self.num_dof).uniform_(*rand.initial_joint_pos_range)
        self.dof_vel[ids] = 0.
        indices = ids.to(torch.int32)
        self.gym.set_dof_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self.dof_state),
                                              gymtorch.unwrap_tensor(indices), len(ids))

    def _randomize_dof_props(self, ids):
        rand = self.cfg.domain_rand
        for enabled, factors, limits in (
            (rand.randomize_kp, self.Kp_factors, rand.kp_range),
            (rand.randomize_kd, self.Kd_factors, rand.kd_range),
            (rand.randomize_motor_strength, self.motor_strength_factors, rand.motor_strength_range),
        ):
            if enabled:
                factors[ids] = factors.new_empty(len(ids), 1).uniform_(*limits)

    def _compute_torques(self, actions):
        self.joint_pos_target.copy_(self.default_dof_pos + actions * self.cfg.control.action_scale)
        self.joint_pos_target[:, self.wheel_indices] = self.default_dof_pos[:, self.wheel_indices]
        return LeggedRobot._compute_torques(self, actions)
