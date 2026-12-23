"""G12 mixed courses for supported stair locomotion and high-platform climbing."""

import math

import torch

from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.envs.nezha.nezha_robot import NezhaRobot
from legged_gym.envs.nezha.w1w2_env import W1W2NezhaEnv
from legged_gym.terrains.wf import PLATFORM_TYPES


class MixedCourseNezhaEnv(W1W2NezhaEnv):
    # The G12 floor applies before the separate signed reward totals.
    maneuver_steps = None
    maneuver_scales = None
    maneuver_overrides = None
    genesis_maneuver = None
    dog27_rewards = None
    legbot_rewards = None
    legbot_commands = None
    clip_ordinary_reward_terms = False

    def get_critic_task_ids(self):
        if self.maneuver_scales is None and self.legbot_rewards is None:
            raise ValueError("Three task values require a third reward table")
        return self.get_reward_task_ids()

    def pop_rollout_metrics(self):
        if self.dog27_rewards is not None:
            return self.dog27_rewards.pop_rollout_metrics()
        if self.legbot_rewards is not None:
            return self.legbot_rewards.pop_rollout_metrics()
        if getattr(self.genesis_maneuver, "raw", False):
            return self.genesis_maneuver.pop_rollout_metrics()
        return {}

    def get_reward_task_ids(self):
        """Select the pre-action reward group, also used by three-output critics."""
        if self.dog27_rewards is not None:
            return self.high_platform_mask.long()
        if self.legbot_rewards is not None:
            return self.legbot_rewards.task_ids(self)
        _, command = self._maneuver_commands()
        # Retain the two historical value indices. The terrain mask excludes platforms.
        return self.high_platform_mask.long().masked_fill_(self._active_maneuvers(command), 2)

    def _store_actions(self, actions):
        super()._store_actions(actions)
        if self.dog27_rewards is not None:
            self.dog27_rewards.store_commands(self)
        if self.legbot_rewards is not None:
            self.legbot_rewards.active.copy_(self.get_reward_task_ids() == 2)
        if self._uses_executed_commands:
            self._executed_commands.copy_(self.commands)

    def _after_physics_substep(self):
        super()._after_physics_substep()
        if self.legbot_rewards is not None:
            self.legbot_rewards.record_contacts(self)

    def _nonplatform_scale(self, name):
        if self.dog27_rewards is not None:
            return 0.  # Dog27 replaces every non-platform term, including termination.
        ordinary = self.reward_scales.get(name, 0.)
        if self.legbot_rewards is not None:
            # The old ordinary table (including termination) now belongs to stairs.
            return torch.where(self.legbot_rewards.active, 0., ordinary)
        if self.genesis_maneuver is not None:
            # The Genesis mixer owns the entire maneuver reward. Identically named
            # terms in its registry have different formulas and units.
            maneuver = 0.
        elif self.maneuver_scales is not None:
            maneuver = self.maneuver_scales.get(name, 0.)
        elif self.maneuver_overrides is not None:
            maneuver = self.maneuver_overrides.get(name, ordinary)
        else:
            return ordinary
        if ordinary == maneuver:
            return ordinary
        return torch.where(self.maneuver_active, maneuver, ordinary)

    def compute_reward(self):
        # One contact transition per control step, independent of reward order.
        if self.maneuver_steps is not None:
            self.maneuver_steps.update(self)
        if not self._uses_executed_commands:
            NezhaRobot.compute_reward(self)
            if self.dog27_rewards is not None:
                self.dog27_rewards.update(self)
            return
        # The physics callback may already have sampled the next command. Grade
        # tracking and posture against the command that selected this value head.
        next_commands = self.commands
        self.commands = self._executed_commands
        try:
            NezhaRobot.compute_reward(self)
            if self.genesis_maneuver is not None:
                self.genesis_maneuver.update(self)
            if self.legbot_rewards is not None:
                self.legbot_rewards.update(self)
        finally:
            self.commands = next_commands

    def reset_idx(self, ids):
        super().reset_idx(ids)
        if self.maneuver_steps is not None and len(ids):
            self.maneuver_steps.reset(ids, self.extras["episode"])
        if self.genesis_maneuver is not None and len(ids):
            self.genesis_maneuver.reset(ids, self.extras["episode"])
        if self.dog27_rewards is not None and len(ids):
            self.dog27_rewards.reset(ids)
        if self.legbot_rewards is not None and len(ids):
            self.legbot_rewards.reset(ids)

    @property
    def _uses_executed_commands(self):
        return (self.maneuver_scales is not None or self.maneuver_overrides is not None
                or self.legbot_rewards is not None)

    @property
    def _uses_m20_posture(self):
        return getattr(self.cfg.rewards, "platform_reward_profile", None) == "m20_posture"

    def _get_env_origins(self):
        super()._get_env_origins()
        cfg = self.cfg.terrain
        if not cfg.curriculum or not hasattr(self.terrain, "tile_centers_xy"):
            return
        # The base class already sampled all columns using the ordinary cap.
        if cfg.platform_max_init_terrain_level == cfg.max_init_terrain_level:
            return
        columns = torch.tensor([kind in PLATFORM_TYPES for kind in self.terrain.column_types],
                               device=self.device)
        ids = columns[self.terrain_types].nonzero(as_tuple=True)[0]
        count = min(cfg.platform_max_init_terrain_level + 1, cfg.num_rows)
        self.terrain_levels[ids] = torch.randint(count, (len(ids),), device=self.device)
        self.env_origins[ids] = self.terrain_origins[self.terrain_levels[ids], self.terrain_types[ids]]

    def _init_buffers(self):
        super()._init_buffers()
        if getattr(self.cfg.rewards, "legbot_scales", None) is not None and self.cfg.commands.curriculum:
            from legged_gym.terrains.legbot_commands import LegbotCommands
            self.legbot_commands = LegbotCommands(self)
        self.platform_term_indices = (self.platform_hip_indices if "collision_hip" in self.platform_scales
                                      else self._leg_body_indices("hip"))
        centers = getattr(getattr(self, "terrain", None), "tile_centers_xy", None)
        self.tile_centers_xy = None if centers is None else self.root_states.new_tensor(centers)
        control_dt = self.cfg.control.decimation * self.cfg.sim.dt
        self.platform_timeout_steps = math.ceil(self.cfg.env.platform_episode_length_s / control_dt)
        self.platform_resampling_steps = max(1, round(self.cfg.commands.platform_resampling_time / control_dt))

    def _apply_spawn_jitter(self, ids):
        if not self.custom_origins:
            return
        cfg = self.cfg.terrain
        platform = self.high_platform_mask[ids]
        xy_range = torch.where(platform, cfg.platform_spawn_xy_range, cfg.spawn_xy_range)
        xy_noise = self.root_states.new_empty(len(ids), 2).uniform_(-1., 1.)
        self.root_states[ids, :2] += xy_range[:, None] * xy_noise
        platform_ids = ids[platform]
        self.root_states[platform_ids, 2] += self.root_states.new_empty(len(platform_ids)).uniform_(
            *cfg.platform_spawn_z_range)

    def _sample_spawn_yaws(self, ids):
        # Ordinary starts face +X. Pits allow any yaw. Blocks face their near wall.
        yaws = super()._sample_spawn_yaws(ids)
        platform = self.high_platform_mask[ids]
        if self.block_tiles is not None:
            platform &= ~self.block_tiles[self.terrain_levels[ids], self.terrain_types[ids]]
        limit = self.cfg.terrain.platform_yaw_init_range
        yaws[platform] = yaws.new_empty(len(ids[platform]), 1).uniform_(-limit, limit)
        return yaws

    def _commands_due(self):
        platform = self.episode_length_buf.remainder(self.platform_resampling_steps) == 0
        if self.legbot_commands is not None:
            return self.high_platform_mask & platform
        return torch.where(self.high_platform_mask, platform, super()._commands_due())

    def _update_wf_commands_after_reset(self):
        super()._update_wf_commands_after_reset()
        if self.legbot_commands is not None:
            self.legbot_commands.step()

    def _resample_commands(self, ids):
        if not len(ids):
            return
        if not self.cfg.commands.curriculum:
            if self._reserved_velocity is not None:
                self._reserved_velocity[ids] = 0.
            NezhaRobot._resample_commands(self, ids)
            self.commands[ids, 4] = self.cfg.rewards.base_height_target
            return
        mask = self.high_platform_mask[ids]
        ground = ids[~mask]
        if self.legbot_commands is not None:
            # The W1W2 callback requests only platforms mid-episode. Non-platform
            # draws here occur at reset, after grading the previous episode.
            stairs = (self.stair_course.is_stair[ground] if self.stair_course is not None
                      else torch.zeros_like(ground, dtype=torch.bool))
            self.legbot_commands.reset(ground[~stairs])
            ground = ground[stairs]
        super()._resample_commands(ground)
        platform = ids[mask]
        if self._reserved_velocity is not None:
            self._reserved_velocity[platform] = 0.
        settings = self.cfg.commands.wf_settings["terrain_max_command_ranges"]["high_platform"]
        speed = self.commands.new_empty(len(platform)).uniform_(*settings["lin_vel_x"])
        speed.masked_fill_(torch.rand_like(speed) < settings["standing_probability"], 0.)
        self.commands[platform, 0] = speed
        self.commands[platform, 1:3] = 0.
        self.commands[platform, 4] = self.cfg.rewards.platform_base_height_target

    def update_command_curriculum(self, ids):
        if self.legbot_commands is not None and not self.legbot_commands.v3_speed:
            # Archived v9 used an iteration-only schedule.
            return
        ordinary = ids[~self.high_platform_mask[ids]]
        if len(ordinary):
            adapter = self.dog27_rewards or self.legbot_rewards or self.genesis_maneuver
            if adapter is None:
                return super().update_command_curriculum(ordinary)
            # Match the W1W2 curriculum on every non-platform step, including stairs. This
            # tracking signal is independent of each task's PPO reward scale.
            sums = self.episode_sums
            self.episode_sums = dict(sums, tracking_lin_vel=adapter.tracking_sum)
            try:
                super().update_command_curriculum(ordinary)
            finally:
                self.episode_sums = sums
            if self.legbot_commands is not None:
                self.legbot_commands.update_command_ranges()

    def _prepare_reward_function(self):
        maneuver = getattr(self.cfg.rewards, "maneuver_scales", None)
        overrides = getattr(self.cfg.rewards, "maneuver_overrides", None)
        genesis = getattr(self.cfg.rewards, "genesis_maneuver", None)
        legbot = getattr(self.cfg.rewards, "legbot_scales", None)
        dog27 = getattr(self.cfg.rewards, "dog27", None)
        if dog27 is not None:
            if any(table is not None for table in (legbot, maneuver, overrides, genesis)):
                raise ValueError("Dog27 uses only ordinary and high-platform rewards")
            # Dog27 evaluates the ordinary table itself. Let Nezha register
            # only platform functions, in their configured summation order.
            self.reward_scales = {}
        if legbot is not None and (maneuver is not None or overrides is not None):
            raise ValueError("Legbot terrain tasks cannot use maneuver rewards")
        if genesis is not None and maneuver is None:
            raise ValueError("Genesis requires a dedicated maneuver reward table")
        if maneuver is not None and overrides is not None:
            raise ValueError("Use either a separate maneuver table or ordinary reward overrides")
        if overrides is not None:
            # class_to_dict sorts ordinary terms. Sum the gated additions last in
            # declaration order, as in the separate table, for identical float32 rewards.
            for name in vars(self.cfg.rewards.scales):
                if name.startswith("maneuver_") and name in self.reward_scales:
                    self.reward_scales[name] = self.reward_scales.pop(name)
        super()._prepare_reward_function()
        if dog27 is not None:
            from legged_gym.terrains.dog27_rewards import Dog27Rewards
            # LeggedRobot.update_command_curriculum reads this scale in step units.
            self.reward_scales["tracking_lin_vel"] = dog27["curriculum_tracking_scale"] * self.dt
            self.dog27_rewards = Dog27Rewards(self)
        elif legbot is not None:
            from legged_gym.terrains.legbot_rewards import LegbotRewards
            self.legbot_rewards = LegbotRewards(self)
        elif genesis is not None:
            from legged_gym.terrains.genesis_maneuver import GenesisManeuverRewards, ReferenceGenesisRewards
            self.maneuver_scales = maneuver.copy()
            if "adapter" not in genesis:  # v8_genesis_maneuver snapshot
                self.genesis_maneuver = ReferenceGenesisRewards(self)
            elif genesis["adapter"] in ("nezha", "nezha_raw"):
                self.genesis_maneuver = GenesisManeuverRewards(self)
            else:
                raise ValueError("Unknown Genesis reward adapter")
        elif maneuver is not None:
            self.maneuver_scales = {k: v * self.dt for k, v in maneuver.items() if v != 0.}
            self._register_extra_terms(self.maneuver_scales)
        if overrides is not None:
            self.maneuver_overrides = {k: v * self.dt for k, v in overrides.items()}
        if self._uses_executed_commands:
            self._executed_commands = self.commands.clone()
        if maneuver is not None or overrides is not None:
            self.maneuver_active = torch.zeros_like(self.high_platform_mask)
        if any(term in self.reward_names for term in (
                "maneuver_step", "maneuver_foot_height", "maneuver_contact_timing")):
            from legged_gym.terrains.maneuver_step import ManeuverSteps
            self.maneuver_steps = ManeuverSteps(self)
        if self._uses_m20_posture and "dof_pos_limits" in self.platform_scales:
            # The asset buffer contains ordinary soft limits. Convert its half-range
            # back to the URDF range before applying the platform reward's fraction.
            limits = self.dof_pos_limits[self.LEG_JOINT_IDS]
            midpoint = limits.mean(dim=1, keepdim=True)
            ratio = self.cfg.rewards.platform_soft_dof_pos_limit / self.cfg.rewards.soft_dof_pos_limit
            self.platform_leg_pos_limits = midpoint + (limits - midpoint) * ratio

    def _stand_still_weight(self):
        ordinary = super()._stand_still_weight()
        if not self._uses_m20_posture:
            return ordinary
        # G12 v1 gates only on the commanded planar speed and counts a tilted
        # robot's posture error in full. W1W2 also gates on yaw and uprightness.
        platform = self.commands[:, :2].norm(dim=1) < 0.1
        return torch.where(self.high_platform_mask, platform, ordinary)

    def _reward_collision(self):
        if self._uses_m20_posture:
            # W1W2's body list already includes the trunk that G12 v1 adds
            # separately to its hip, thigh and calf contacts.
            return LeggedRobot._reward_collision(self)
        return super()._reward_collision()

    def _reward_dof_pos_limits(self):
        if not self._uses_m20_posture:
            return super()._reward_dof_pos_limits()
        # This term is exclusive to the platform reward table in this course.
        positions = self.dof_pos[:, self.LEG_JOINT_IDS]
        lower, upper = self.platform_leg_pos_limits.unbind(dim=1)
        return ((lower - positions).clamp_min(0.) + (positions - upper).clamp_min(0.)).sum(dim=1)

    def _scan_base_height_cost(self, target):
        # Platforms and height-conditioned Dog27 rewards share the full 187-point scan.
        clearance = (self.root_states[:, 2:3] - self.measured_heights).mean(dim=1)
        return (clearance - target).square()

    def _reward_base_height(self):
        # W1W2 ordinary rewards still use 63 under-body points and the sampled command.
        platform_cost = self._scan_base_height_cost(self.cfg.rewards.platform_base_height_target)
        return torch.where(self.high_platform_mask, platform_cost, super()._reward_base_height())

    def _reward_log_duration(self, ids):
        return torch.where(self.high_platform_mask[ids], self.cfg.env.platform_episode_length_s,
                           self.max_episode_length_s)

    def check_termination(self):
        super().check_termination()
        contact = self.contact_forces[:, self.platform_term_indices].norm(dim=-1)
        failed = self._delayed_fall((contact > 1.).any(dim=1))
        timed_out = self.episode_length_buf >= self.platform_timeout_steps
        if self.cfg.terrain.curriculum and self.tile_centers_xy is not None:
            center = self.tile_centers_xy[self.terrain_levels, self.terrain_types]
            offset = (self.root_states[:, :2] - center).abs()
            timed_out |= (offset > self.cfg.terrain.platform_terrain_length / 2).any(dim=1)
        timed_out &= ~failed
        self.time_out_buf.copy_(torch.where(self.high_platform_mask, timed_out, self.time_out_buf))
        self.reset_buf.copy_(torch.where(self.high_platform_mask, failed | timed_out, self.reset_buf))

    def _update_terrain_curriculum(self, ids):
        if not self.init_done:
            return
        mask = self.high_platform_mask[ids]
        super()._update_terrain_curriculum(ids[~mask])
        platform = ids[mask & (self.episode_length_buf[ids] > 0)]
        if len(platform):
            LeggedRobot._update_terrain_curriculum(self, platform)

    def _terrain_move_masks(self, ids):
        # Called only for platform episodes. Ordinary grading stays in W1W2NezhaEnv.
        return LeggedRobot._terrain_move_masks(self, ids, self.cfg.terrain.platform_terrain_length,
                                               self.cfg.env.platform_episode_length_s)
