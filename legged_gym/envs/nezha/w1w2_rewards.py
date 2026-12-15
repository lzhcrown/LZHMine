"""Wheel, height-command and supported-stair rewards for G7 v1."""

import torch


class W1W2Rewards:
    def _terrain_posture_factor(self):
        if self.stair_course is None:
            return 1.0
        return 1.0 - self.cfg.rewards.terrain_posture_relief * self.stair_course.relief

    def _reward_supported_stair_progress(self):
        if self.stair_course is None:
            return torch.zeros_like(self.rew_buf)
        return self.stair_course.progress_reward

    def _reward_stair_stall(self):
        if self.stair_course is None:
            return torch.zeros_like(self.rew_buf)
        return self.stair_course.stall_penalty()

    def _upright_scale(self):
        return (-self.projected_gravity[:, 2]).clamp(0.0, 0.7) / 0.7

    def _leg_posture_error(self):
        return self.dof_pos[:, self.LEG_JOINT_IDS] - self.default_dof_pos[:, self.LEG_JOINT_IDS]

    def _include_maneuver_motion(self, moving):
        # A qualifying 0.10 m/s strafe lies exactly on the ordinary motion threshold.
        if getattr(self, "maneuver_active", None) is not None and hasattr(self.cfg.commands, "maneuver_lateral_min_speed"):
            return moving | self.maneuver_active
        return moving

    def _moving_mask(self, body_speed_threshold):
        commanded = self.commands[:, :3].norm(dim=1) > self.cfg.rewards.reward_command_threshold
        return self._include_maneuver_motion(commanded) | (self.base_lin_vel[:, :2].norm(dim=1) > body_speed_threshold)

    def _stand_still_weight(self):
        standing = self.commands[:, :3].norm(dim=1) < self.cfg.rewards.reward_command_threshold
        return standing * self._upright_scale()

    def _reward_stand_still(self):
        return self._leg_posture_error().abs().sum(dim=1) * self._stand_still_weight()

    def _reward_joint_pos_penalty(self):
        cfg = self.cfg.rewards
        moving = self._moving_mask(cfg.joint_pos_velocity_threshold)
        gain = torch.where(moving, 1.0, cfg.joint_pos_stand_still_scale)
        return self._leg_posture_error().norm(dim=1) * gain * self._upright_scale() * self._terrain_posture_factor()

    def _reward_moving_hip_default(self):
        moving = (self.commands[:, :2].norm(dim=1) > 0.1) | (self.commands[:, 2].abs() > 0.1)
        upright = -self.projected_gravity[:, 2] > 0.7
        # Nezha's DOFs repeat hip, thigh, calf, wheel in FL/FR/RL/RR order.
        hip_error = (self.dof_pos[:, ::4] - self.default_dof_pos[:, ::4]).abs().sum(dim=1)
        return hip_error * (self._include_maneuver_motion(moving) & upright) * self._terrain_posture_factor()

    def _reward_wheel_speed(self):
        speeds = self.dof_vel[:, self.wheel_indices].abs()
        return (speeds - self.cfg.rewards.max_wheel_speed).clamp_min(0.0).square().sum(dim=1)

    def _reward_wheel_vel_penalty(self):
        speeds = self.dof_vel[:, self.wheel_indices].abs()
        contact = self.contact_forces[:, self.wheel_body_indices, 2] > 1.0
        airborne_speed = (speeds * ~contact).sum(dim=1)
        total_speed = speeds.sum(dim=1)
        cfg = self.cfg.rewards
        command_norm = getattr(self, "wheel_command_norm", None)
        if command_norm is None:
            command_norm = self.commands[:, :3].norm(dim=1)
        body_speed = self.base_lin_vel[:, :2].norm(dim=1)
        moving = ((command_norm > cfg.reward_command_threshold)
                  | (body_speed > cfg.wheel_vel_velocity_threshold))
        rolling_cost = torch.where(self._include_maneuver_motion(moving), airborne_speed, total_speed)
        if getattr(cfg, "wheel_stop_penalty_all_speeds", False):
            return torch.where(command_norm == 0, total_speed, rolling_cost)
        # Replay the earlier v3 stop rule only when the checkpoint supplies its threshold.
        stop_threshold = getattr(cfg, "wheel_stop_speed_threshold", None)
        if stop_threshold is not None:
            return torch.where(command_norm == 0, total_speed * (body_speed > stop_threshold), rolling_cost)
        return rolling_cost

    def _reward_wheel_contact_loss(self):
        contact = self.contact_forces[:, self.wheel_body_indices, 2] > 1.0
        # Rolling contacts can flicker for a single control step.
        airborne_count = (~(contact | self.last_contacts)).float().sum(dim=1)
        self.last_contacts.copy_(contact)
        steps = getattr(self, "maneuver_steps", None)
        command_norm = self.wheel_command_norm if steps is not None else self.commands[:, :3].norm(dim=1)
        moving = self._include_maneuver_motion(command_norm > self.cfg.rewards.reward_command_threshold)
        factor = torch.where(airborne_count == 1, self._terrain_posture_factor(), 1.0)
        if steps is not None:
            factor = torch.where(steps.relief, factor * self.cfg.rewards.maneuver_contact_loss_scale, factor)
        return airborne_count * moving * self._upright_scale() * factor

    def _joint_acceleration_cost(self, indices):
        acceleration = (self.last_dof_vel[:, indices] - self.dof_vel[:, indices]) / self.dt
        return acceleration.square().sum(dim=1)

    def _reward_leg_dof_acc(self):
        return self._joint_acceleration_cost(self.LEG_JOINT_IDS)

    def _reward_wheel_dof_acc(self):
        return self._joint_acceleration_cost(self.wheel_indices)

    def _action_second_difference(self):
        return self.actions - 2.0 * self.last_actions + self.last_last_actions

    def _reward_smoothness(self):
        return self._action_second_difference().square().sum(dim=1)

    def _maneuver_action_smoothness(self, joint_channels):
        # Nezha's four actions per leg are hip abduction, thigh, calf and wheel.
        delta = self._action_second_difference().reshape(-1, 4, 4)[:, :, joint_channels]
        # envs_steps_buf counts physics steps since the actual reset, including this action.
        has_history = self.envs_steps_buf >= 3 * self.cfg.control.decimation
        return delta.square().sum(dim=(1, 2)) * (self.maneuver_command & has_history)

    def _reward_hip_action_smoothness(self):
        return self._maneuver_action_smoothness(slice(0, 1))

    def _reward_thigh_calf_action_smoothness(self):
        return self._maneuver_action_smoothness(slice(1, 3))

    def _reward_turn_in_place_orientation(self):
        return self._reward_orientation() * self.turning_in_place_command

    def _reward_maneuver_ang_vel_xy(self):
        return self._reward_ang_vel_xy() * getattr(self, "maneuver_active", self.maneuver_command)

    def _reward_maneuver_orientation(self):
        return self._reward_orientation() * self.maneuver_active

    def _reward_maneuver_step(self):
        # The ordinary reward aggregator multiplies every rate by dt.
        return self.maneuver_steps.score / self.dt

    def _reward_maneuver_foot_height(self):
        return self.maneuver_steps.gait.height_score

    def _reward_maneuver_contact_timing(self):
        return self.maneuver_steps.gait.timing_score

    def _reward_maneuver_tilt_high_freq(self):
        return self._tilt_rate_high_freq.square().sum(dim=1) * self.maneuver_command

    def _reward_base_height(self):
        # The environment samples the 63-point under-body grid once per control step.
        return (self.base_height - self.commands[:, 4]).square()

    def _reward_height_tracking(self):
        sigma = self.cfg.rewards.height_tracking_sigma
        if self.stair_course is not None:
            span = self.stair_course.ground_span.clamp(max=0.4)
            sigma = sigma + (0.25 * span).square() * self.stair_course.relief
        return torch.exp(-self._reward_base_height() / sigma)
