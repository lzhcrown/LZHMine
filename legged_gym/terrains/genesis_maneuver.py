"""Wheel Quadruped Genesis reward adapter for Nezha. No Genesis runtime needed.

Port of EmberLuo/wheel_quadruped_genesis at 79a5ea6, services/rewards.py
and services/progression.py. See licenses/dependencies/wheel_quadruped_genesis-MIT.txt.
"""

import math

import torch

from legged_gym.evaluation.geometry import wheel_geometry_from_cfg
from legged_gym.terrains.genesis_gait import GenesisGait


def _rotate(xyz, w, vector):
    """Active quaternion rotation, with the scalar last in Isaac Gym."""
    twice_cross = 2. * torch.cross(xyz.expand_as(vector), vector, dim=-1)
    return vector + w * twice_cross + torch.cross(xyz.expand_as(vector), twice_cross, dim=-1)


def _exp(error, sigma):
    return torch.exp(-error / (sigma ** 2 + 1e-9))


def _relative_base_position(env):
    """Reproduce get_relative_terrain_pos using the G12 heightfield's x,y indexing."""
    pos = env.root_states[:, :3]
    cfg = env.cfg.terrain
    if cfg.mesh_type == "plane":
        return pos
    heights = env.height_samples
    grid = (pos[:, :2] + cfg.border_size) / cfg.horizontal_scale
    x = grid[:, 0].clamp(0., heights.shape[0] - 1)
    y = grid[:, 1].clamp(0., heights.shape[1] - 1)
    x0, y0 = x.long(), y.long()
    x1, y1 = (x0 + 1).clamp_max(heights.shape[0] - 1), (y0 + 1).clamp_max(heights.shape[1] - 1)
    dx, dy = x - x0, y - y0
    low = (1. - dx) * heights[x0, y0] + dx * heights[x1, y0]
    high = (1. - dx) * heights[x0, y1] + dx * heights[x1, y1]
    result = pos.clone()
    result[:, 2] -= ((1. - dy) * low + dy * high) * cfg.vertical_scale
    return result


class _ManeuverRewards:
    """Share the v8 task mask, episode diagnostics and command curriculum."""

    def __init__(self, env):
        self.cfg = cfg = env.cfg.rewards.genesis_maneuver
        self.weights = env.cfg.rewards.maneuver_scales
        keys = [name for names in cfg["layers"].values() for name in names]
        if len(keys) != len(self.weights) or set(keys) != self.weights.keys():
            raise ValueError("Genesis weights must match the four registered reward layers")
        if list(env.cfg.asset.feet_names) != ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]:
            raise ValueError("Genesis requires FL, FR, RL, RR wheel order")
        ref = env.rew_buf
        self.progress = ref.new_zeros(())
        self.counts = ref.new_zeros((env.num_envs, 3))
        self.tracking_sum = torch.zeros_like(ref)
        for name in ("task", "style", "safety", "energy_pen", "total"):
            env.episode_sums["genesis_" + name] = torch.zeros_like(ref)

    def reset(self, ids, episode):
        frames, turns, lateral = self.counts[ids].sum(0).unbind()
        episode["turn_in_place_fraction"] = turns / frames.clamp_min(1.)
        episode["lateral_fraction"] = lateral / frames.clamp_min(1.)
        episode["genesis_progress"] = self.progress.clone()
        self.counts[ids] = 0.
        self.tracking_sum[ids] = 0.

    def _genesis_mix(self, values, progress, *, replay_first_step=False):
        """Original signed per-step score. Only the first three groups have upper caps."""
        cfg = self.cfg
        groups = {}
        for group, keys in cfg["layers"].items():
            value = 0.
            for name in keys:
                weight = self.weights[name]
                if name in cfg["middle_weights"] and not replay_first_step:
                    middle = cfg["middle_weights"][name]
                    if torch.is_tensor(progress):  # Archived survival-based curriculum, on device.
                        weight = torch.where(progress < .2, 0., torch.where(progress < .5, middle, weight))
                    elif progress < .5:
                        weight = 0. if progress < .2 else middle
                value = value + weight * values[name]
            groups[group] = value.clamp_min(0.) if group == "energy" else value.clamp(0., 1.)
        k = .5 + .5 * progress
        mix = cfg["mix_weights"]
        terms = {
            "task": mix["task"] * groups["task"],
            "style": mix["style"] * k * groups["style"],
            "safety": mix["safety"] * k * groups["safety"],
            "energy": -mix["energy"] * k * groups["energy"],
        }
        # Old literal snapshots log the unsigned groups and use a constant survival baseline.
        if "adapter" not in cfg:
            return 3. * sum(terms.values()) + .02, groups
        scale = cfg["output_scale"]
        bonus = cfg["survival_bonus"] * values["survive"]
        total = scale * sum(terms.values()) + bonus
        contributions = {name: scale * value for name, value in terms.items()}
        contributions["survival_bonus"] = bonus
        return total, contributions

    def update(self, env):
        active = env.maneuver_active
        self.counts[:, 0].add_(1)
        self.counts[:, 1].add_(active & env.turning_in_place_command)
        self.counts[:, 2].add_(active & ~env.turning_in_place_command)
        total, layers = self._score(env)
        # Only the selected task can replace G12 rewards, even for a negative total.
        env.rew_buf.copy_(torch.where(active, total, env.rew_buf))
        for name, value in layers.items():
            key = "energy_pen" if name == "energy" else name
            env.episode_sums["genesis_" + key].add_(torch.where(active, value, 0.))
        env.episode_sums["genesis_total"].add_(torch.where(active, total, 0.))
        # Keep the v8 velocity curriculum signal separate from PPO's new reward.
        self.tracking_sum.add_(env._reward_tracking_lin_vel() * env.reward_scales["tracking_lin_vel"])


class GenesisManeuverRewards(_ManeuverRewards):
    """Score Genesis groups using Nezha's sensors, geometry and gait."""

    def __init__(self, env):
        super().__init__(env)
        cfg = self.cfg
        self.raw = cfg["adapter"] == "nezha_raw"
        if self.raw:
            # Count actual control steps, independently of episode lengths and resets.
            self.rollout_sums = env.rew_buf.new_zeros(6)
        geometry = wheel_geometry_from_cfg(env.cfg)
        self.stance = env.rew_buf.new_tensor(geometry["center_offsets"])[:, :2]
        self.gait = GenesisGait(env, env.rew_buf.new_tensor(geometry["radii"]))
        extra = ("genesis_survival_bonus",) if self.raw else ("genesis_positive_clip", "genesis_termination")
        for name in extra:
            env.episode_sums[name] = torch.zeros_like(env.rew_buf)
        self.leg_scale = env.cfg.control.action_scale / cfg["reference_leg_scale"]
        self.wheel_scale = env.cfg.control.vel_scale / cfg["reference_wheel_scale"]
        self.dt = env.dt
        if (cfg["mix_weights"]["task"] <= 0 or min(cfg["mix_weights"].values()) < 0 or cfg["ramp_steps"] < 0
                or any(w < 0 for w in self.weights.values())
                or (self.raw and (cfg["output_scale"] <= 0 or cfg["survival_bonus"] < 0))
                or (not self.raw and (cfg["reward_rate"] <= 0 or cfg["termination_rate"] > 0))):
            raise ValueError("Invalid Genesis curriculum, scale or weight sign")

    def reset(self, ids, episode):
        seconds = self.counts[ids, 1:].sum() * self.dt
        episode["genesis_landings_per_active_s"] = self.gait.touchdowns[ids].sum() / seconds.clamp_min(self.dt)
        self.gait.reset(ids)
        super().reset(ids, episode)

    def components(self, env):
        cfg = self.cfg
        cmd = env.commands
        lin, ang = env.base_lin_vel, env.base_ang_vel
        gravity = env.projected_gravity
        ceil = cfg["gravity_gate_ceil"]
        factor = (-gravity[:, 2]).clamp(0., ceil) / ceil
        q = env.base_quat
        feet = _rotate(-q[:, None, :3], q[:, None, 3:4], env.feet_pos - env.root_states[:, None, :3])
        stance_error = (feet[:, :, :2] - self.stance).square().sum(2)
        pose_err = stance_error.sum(1) if self.raw else stance_error.mean(1)

        # Genesis tracks horizontal velocity in the yaw frame, including on slopes.
        # Older Nezha checkpoints used body axes for the two separate terms.
        x, y, z, w = q.unbind(1)
        hx, hy = 1. - 2. * (y.square() + z.square()), 2. * (x * y + w * z)
        # G12 can inject a push into root_states after the measured velocities were cached.
        vx, vy = _rotate(q[:, :3], q[:, 3:4], lin)[:, :2].unbind(1)
        heading_vel = torch.stack((hx * vx + hy * vy, hx * vy - hy * vx), dim=1)
        heading_vel /= (hx.square() + hy.square()).clamp_min(1e-8).sqrt()[:, None]
        measured_xy = heading_vel if self.raw else lin[:, :2]
        xy_err = (cmd[:, :2] - measured_xy).square()
        yaw_err = (cmd[:, 2] - ang[:, 2]).square()
        upright = _exp(gravity[:, :2].square().sum(1), cfg["upright_sigma"]) * factor

        # Keep a gradient for the requested axis even when the other two targets
        # are zero. No full-credit branch for the stationary robot.
        target = env.maneuver_target
        speed = torch.where(env.turning_in_place_command, ang[:, 2], measured_xy[:, 1])
        if self.raw:
            self.axis_error = (speed - target).abs()
        follow = (speed * target.sign() / target.abs().clamp_min(1e-6)).clamp(0., 1.)
        tracking = (.5 + .5 * follow) * factor
        forces = env.contact_forces[:, env.wheel_body_indices]
        contacts = forces[:, :, 2] > cfg["min_contact_n"]
        values = self.gait.update(env, feet, contacts, follow)
        values.update(
            tracking_lin_x_vel=_exp(xy_err[:, 0], cfg["tracking_linx_sigma"]) * tracking,
            tracking_lin_y_vel=_exp(xy_err[:, 1], cfg["tracking_liny_sigma"]) * tracking,
            tracking_ang_vel=_exp(yaw_err, cfg["tracking_ang_sigma"]) * tracking,
            tracking_lin_xy_yaw_frame=_exp((cmd[:, :2] - heading_vel).square().sum(1),
                                           cfg["tracking_xy_sigma"]) * tracking,
            upright=upright,
            feet_distance_xy_exp=_exp(pose_err, cfg["stance_sigma"]) * factor,
            tracking_leg_length=_exp((env.base_height - cmd[:, 4]).square(), cfg["height_sigma_m"]) * factor,
            # Upstream survival contributes both inside Task and outside the mixer.
            survive=torch.ones_like(factor) if self.raw else 1. - env._reward_termination().float(),
        )

        # Compare leg excursions, not continuous wheel angles. Scale changes in
        # motor targets into the units used by the reference action penalties.
        delta = (env.actions - env.last_actions).reshape(-1, 4, 4)
        joint_rate = (delta[:, :, :3] * self.leg_scale).square().sum(dim=(1, 2))
        wheel_rate = (delta[:, :, 3] * self.wheel_scale).square().sum(1)
        legs = (env.dof_pos - env.default_dof_pos).reshape(-1, 4, 4)[:, :, :3]
        if self.raw:
            # In the Nezha URDF the hip axes point along +X on both sides. A
            # mirrored pose negates hip roll but keeps thigh and calf pitch.
            hip = (legs[:, ::2, 0] + legs[:, 1::2, 0]).square().sum(1)
            pitch = (legs[:, ::2, 1:] - legs[:, 1::2, 1:]).square().sum((1, 2))
            actions = env.actions.reshape(-1, 4, 4)[:, :, :3].abs() * self.leg_scale
            mirror = hip + pitch + (actions[:, ::2] - actions[:, 1::2]).square().sum((1, 2))
            mirror = mirror + (actions - actions.mean(1, keepdim=True)).square().mean(1).sum(1)
            symmetry = _exp(mirror, cfg["symmetry_sigma"])
            smooth = _exp(joint_rate + wheel_rate, cfg["smooth_sigma"])
        else:
            mirror = (legs[:, ::2].abs() - legs[:, 1::2].abs()).square().mean(dim=(1, 2))
            symmetry = _exp(mirror, cfg["symmetry_sigma"]) * factor
            smooth = _exp((joint_rate + wheel_rate) / env.actions.shape[1], cfg["smooth_sigma"]) * factor
        # Normalize by the actual per-axis URDF limits, especially for the wheels.
        change = (env.dof_vel - env.last_dof_vel) / env.dof_vel_limits.clamp_min(1e-6)
        effort = env.torques / env.torque_limits.clamp_min(1e-6)
        body_force = env.contact_forces[:, env.penalised_contact_indices].square().sum(dim=(1, 2))
        trip = (forces[:, :, :2].norm(dim=2) > 4. * forces[:, :, 2].abs()).any(dim=1)
        # The original velocity and actuator terms have no gravity gate.
        dynamic_factor = 1. if self.raw else factor
        values.update(
            smooth=smooth, symmetry=symmetry,
            lin_vel_z=_exp(lin[:, 2].square(), cfg["lin_vel_z_sigma"]) * dynamic_factor,
            ang_vel_xy=_exp(ang[:, :2].square().sum(1), cfg["ang_vel_xy_sigma"]) * dynamic_factor,
            collision=_exp(body_force, cfg["collision_sigma"]) * factor,
            dof_acc=_exp(change.square().mean(1), cfg["velocity_change_sigma"]) * dynamic_factor,
            dof_force=_exp(effort.square().mean(1), cfg["effort_sigma"]) * dynamic_factor,
            projected_gravity=upright,
            feet_stumble=(_exp(trip.float(), cfg["stumble_sigma"]) if self.raw else (~trip).float()) * factor,
            joint_action_rate=joint_rate,
            wheel_action_rate=wheel_rate,
        )
        return values

    def mix(self, values, progress):
        if self.raw:
            return self._genesis_mix(values, progress)
        # Replay v8_genesis_nezha with its original weighted means and per-second budget.
        cfg = self.cfg
        layers = {}
        for group, keys in cfg["layers"].items():
            contribution = 0.
            mass = 0.
            for name in keys:
                weight = self.weights[name]
                if name in cfg["middle_weights"] and progress < .5:
                    weight = 0. if progress < .2 else cfg["middle_weights"][name]
                contribution = contribution + values[name] * weight
                mass += weight
            layers[group] = contribution if group == "energy" else contribution / max(mass, 1e-9)
        mix = cfg["mix_weights"]
        k = .5 + .5 * progress
        budget = mix["task"] + k * (mix["style"] + mix["safety"])
        scale = self.dt * cfg["reward_rate"] / budget
        # Record actual signed contributions in the same units as other G12 rewards.
        for group in layers:
            weight = mix[group] if group == "task" else mix[group] * k
            layers[group] *= scale * (-weight if group == "energy" else weight)
        score = sum(layers.values())
        layers["positive_clip"] = (-score).clamp_min(0.)
        return score.clamp_min(0.), layers

    def _score(self, env):
        ramp = self.cfg["ramp_steps"]
        progress = min(1., env.common_step_counter / ramp) if ramp else 1.
        self.progress.fill_(progress)
        total, layers = self.mix(self.components(env), progress)
        if self.raw:
            turn = env.maneuver_active & env.turning_in_place_command
            lateral = env.maneuver_active & ~env.turning_in_place_command
            wobble = env.base_ang_vel[:, :2].square().sum(1)
            task_cap = self.cfg["output_scale"] * self.cfg["mix_weights"]["task"]
            capped = env.maneuver_active & (layers["task"] >= task_cap)
            # One reduction on device. Transfer totals only at the end of a rollout.
            self.rollout_sums.add_(torch.stack((
                turn, lateral, self.axis_error * turn, self.axis_error * lateral,
                wobble * env.maneuver_active, capped,
            )).sum(1))
            return total, layers
        # Regular G12 ordering: floor the continuous sum, then apply failure cost once.
        layers["termination"] = env._reward_termination() * (self.dt * self.cfg["termination_rate"])
        return total + layers["termination"], layers

    def pop_rollout_metrics(self):
        turns, lateral, yaw_error, lateral_error, wobble, capped = self.rollout_sums.tolist()
        self.rollout_sums.zero_()
        steps = turns + lateral
        if not steps:
            return {}
        metrics = {
            "Maneuver/ang_vel_xy_rms": math.sqrt(wobble / steps),
            "Maneuver/task_cap_fraction": capped / steps,
        }
        if turns:
            metrics["Maneuver/turn_yaw_mae"] = yaw_error / turns
        if lateral:
            metrics["Maneuver/lateral_mae"] = lateral_error / lateral
        return metrics


class ReferenceGenesisRewards(_ManeuverRewards):
    """Replay only: preserve the original per-step mixer in v8_genesis_maneuver snapshots."""

    def __init__(self, env):
        super().__init__(env)
        cfg, ref = self.cfg, env.rew_buf
        self.offsets = ref.new_tensor([0., math.pi, math.pi, 0.])
        self.stance = ref.new_tensor([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
        self.stance *= ref.new_tensor([cfg["stance_length"], cfg["stance_width"]]) / 2.
        self.phase = torch.zeros_like(ref)
        self.age = torch.zeros_like(ref, dtype=torch.long)
        self.contact_time = ref.new_zeros((env.num_envs, 4))
        self.air_time = torch.zeros_like(self.contact_time)
        self.leg_targets = torch.zeros_like(self.contact_time)
        self.target_indices = torch.tensor(cfg["leg_target_indices"], device=ref.device, dtype=torch.long)
        self.period = max(1, round(cfg["resampling_time_s"] / env.dt))
        # A separate random stream keeps v8 sampling and randomization unchanged.
        self.generator = torch.Generator(device=ref.device).manual_seed(torch.initial_seed())
        self.first_step = True

    def reset(self, ids, episode):
        super().reset(ids, episode)
        for buf in (self.age, self.phase, self.contact_time, self.air_time, self.leg_targets):
            buf[ids] = 0

    def _advance(self, env):
        # The reference runs the oscillator throughout the episode, including stops.
        draw = torch.empty_like(self.leg_targets).uniform_(*self.cfg["leg_length_range"], generator=self.generator)
        refresh = self.age.remainder(self.period) == 0
        self.leg_targets.copy_(torch.where(refresh[:, None], draw, self.leg_targets))
        self.age.add_(1)
        self.phase.add_(2 * math.pi * self.cfg["gait_freq"] * env.dt).remainder_(2 * math.pi)
        forces = env.contact_forces[:, env.wheel_body_indices]
        contacts = forces.norm(dim=-1) > 1.
        self.contact_time.add_(env.dt).mul_(contacts)
        self.air_time.add_(env.dt).mul_(~contacts)
        return forces, contacts

    def components(self, env, forces, contacts):
        """Unweighted registry values, including the two speed-gated sinusoid factors."""
        cfg = self.cfg
        cmd = env.commands
        lin, ang = env.base_lin_vel, env.base_ang_vel
        gravity = env.projected_gravity
        ceil = cfg["gravity_gate_ceil"]
        factor = (-gravity[:, 2]).clamp(0., ceil) / ceil
        moving = (lin[:, :2].norm(dim=1) > .1) | (ang[:, 2].abs() > .2)
        one = torch.ones_like(factor)
        needed = getattr(env, "obstacle_clearance_needed", None)
        gate = (torch.zeros_like(factor) if needed is None else
                torch.sigmoid((needed - cfg["obstacle_thr"]) / cfg["obstacle_kappa"]))

        # Reproduce the reference transform (-x, -y, +z, w), including its yaw sign.
        q = env.base_quat
        vel_xyz = torch.cat((-q[:, :2], q[:, 2:3]), dim=1)
        velocity = _rotate(vel_xyz, q[:, 3:4], env.root_states[:, 7:10])
        xy_err = (cmd[:, :2] - velocity[:, :2]).square()
        feet = _rotate(-q[:, None, :3], q[:, None, 3:4], env.feet_pos - _relative_base_position(env)[:, None])
        pose_err = (feet[:, :, :2] - self.stance).square().sum(dim=2).sum(dim=1)
        upright = _exp(gravity[:, :2].square().sum(1), cfg["upright_sigma"]) * factor
        leg_err = (env.dof_pos.index_select(1, self.target_indices) - self.leg_targets).square().sum(dim=1)
        time_err = ((self.contact_time - cfg["target_contact_time"]).square()
                    + (self.air_time - cfg["target_air_time"]).square()).sum(1)
        air = torch.where(moving, _exp(time_err, .1), one) * factor
        values = {
            "tracking_lin_x_vel": _exp(xy_err[:, 0], cfg["tracking_linx_sigma"]) * factor,
            "tracking_lin_y_vel": _exp(xy_err[:, 1], cfg["tracking_liny_sigma"]) * factor,
            "tracking_ang_vel": _exp((cmd[:, 2] - ang[:, 2]).square(), cfg["tracking_ang_sigma"]) * factor,
            "tracking_lin_xy_yaw_frame": _exp(xy_err.sum(1), .1) * factor,
            "upright": upright,
            "feet_distance_xy_exp": _exp(pose_err, cfg["stance_sigma"]) * factor,
            "feet_air_time": air,
            "tracking_leg_length": _exp(leg_err, cfg["tracking_leg_length_sigma"]) * factor,
            "survive": one,
        }

        # FL/FR/RL/RR each have three leg joints followed by the wheel.
        delta = (env.actions - env.last_actions).square().reshape(-1, 4, 4)
        joint_rate = delta[:, :, :3].sum(dim=(1, 2))
        wheel_rate = delta[:, :, 3].sum(1)
        dofs = env.dof_pos.reshape(-1, 4, 4)[:, :, :3]
        actions = env.actions.reshape(-1, 4, 4)[:, :, :3].abs()
        mirror = ((dofs[:, ::2] - dofs[:, 1::2]).square()
                  + (actions[:, ::2] - actions[:, 1::2]).square()).sum(dim=(1, 2))
        sync = (actions - actions.mean(1, keepdim=True)).square().mean(1).sum(1)
        sine = torch.sin(self.phase[:, None] + self.offsets)
        desired = .5 * (1. + sine)
        height = .5 + .5 * (feet[:, :, 2] / (cfg["gait_lift_amp"] + 1e-6)).clamp(-1., 1.)
        height_err = (height - desired).square().sum(1)
        timing_err = (contacts != (sine <= 0.)).float().sum(1)
        fl, fr, rl, rr = desired.unbind(1)
        same = _exp((fl - rr).square() + (fr - rl).square(), cfg["gait_same_sigma"])
        anti = _exp((fl - (1. - fr)).square() + (rr - (1. - rl)).square(), cfg["gait_anti_sigma"])
        gait_factor = .5 + .5 * gate
        values.update(
            smooth=_exp(joint_rate + wheel_rate, .5),
            symmetry=_exp(mirror + sync, cfg["symmetry_sigma"]),
            air_time_adjusted=torch.where(moving, air * (.2 + .8 * gate), one),
            sinusoid_foot_height=torch.where(moving, gait_factor * _exp(height_err, cfg["gait_height_sigma"]), one) * factor,
            sinusoid_contact_timing=torch.where(moving, gait_factor * _exp(timing_err, cfg["gait_contact_sigma"]), one) * factor,
            anti_phase_diagonal=torch.where(moving, (same * anti).clamp_min(1e-6).sqrt(), one),
        )

        # Match connect_plane_links: trunk, four thighs, four calves. Exclude the hips.
        body_force = env.contact_forces[:, env.trunk_body_index].square().sum(1)
        for indices in (env.platform_thigh_indices, env.platform_calf_indices):
            body_force = body_force + env.contact_forces[:, indices].square().sum(dim=(1, 2))
        acc = (env.dof_vel - env.last_dof_vel) / env.dt
        expect = cfg["expected_contact_num"]
        support = 1. - (contacts.sum(1) - expect).abs() / max(1, expect)
        trip = (forces[:, :, :2].norm(dim=2) > 4. * forces[:, :, 2].abs()).any(dim=1)
        values.update(
            lin_vel_z=_exp(lin[:, 2].square(), cfg["lin_vel_z_sigma"]),
            ang_vel_xy=_exp(ang[:, :2].norm(dim=1).square(), cfg["ang_vel_xy_sigma"]),
            collision=_exp(body_force, cfg["collision_sigma"]) * factor,
            dof_acc=_exp(acc.square().sum(1), cfg["dof_acc_sigma"]),
            dof_force=_exp(env.torques.square().sum(1), cfg["dof_force_sigma"]),
            projected_gravity=upright,
            feet_contact=torch.where(moving, support, one) * factor,
            feet_stumble=_exp(trip.float(), cfg["stumble_sigma"]) * factor,
            joint_action_rate=joint_rate,
            wheel_action_rate=wheel_rate,
        )
        return values

    def mix(self, values):
        return self._genesis_mix(values, self.progress, replay_first_step=self.first_step)

    def _score(self, env):
        forces, contacts = self._advance(env)
        total, layers = self.mix(self.components(env, forces, contacts))
        # Upstream updates after scoring. Its symmetric command bounds are initialized
        # at 0.8 of full range, so the normalized upper bounds are both 0.9.
        age = self.age.masked_fill(env.reset_buf.bool(), 0).float()
        survival = (age.mean() * env.dt / self.cfg["episode_length_s"]).clamp_max(1.)
        command = (1. + self.cfg["base_range"]) / 2.
        self.progress.copy_((survival + command) / 2.)
        self.first_step = False
        return total, layers
