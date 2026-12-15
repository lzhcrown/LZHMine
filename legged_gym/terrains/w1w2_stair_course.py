"""W1W_2 per-wheel landing rewards and supported flight completion for Nezha."""
import math

import numpy as np
import torch

from legged_gym.evaluation.geometry import wheel_geometry_from_cfg
from legged_gym.terrains.w1w2 import STEP_WIDTH, LANDING_WIDTH
from legged_gym.terrains.wf import terrain_reference_level_count


class StairCourse:
    """One episode's high-water marks, in risers outward from the spawn landing."""

    def __init__(self, env):
        self.env = env
        device = env.device
        cfg = env.cfg.terrain
        names = env.terrain.tile_types
        commands = getattr(env.cfg, "commands", None)
        terrain_types = getattr(commands, "maneuver_terrain_types", None)
        flat_only = getattr(commands, "maneuver_flat_rough_only", False)
        if terrain_types is not None or flat_only:
            if flat_only:
                # Replay the earlier v1 restriction to zero grade and uneven ground.
                level = np.isin(names, ("smooth_slope", "rough_slope")) & (env.terrain.difficulties == 0.)
                allowed = level | np.isin(names, ("flat", "rough", "gravel", "rubble"))
            else:
                allowed = np.isin(names, terrain_types)
            self.maneuver_tiles = torch.as_tensor(allowed, device=device)
            # The ordinary grid ends before the platform map and its padded curriculum rows.
            rows = terrain_reference_level_count(cfg, "stairs_up")
            cols = getattr(cfg, "ordinary_num_cols", cfg.num_cols)
            self.maneuver_ground = torch.as_tensor(np.pad(allowed[:rows, :cols], 1), device=device)
        directions = np.where(names == "stairs_up", 1., np.where(names == "stairs_down", -1., 0.))
        self.tile_direction = torch.as_tensor(directions, dtype=torch.float, device=device)
        self.tile_height = torch.as_tensor(env.terrain.stair_heights, dtype=torch.float, device=device)
        self.required_steps = torch.as_tensor(cfg.required_stair_steps, device=device)
        geometry = wheel_geometry_from_cfg(env.cfg)
        wheel_radius = dict(zip(geometry["wheel_names"], geometry["radii"]))
        self.radii = torch.tensor([wheel_radius[name] for name in env.cfg.asset.feet_names], device=device)

        # Match the integer grid used by Gym's pyramid_stairs_terrain.
        pixels = int(cfg.terrain_length / cfg.horizontal_scale)
        width = int(STEP_WIDTH / cfg.horizontal_scale)
        self.risers = math.ceil((pixels - int(LANDING_WIDTH / cfg.horizontal_scale)) / (2 * width))
        self.step_width = width * cfg.horizontal_scale
        self.platform_half = (pixels / 2 - self.risers * width) * cfg.horizontal_scale
        self.edges = self.platform_half + torch.arange(self.risers, device=device) * self.step_width

        self.direction = self.tile_direction[env.terrain_levels, env.terrain_types]
        self.height = self.tile_height[env.terrain_levels, env.terrain_types]
        self.is_stair = self.direction != 0
        self.best = torch.zeros(env.num_envs, device=device)
        self.wheel_best = torch.zeros(env.num_envs, 4, device=device)
        self.progress_reward = torch.zeros_like(self.best)
        self.requested_distance = torch.zeros_like(self.best)
        self.moving_time = torch.zeros_like(self.best)
        self.relief = torch.zeros_like(self.best)
        self.ground_span = torch.zeros_like(self.best)
        self.last_promoted = torch.zeros_like(self.is_stair)
        self.last_demoted = torch.zeros_like(self.is_stair)
        self.last_failed = torch.zeros_like(self.is_stair)

    def maneuver_allowed(self, ids):
        """Check both the newly assigned level and the tile under the body at resampling."""
        e = self.env
        assigned = self.maneuver_tiles[e.terrain_levels[ids], e.terrain_types[ids]]
        # World origin is the first ordinary tile's lower corner. The padded edge rejects
        # coordinates outside the ordinary grid, including the gap before the platforms.
        x, y = e.root_states[ids, :2].unbind(1)
        row = (x / e.cfg.terrain.terrain_length).floor().long() + 1
        col = (y / e.cfg.terrain.terrain_width).floor().long() + 1
        rows, cols = self.maneuver_ground.shape
        return assigned & self.maneuver_ground[row.clamp_(0, rows - 1), col.clamp_(0, cols - 1)]

    def reset(self, ids):
        tiles = (self.env.terrain_levels[ids], self.env.terrain_types[ids])
        self.direction[ids] = self.tile_direction[tiles]
        self.is_stair[ids] = self.direction[ids] != 0
        self.height[ids] = self.tile_height[tiles]
        for value in (self.best, self.wheel_best, self.progress_reward, self.requested_distance,
                      self.moving_time, self.relief, self.ground_span):
            value[ids] = 0.

    def update(self):
        e = self.env
        cfg = e.cfg.terrain
        threshold = e.cfg.rewards.reward_command_threshold
        # The callback may have sampled the next command before grading this step.
        commands = getattr(e, "_executed_commands", e.commands)
        speed = commands[:, :2].norm(dim=1)
        moving = commands[:, :3].norm(dim=1) > threshold
        if getattr(e, "maneuver_active", None) is not None:
            moving = e._include_maneuver_motion(moving)
        self.requested_distance.add_(speed * e.dt)
        self.moving_time.add_(moving * e.dt)

        # Each collision cylinder in the Nezha URDF is centred on its wheel link.
        wheels = e.rigid_body_states.view(e.num_envs, e.num_bodies, 13)[:, e.wheel_body_indices, :3]
        grid = ((wheels[:, :, :2] + cfg.border_size) / cfg.horizontal_scale).long()
        x = grid[:, :, 0].clamp(0, e.height_samples.shape[0] - 1)
        y = grid[:, :, 1].clamp(0, e.height_samples.shape[1] - 1)
        ground = e.height_samples[x, y].float() * cfg.vertical_scale
        contact = e.contact_forces[:, e.wheel_body_indices, 2] > 1.
        self.wheel_clearance = wheels[:, :, 2] - ground - self.radii
        grounded = (self.wheel_clearance.abs() < .045) & contact
        supported = grounded.sum(1) >= 3
        stable = (-e.projected_gravity[:, 2] > .85) & (e.base_ang_vel.norm(dim=1) < 1.5)
        self.ground_span.copy_(ground.amax(1) - ground.amin(1))
        span_relief = ((self.ground_span - .03) / .17).clamp(0., 1.) * (moving & stable & supported)

        radial = (wheels[:, :, :2] - e.env_origins[:, None, :2]).abs().amax(2)
        steps = torch.round((ground - e.env_origins[:, None, 2]) * self.direction[:, None] / self.height[:, None])
        boundary = self.platform_half + (steps - 1) * self.step_width
        matching = ((steps >= 1) & (steps <= self.risers) & (radial < cfg.terrain_length / 2)
                    & (radial >= boundary - cfg.horizontal_scale)
                    & (radial <= boundary + self.step_width + cfg.horizontal_scale))
        active = (speed > threshold) & stable & self.is_stair
        landed = grounded & matching & active[:, None]
        gain = (steps - self.wheel_best).clamp_min(0.) * landed
        self.wheel_best.add_(gain)
        self.progress_reward.copy_(gain.mean(1) / e.dt)

        # Promotion requires the whole body and wheels to pass the milestone.
        milestone = self.wheel_best.amin(1)
        body_gain = (e.root_states[:, 2] - e.env_origins[:, 2] - commands[:, 4]) * self.direction
        body_radius = (e.root_states[:, :2] - e.env_origins[:, :2]).abs().amax(1)
        complete = (active & supported & (steps.amin(1) >= milestone)
                    & (body_gain >= milestone * self.height - .10)
                    & (body_radius >= self.platform_half + (milestone - 1) * self.step_width)
                    & (body_radius <= cfg.terrain_length / 2 + .5))
        torch.maximum(self.best, milestone * complete, out=self.best)

        near_edge = (radial[:, :, None] - self.edges).abs().amin((1, 2)) < .14
        edge_relief = (self.height / .20).clamp(0., 1.) * (active & near_edge & supported)
        torch.maximum(span_relief, edge_relief, out=self.relief)

    def stair_levels(self, ids, failed):
        e = self.env
        levels = e.terrain_levels[ids]
        practiced = self.requested_distance[ids] >= 2.
        completed = self.best[ids] >= self.required_steps[levels]
        mature = e.episode_length_buf[ids] * e.dt >= .8 * e.max_episode_length_s
        up = practiced & completed & mature & ~failed
        down = practiced & (failed | ((self.best[ids] < 1) & ~completed)) & ~up
        last_level = min(e.max_terrain_level, len(self.required_steps)) - 1
        level_counts = getattr(e, "terrain_level_counts", None)
        if level_counts is not None:
            last_level = (level_counts[ids] - 1).clamp_max(last_level)
        self.last_promoted[ids] = up & (levels < last_level)
        self.last_demoted[ids] = down & (levels > 0)
        self.last_failed[ids] = failed
        return (levels + up.long() - down.long()).clamp_min(0).clamp_max(last_level)

    def stall_penalty(self):
        e = self.env
        speed = e.commands[:, :2].norm(dim=1)
        directed_speed = (e.base_lin_vel[:, :2] * e.commands[:, :2]).sum(1) / speed.clamp_min(.1)
        near_steps = (e.root_states[:, :2] - e.env_origins[:, :2]).abs().amax(1) > self.platform_half - .5
        active = self.is_stair & (speed > .1) & near_steps & (self.moving_time > 1.)
        return ((.5 * speed - directed_speed) / speed.clamp_min(.1)).clamp(0., 1.) * active
