"""CPU integration of v3 speed groups with archived Legbot v9 ordinary WF sampling."""

from copy import deepcopy

import pytest
import torch

from experiments.registry import clone_config, get_experiment, validate_experiment_revision
from legged_gym.terrains.legbot_commands import LegbotCommands
from rsl_rl.runners.on_policy_runner_cts import MoECTSOnPolicyRunner
from rsl_rl.utils.wf_curriculum import default_wf_command_config
from test_cts_runner import FakeVectorEnv, runner_config
from test_g12_course import actual_config_module, env, map_env, mixed, mixed_map_builder, robot
from test_g12_v9_rewards import LEGACY_TASK_NAMES, legbot_env, legbot_map, make_legbot_course, tick


pytestmark = pytest.mark.parametrize("mixed", [pytest.param("g12_v10", id="archived-legbot")], indirect=True)


def attach_sampler(e):
    e.max_episode_length_s = e.cfg.env.episode_length_s
    e.max_episode_length = round(e.max_episode_length_s / e.dt)
    e.episode_length_buf = torch.zeros(e.num_envs, dtype=torch.long)
    e.platform_resampling_steps = round(e.cfg.commands.platform_resampling_time / e.dt)
    e.legbot_commands = LegbotCommands(e)
    return e


def test_mixed_stairs_and_platforms_are_identical_with_matched_draws(legbot_map, actual_config_module):
    base = deepcopy(legbot_map)
    base.cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    get_experiment("g12_v10").configure_environment(base.cfg)
    base.command_ranges = {axis: getattr(base.cfg.commands.ranges, axis) for axis in base.command_ranges}
    e = attach_sampler(legbot_map)
    stairs, platforms = e.stair_course.is_stair, e.high_platform_mask
    ids = (stairs | platforms).nonzero(as_tuple=True)[0]
    assert e.cfg.commands.platform_resampling_time == base.cfg.commands.platform_resampling_time
    assert e.cfg.commands.standing_env_ratio == base.cfg.commands.standing_env_ratio == .15
    with torch.random.fork_rng(devices=[]):
        for seed in range(10):
            for course in (e, base):
                torch.manual_seed(seed)
                course._resample_commands(ids)
            torch.testing.assert_close(e.commands[ids], base.commands[ids], atol=0., rtol=0.)
    assert (e.commands[stairs, 1].abs() > .2).any() and (e.commands[stairs, 2].abs() > 0.).any()
    assert not e.commands[platforms, 1:3].any()
    assert torch.isinf(e.legbot_commands.time_left[ids]).all()


def test_wf_timer_and_v3_speed_groups_are_isolated_from_climbing(legbot_map):
    e = attach_sampler(legbot_map)
    wf = e.legbot_commands
    stairs, high = e.stair_course.is_stair, e.high_platform_mask
    ordinary = ~stairs & ~high
    ids = torch.arange(e.num_envs)
    # A finished G12 episode can have one more step than the nominal horizon.
    e.episode_length_buf[:] = e.max_episode_length + 1
    e._resample_commands(ids)
    assert (e.commands[:, 4] == .53).all()
    assert (wf.time_left[ordinary] == 5.).all()
    assert (e.commands[ordinary, 0].abs() >= .24).all()
    previous = e.commands.clone()
    e.episode_length_buf[:] = e.platform_resampling_steps
    torch.testing.assert_close(e._commands_due(), high)
    e._resample_commands(e._commands_due().nonzero(as_tuple=True)[0])
    torch.testing.assert_close(e.commands[~high], previous[~high])
    previous = e.commands.clone()
    e.episode_length_buf[:] = 125
    wf.time_left[ordinary] = e.dt
    e._update_wf_commands_after_reset()
    assert not torch.equal(e.commands[ordinary], previous[ordinary])
    torch.testing.assert_close(e.commands[~ordinary], previous[~ordinary])
    assert (wf.time_left[ordinary] == 5.).all()

    fast = ids < e.num_envs * .2
    for iteration in (0, 19999, 20000, 50000, 75000):
        e.common_step_counter = iteration * 24
        e._resample_commands(ids[ordinary])
        vx, vy, yaw = e.commands[:, :3].unbind(1)
        assert e.command_ranges["lin_vel_x"] == [-2., 2.]
        assert (wf.env_command_ranges["lin_vel_x"][fast & ordinary, 1] == 2.).all()
        assert (wf.env_command_ranges["lin_vel_x"][~fast & ordinary, 1] == 1.).all()
        assert (vx[ordinary & fast].abs() <= 2.).all() and (vx[ordinary & ~fast].abs() <= 1.).all()
        assert (vy[ordinary].abs() <= 1.).all() and (yaw[ordinary].abs() <= 2.).all()
        assert not vy[ordinary & fast & (vx.abs() >= 1.)].any()
        torch.testing.assert_close(wf.commands_xy_accumulation[ordinary], e.commands[ordinary, :2])
    torch.testing.assert_close(e.commands[~ordinary], previous[~ordinary])


def test_v3_tracking_gate_includes_stairs_excludes_platform_and_stops_at_three(legbot_env):
    e = attach_sampler(make_legbot_course(legbot_env))
    e.max_episode_length = 10
    ids = torch.arange(e.num_envs)
    assert e.get_critic_task_ids().tolist() == [2, 0, 1]
    # All three track perfectly, but only the stair uses v3's PPO reward.
    for _ in range(10):
        tick(e)
    rate = e.reward_scales["tracking_lin_vel"]
    gate = e.legbot_rewards.tracking_sum
    torch.testing.assert_close(gate, torch.full_like(gate, 10 * rate))
    assert e.episode_sums["tracking_lin_vel"][0] == 0.
    assert e.episode_sums["legbot_track_lin_vel_xy_exp"][0] == pytest.approx(.4)
    gate[2] = 0.
    sums = e.episode_sums
    for subset in (ids[:1], ids[1:], ids[2:]):
        e.update_command_curriculum(subset)
        assert e.command_ranges["lin_vel_x"] == [-2., 2.]
    for index in (0, 1):
        gate[index] = 7.9 * rate
        e.update_command_curriculum(ids)
        assert e.command_ranges["lin_vel_x"] == [-2., 2.]
        gate[index] = 10 * rate
    for speed in (2.2, 2.4, 2.6, 2.8, 3., 3.):
        e.update_command_curriculum(ids)
        assert e.command_ranges["lin_vel_x"] == pytest.approx([-speed, speed])
        assert e.command_ranges["lin_vel_y"] == [-1., 1.]
        assert e.command_ranges["ang_vel_yaw"] == [-2., 2.]
        assert e.legbot_commands.env_command_ranges["lin_vel_x"][:, 1].tolist() == pytest.approx([speed, 1., 1.])
        assert e.episode_sums is sums
    e.legbot_rewards.reset(ids[:1])
    torch.testing.assert_close(gate, torch.tensor([0., 10 * rate, 0.]))


def test_legbot_runner_restores_fast_range_before_first_draw(legbot_env, tmp_path):
    class SpeedEnv(FakeVectorEnv):
        def __init__(self):
            super().__init__()
            self.cfg = deepcopy(legbot_env.cfg)
            self.cfg.terrain.mesh_type = "plane"
            self.dt, self.device = .02, "cpu"
            self.command_ranges = deepcopy(legbot_env.command_ranges)
            self.commands = torch.zeros(self.num_envs, 5)
            self.high_platform_mask = torch.zeros(self.num_envs, dtype=torch.bool)
            attach_sampler(self)

        def reset(self):
            obs = super().reset()
            self.legbot_commands.reset(torch.arange(self.num_envs))
            return obs

    cfg = runner_config("moe")
    cfg["policy"].update(critic_task_count=3, critic_type="moe", critic_expert_num=8)
    cfg["runner"]["critic_task_names"] = LEGACY_TASK_NAMES
    runner = MoECTSOnPolicyRunner(SpeedEnv(), cfg)
    runner.env.command_ranges["lin_vel_x"] = [-2.6, 2.6]
    path = tmp_path / "v9_speed.pt"
    runner.save(path)
    resumed = MoECTSOnPolicyRunner(SpeedEnv(), cfg, resume_path=path)
    wf = resumed.env.legbot_commands
    assert wf.env_command_ranges["lin_vel_x"][:, 1].tolist() == pytest.approx([2.6, 2.6] + [1.] * 6)
    assert (wf.env_command_ranges["ang_vel_yaw"][:, 1] == 2.).all()


def test_archived_v9_uses_its_saved_stage_schedule_for_replay(legbot_map):
    e = legbot_map
    checkpoint = {"train_config": {"runner": {"experiment_key": "g12_v9",
                                              "experiment_revision": "legbot_terrain_tasks"}}}
    validate_experiment_revision("g12_v9", checkpoint, allow_archived=True)
    with pytest.raises(ValueError, match="earlier revision"):
        validate_experiment_revision("g12_v9", checkpoint)
    e.cfg.commands.curriculum_profile = "legbot_terrain_tasks"
    settings = default_wf_command_config()
    limits = settings["terrain_max_command_ranges"]
    limits["high_platform"] = e.cfg.commands.wf_settings["terrain_max_command_ranges"]["high_platform"]
    for kind in ("smooth_slope", "gravel", "rubble"):
        limits[kind] = dict(limits["rough_slope"])
    e.cfg.commands.wf_settings = settings
    e.command_ranges.update(lin_vel_x=[-.5, .5], lin_vel_y=[-.5, .5], ang_vel_yaw=[-1., 1.])
    wf = attach_sampler(e).legbot_commands
    ids = torch.arange(e.num_envs)
    ordinary = ~e.stair_course.is_stair & ~e.high_platform_mask
    for iteration, bounds in [(19999, (.5, .5, 1.)), (20000, (1., 1., 1.5)),
                              (50000, (2., 1., 2.)), (75000, (3., 1., 3.14))]:
        e.common_step_counter = iteration * 24
        e._resample_commands(ids[ordinary])
        limits = torch.stack([wf.env_command_ranges[k][:, 1]
                              for k in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")], dim=1)
        flat = (e.terrain_types == 0) & (e.terrain_levels == 0)
        other = ordinary & ~flat
        torch.testing.assert_close(limits[flat], torch.tensor([bounds]))
        expected = torch.minimum(torch.tensor(bounds), torch.tensor([1.5, 1., 1.5]))
        torch.testing.assert_close(limits[other], expected.expand_as(limits[other]))
        assert (e.commands[ordinary, :3].abs() <= limits[ordinary] + 2e-6).all()
        e.update_command_curriculum(ids)
        assert e.command_ranges["lin_vel_x"] == [-bounds[0], bounds[0]]
    # Promotion and demotion on the same smooth-slope column switch the flat ceiling.
    for level, vx in ((1, 1.5), (0, 3.)):
        e.terrain_levels[0] = level
        e._resample_commands(ids[:1])
        assert wf.env_command_ranges["lin_vel_x"][0, 1] == vx


def test_legbot_turns_come_from_zero_translation_and_lateral_is_not_reserved(legbot_env):
    e = legbot_env
    e.cfg.terrain.mesh_type = "plane"
    e.num_envs = n = 32768
    e.high_platform_mask = torch.zeros(n, dtype=torch.bool)
    e.commands = torch.zeros(n, 5)
    attach_sampler(e)
    wf = e.legbot_commands
    ids = torch.arange(n)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        for iteration, zero in ((0, 0.), (750, .075), (1500, .15)):
            e.common_step_counter = iteration * 24
            e._resample_commands(ids)
            vx, vy, yaw = e.commands[:, :3].unbind(1)
            stopped_xy = (vx == 0.) & (vy == 0.)
            pure_yaw = stopped_xy & (yaw != 0.)
            assert wf.zero_command_prob == pytest.approx(zero)
            assert stopped_xy.float().mean() == pytest.approx(zero, abs=.007)
            assert pure_yaw.float().mean() == pytest.approx(.2 * zero, abs=.004)
            assert (yaw[pure_yaw].abs() == 2.).all()
            assert wf.last_is_limit_vel.float().mean() == pytest.approx(.2, abs=.007)
            assert not ((vx == 0.) & (vy != 0.)).any()
            assert (vy.abs() > vx.abs()).float().mean() > .25
            assert (vy > .3).any() and (vy < -.3).any()
            fast = ids < n * .2
            assert (vx[fast].abs() > 1.5).any() and (vx[~fast].abs() <= 1.).all()
            assert not vy[fast & (vx.abs() >= 1.)].any()
            assert (vy[~fast & wf.last_is_limit_vel].abs() == 1.).all()
            torch.testing.assert_close(wf.commands_xy_accumulation, e.commands[:, :2])
        first = e.commands.clone()
        limited = wf.last_is_limit_vel.clone()
        wf.resample(ids)
        repeated = limited & wf.last_is_limit_vel
        assert repeated.any()
        torch.testing.assert_close(e.commands[repeated, :3], -first[repeated, :3])
        # No remaining time for a stop, even with the zero-command schedule saturated.
        e.episode_length_buf.fill_(e.max_episode_length)
        wf.commands_xy_accumulation.zero_()
        wf.resample(ids)
        assert e.commands[:, :2].norm(dim=1).min() > .2
