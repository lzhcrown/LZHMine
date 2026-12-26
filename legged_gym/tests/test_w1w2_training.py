"""Exercise G7 v1's training loop components on tensor states without PhysX."""
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from experiments.g7_v1.config import configure_environment
from experiments.g12_v3.config import configure_environment as configure_braking_experiment
from experiments.registry import clone_config
from rsl_rl.utils import cts_observations as obs
from test_cts_experiments import actual_config_module
from test_dreamwaq_cts_training_rules import load_classes
from test_platform_rewards import robot


@pytest.fixture
def env(robot, actual_config_module):
    base_cls = type(robot).__base__
    cts_cls = load_classes(
        "envs/nezha/nezha_moe_cts_env.py", NezhaRobot=type(robot), torch=torch, UNIFIED_PROFILE=obs.UNIFIED_PROFILE,
        contact_history_features=obs.contact_history_features, normalize_height_command=obs.normalize_height_command,
        build_privileged_observations=obs.build_privileged_observations, build_proprioception=obs.build_proprioception,
    )["NezhaMoECTSEnv"]
    rewards = load_classes("envs/nezha/w1w2_rewards.py", torch=torch)["W1W2Rewards"]
    cls = load_classes("envs/nezha/w1w2_env.py", NezhaMoECTSEnv=cts_cls, W1W2Rewards=rewards,
                       LeggedRobot=base_cls, torch=torch, math=math)["W1W2NezhaEnv"]
    env = cls.__new__(cls)
    env.__dict__.update(vars(robot))
    env.cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    configure_environment(env.cfg)
    env.commands = torch.zeros(env.num_envs, 5)
    env.projected_gravity = torch.tensor([[0., 0., -1.]]).repeat(env.num_envs, 1)
    env.command_ranges = {axis: getattr(env.cfg.commands.ranges, axis)
                          for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw", "range_height")}
    env.cfg.domain_rand.push_robots = env.cfg.domain_rand.disturbance = False
    env.stair_course = None
    env.num_height_points = 187
    env.cfg.terrain.mesh_type = "plane"
    env.common_step_counter = 1
    return env


def test_default_clearance_command(env):
    target = env.cfg.rewards.base_height_target
    assert target == .52
    assert env.cfg.env.observation_config["height_command"]["default_m"] == target


@pytest.mark.parametrize("previous_threshold_rule", [False, True], ids=["current", "archived"])
def test_v3_stop_command_wheel_penalty_across_horizontal_speeds(env, previous_threshold_rule):
    configure_braking_experiment(env.cfg)
    if previous_threshold_rule:
        del env.cfg.rewards.wheel_stop_penalty_all_speeds
        env.cfg.rewards.wheel_stop_speed_threshold = .1
        env.cfg.rewards.scales.wheel_vel_penalty = -.04
    slow_stop_cost = 0. if previous_threshold_rule else 10.
    # Command seen by the Actor, actual body speed, expected sum of |wheel rates|.
    cases = [
        ((0., 0., 0.), (0., -.11), 10.),
        ((0., 0., 0.), (.08, .08), 10.),
        ((0., 0., 0.), (.6, 0.), 10.),
        ((0., 0., 0.), (.1, 0.), slow_stop_cost),
        ((0., 0., 0.), (0., .09), slow_stop_cost),
        ((0., 0., 0.), (0., 0.), slow_stop_cost),
        ((.6, 0., 0.), (.6, 0.), 1.),
        ((0., 0., .3), (0., 0.), 1.),
        ((0., 0., .05), (0., 0.), 10.),  # original low-command rolling rule
    ]
    n = len(cases)
    env.commands = torch.zeros(n, 5)
    env.commands[:, :3] = torch.tensor([cmd for cmd, _, _ in cases])
    env.commands[:, 4] = .53
    env.base_lin_vel = torch.ones(n, 3)  # vertical velocity must not trigger braking
    env.base_lin_vel[:, :2] = torch.tensor([vel for _, vel, _ in cases])
    env.wheel_indices = [3, 7, 11, 15]
    env.wheel_body_indices = [0, 1, 2, 3]
    env.dof_vel = torch.zeros(n, 16)
    env.dof_vel[:, env.wheel_indices] = torch.tensor([-1., 2., -3., 4.])
    env.contact_forces = torch.zeros(n, 4, 3)
    env.contact_forces[:, 1:, 2] = 2.
    env.reward_scales = {"wheel_vel_penalty": env.cfg.rewards.scales.wheel_vel_penalty}
    env.actions = torch.zeros_like(env.dof_vel)
    env._store_actions(env.actions.clone())
    env.commands[:, :3] = 1.  # next command was sampled before evaluating the current action
    rates = env._reward_wheel_vel_penalty() * env.reward_scales["wheel_vel_penalty"]
    weight = -.04 if previous_threshold_rule else -.03
    torch.testing.assert_close(rates, weight * torch.tensor([cost for _, _, cost in cases]))
    env.dof_vel.zero_()
    torch.testing.assert_close(env._reward_wheel_vel_penalty(), torch.zeros(n))


def test_stair_commands_hold_across_resampling_and_plane_clearance(env):
    env.num_envs = 4096
    n = env.num_envs
    env.commands = torch.zeros(n, 5)
    env.root_states = torch.zeros(n, 13)
    env.root_states[:, 2] = .48
    stairs = torch.arange(n) % 2 == 0
    env.stair_course = SimpleNamespace(is_stair=stairs, update=Mock())
    # The ordinary slots still draw broad commands; stair movement samples
    # follow their own speed range, direction mix and height distribution.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(10)
        env._resample_commands(torch.arange(n))
    stair = env.commands[stairs]
    standing = stair[:, :3].norm(dim=1) == 0
    moving = stair[~standing]
    assert .11 < standing.float().mean() < .19
    target = env.cfg.rewards.base_height_target
    assert (stair[standing, 4] == target).all()
    assert moving[:, :2].norm(dim=1).amin() >= .3
    assert moving[:, :2].norm(dim=1).amax() <= .8
    assert .7 < (moving[:, 4] == target).float().mean() < .8
    assert (env.commands[~stairs, :2].norm(dim=1) > 1.).any()
    snapshot = env.commands.clone()
    env.episode_length_buf = torch.full((n,), int(env.cfg.commands.resampling_time / env.dt))
    env._post_physics_step_callback()
    torch.testing.assert_close(env.commands[stairs], snapshot[stairs])
    assert not torch.equal(env.commands[~stairs], snapshot[~stairs])
    env.stair_course.update.assert_called_once()
    env.stair_course = None
    env._post_physics_step_callback()
    assert (env.base_height == .48).all()
    assert torch.count_nonzero(env.measured_heights) == 0


def test_grade_finished_command_before_resampling_and_do_not_regrade_empty_episodes(env):
    env.init_done = True
    env.max_episode_length, env.max_episode_length_s = 1000, 20.
    env.episode_length_buf = torch.tensor([1000, 1000, 0])
    env.extras = {}
    env.episode_sums = {}
    env.terrain.env_length = 8.
    env.max_terrain_level = 7
    env.terrain_levels = torch.tensor([3, 3, 3])
    env.terrain_types = torch.arange(3)
    env.terrain_origins = torch.zeros(7, 3, 3)
    env.env_origins = torch.zeros(3, 3)
    env.root_states[:, 0] = torch.tensor([4.01, 2., 2.])
    env.commands[:, 0] = 1.
    env.cfg.commands.standing_env_ratio = 1.
    env.contact_forces = torch.zeros(3, 4, 3)
    env.termination_contact_indices = [0]
    env.platform_tiles = None
    env.obs_buf = torch.zeros(3, 232)
    env.privileged_obs_buf = None
    env.physics_dof_vel = env.dof_vel = torch.zeros(3, 16)
    for key in ("actions", "last_last_actions", "last_actions", "last_dof_vel", "joint_pos_target",
                "last_joint_pos_target", "last_last_joint_pos_target", "dof_acc", "torques"):
        setattr(env, key, torch.zeros(3, 16))
    for key in ("reset_buf", "fail_buf", "envs_steps_buf", "time_out_buf"):
        setattr(env, key, torch.zeros(3))
    env.last_contacts = torch.ones(3, 4, dtype=torch.bool)
    env.feet_air_time = env.wheel_contact_history = torch.zeros(3, 4)
    env.observation_history = Mock()
    for key in ("_randomize_dof_props", "_refresh_actor_dof_props", "_reset_dofs",
                "_reset_root_states", "_refresh_base_kinematics"):
        setattr(env, key, Mock())
    env.reset_idx(torch.arange(3))
    # Slot 1 is downgraded for falling short of its OLD nonzero command.
    assert env.terrain_levels.tolist() == [4, 2, 3]
    assert not env.commands[:, :3].any() and (env.commands[:, 4] == env.cfg.rewards.base_height_target).all()
    assert not env.last_contacts.any()
    env.reset_idx(torch.arange(3))
    assert env.terrain_levels.tolist() == [4, 2, 3]


def test_only_stair_rows_use_supported_flight_grade(env):
    env.init_done = True
    env.terrain.env_length = 8.
    env.max_episode_length_s, env.max_terrain_level = 20., 7
    env.terrain_levels, env.terrain_types = torch.tensor([3, 3, 3]), torch.arange(3)
    env.terrain_origins = torch.zeros(7, 3, 3)
    env.env_origins = torch.zeros(3, 3)
    env.episode_length_buf = torch.full((3,), 1000)
    env.root_states[:, 0] = 4.01
    env.commands[:, 0] = 1.
    env.contact_forces = torch.zeros(3, 4, 3)
    env.termination_contact_indices = [0]
    env.contact_forces[0, 0, 2] = 2.
    env.projected_gravity[:, 2] = torch.tensor([-1., -.75, -1.])
    env.stair_course = SimpleNamespace(is_stair=torch.tensor([False, True, False]),
                                       stair_levels=Mock(return_value=torch.tensor([0, 2, 0])))
    env._update_terrain_curriculum(torch.arange(3))
    assert env.stair_course.stair_levels.call_args.args[1].tolist() == [True, True, False]
    assert env.terrain_levels.tolist() == [2, 2, 4]


def test_height_command_enters_full_policy_history_and_privileged_input(env):
    env.observation_config = env.cfg.env.observation_config
    env.add_noise = env.uses_skill_id = False
    env._update_platform_heading_command = Mock()
    env.observation_history = obs.CTSObservationHistory(3, env.observation_config)
    env.num_privileged_obs = env.cfg.env.num_privileged_obs
    env.current_obs = torch.zeros(3, 58)
    env.obs_buf = torch.zeros(3, 232)
    env.privileged_obs_buf = torch.zeros(3, 296)
    env.base_lin_vel = env.base_ang_vel = torch.zeros(3, 3)
    env.dof_pos = env.default_dof_pos = env.dof_vel = torch.zeros(3, 16)
    env.actions = env.dof_acc = env.torques = torch.zeros(3, 16)
    env.wheel_contact_history = torch.zeros(3, 3, 4, 3)
    env.measured_heights = torch.zeros(3, 187)
    env.commands[:, 4] = torch.tensor([.40, .51, .62])
    env.compute_observations()
    expected = torch.tensor([-1., 0., 1.])
    torch.testing.assert_close(env.current_obs[:, -1], expected)
    torch.testing.assert_close(env.obs_buf[:, -4:], expected[:, None].expand(-1, 4))
    torch.testing.assert_close(env.privileged_obs_buf[:, -1], expected)
    torch.testing.assert_close(env.compute_termination_observations(torch.tensor([0, 2]))[:, -1],
                               torch.tensor([-1., 1.]))
