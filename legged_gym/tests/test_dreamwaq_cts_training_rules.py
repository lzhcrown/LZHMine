"""Run Dreamwaq CTS reward, heading and curriculum calculations without native Gym."""
import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from test_platform_rewards import robot
from test_dreamwaq_dynamics import dynamics


def load_classes(filename, **namespace):
    path = Path(__file__).parents[1] / filename
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace


@pytest.fixture
def dreamwaq(robot, dynamics):
    namespace = load_classes("envs/nezha/dreamwaq_cts_env.py",
                             DreamwaqDynamicsMixin=type(dynamics).__bases__[0], NezhaMoECTSEnv=type(robot),
                             LeggedRobot=type(robot).__base__)
    env = namespace["DreamwaqCTSNezhaEnv"].__new__(namespace["DreamwaqCTSNezhaEnv"])
    env.__dict__.update(vars(dynamics))
    env.cfg.rewards.platform_reward_profile = "dreamwaq_cts"
    env.cfg.commands = SimpleNamespace(curriculum=True, heading_command=True, resampling_time=10., max_curriculum=1.25,
                                       highplatform={"lin_vel_x_pos": [0., 1.], "lin_vel_y": [0., 0.],
                                                     "heading": [0., 0.], "max_heading_error": .5236})
    env.command_ranges = {"lin_vel_x": [-1., 1.], "lin_vel_y": [-.8, .8], "heading": [-3.14, 3.14]}
    env.commands = torch.zeros(3, 4)
    env.platform_scales = {"run_still": -.15 * env.dt, "highplatform_yaw": -3.5 * env.dt}
    return env


def test_ordinary_and_platform_both_receive_signed_m20_costs(dreamwaq):
    env = dreamwaq
    env.cfg.rewards.soft_dof_vel_limit = .95
    env.dof_vel_limits = torch.ones(16)
    env.dof_vel = torch.zeros(3, 16)
    env.wheel_indices = [3, 7, 11, 15]
    env.dof_vel[:, env.wheel_indices] = 10.
    torch.testing.assert_close(env._reward_dof_vel(), torch.full((3,), 4.))
    torch.testing.assert_close(env._reward_dof_vel_limits(), torch.full((3,), 4.))
    env.default_dof_pos = torch.zeros(1, 16)
    env.dof_pos = torch.zeros(3, 16)
    env.dof_pos[:, :2] = torch.tensor([3., 4.])
    env.commands[:, 0] = .5
    env.commands[:, 3] = .3
    env.reward_scales = env.platform_scales
    env.reward_names = list(env.reward_scales)
    env.reward_functions = [getattr(env, "_reward_" + n) for n in env.reward_names]
    env.episode_sums = {n: torch.zeros(3) for n in env.reward_names}
    env.rew_buf = torch.zeros(3)
    env.compute_reward()
    # Identical motion incurs the same 12-leg L2 term and no positive-only clipping.
    # Only the platform slots receive the heading cost.
    expected = torch.full((3,), -.15 * 5)
    expected[env.high_platform_mask] -= 3.5 * .3 ** 2
    torch.testing.assert_close(env.rew_buf, env.dt * expected)


def test_heading_feedback_reset_threshold_and_fixed_command(dreamwaq):
    env = dreamwaq
    env.cfg.domain_rand = SimpleNamespace(push_robots=False)
    env.cfg.terrain.measure_heights = False
    env.episode_length_buf = torch.ones(3, dtype=torch.long)
    env.max_episode_length = 1000
    env.commands[:, 3] = torch.tensor([.9, .5, .6])
    env._post_physics_step_callback()
    torch.testing.assert_close(env.commands[:, 2], torch.tensor([.45, .25, .3]))
    # Observation building after reset must not run G12's WF-only heading logic.
    env._update_platform_heading_command()
    torch.testing.assert_close(env.commands[:, 2], torch.tensor([.45, .25, .3]))
    env.contact_forces = torch.zeros(3, 4, 3)
    env.termination_contact_indices = []
    env.feet_pos = torch.zeros(3, 4, 3)
    env.time_out_buf = torch.zeros(3, dtype=torch.bool)
    env.reset_buf = torch.zeros_like(env.time_out_buf)
    env.check_termination()
    assert env.reset_buf.tolist() == [False, False, True]
    env.feet_pos[0, :, 2] = 1.
    env.episode_length_buf[1] = 1001
    env.check_termination()
    assert env.reset_buf.all()
    assert env.time_out_buf.tolist() == [False, True, False]
    env.cfg.commands.curriculum = env.cfg.commands.heading_command = False
    env.command_ranges.update(lin_vel_x=[.05, .05], lin_vel_y=[0., 0.], ang_vel_yaw=[-.4, -.4])
    env.episode_length_buf[:] = 500
    env._post_physics_step_callback()
    torch.testing.assert_close(env.commands[:, :3], torch.tensor([[.05, 0., -.4]]).repeat(3, 1))


def test_curriculum_uses_final_command_and_source_sampling_ranges(dreamwaq):
    env = dreamwaq
    env.terrain.env_length = 8.
    env.env_origins = torch.zeros(3, 3)
    env.root_states[:, 0] = torch.tensor([4., 4.01, 2.])
    env.max_episode_length_s = 20.
    env.commands[:, 0] = torch.tensor([0., 1., .5])
    ids = torch.arange(3)
    up, down = env._terrain_move_masks(ids)
    assert up.tolist() == [False, True, False]
    assert down.tolist() == [False, False, True]
    n = 4096
    env.commands = torch.zeros(n, 4)
    env.high_platform_mask = torch.arange(n) % 2 == 0
    env.command_ranges["lin_vel_x"] = [-1.25, 1.25]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(10)
        env._resample_commands(torch.arange(n))
    flat, pit = env.commands[~env.high_platform_mask], env.commands[env.high_platform_mask]
    assert (flat[:, 0].abs() <= 1.).all() and flat[:, 0].min() < -.9
    assert (flat[:, :2].norm(dim=1) == 0.).any()
    assert (flat[:, :2].norm(dim=1) > .2).any()
    assert not ((flat[:, :2].norm(dim=1) > 0.) & (flat[:, :2].norm(dim=1) <= .2)).any()
    assert (pit[:, 0] >= 0.).all() and (pit[:, 0] < 1.).all()
    assert ((pit[:, 0] > 0.) & (pit[:, 0] < .1)).any()
    assert not pit[:, [1, 3]].any()


def test_play_keeps_fixed_course_and_commands_with_training_dynamics(dreamwaq, robot):
    namespace = load_classes("scripts/_play_env.py", torch=torch, gymtorch=SimpleNamespace(unwrap_tensor=lambda x: x),
                             NezhaMoECTSEnv=type(robot), DreamwaqCTSNezhaEnv=type(dreamwaq))
    play = namespace["DreamwaqStudentPlayEnv"]
    env = play.__new__(play)
    env.__dict__.update(vars(dreamwaq))
    env.cfg.commands.curriculum = env.cfg.commands.heading_command = False
    env.command_ranges.update(lin_vel_x=[.05, .05], lin_vel_y=[0., 0.], ang_vel_yaw=[.2, .2])
    env.cfg.terrain.measure_heights = False
    env.cfg.domain_rand.push_interval = env.common_step_counter = 200
    env.episode_length_buf = torch.full((3,), 500)
    env._post_physics_step_callback()
    torch.testing.assert_close(env.commands[:, :3], torch.tensor([[.05, 0., .2]]).repeat(3, 1))
    assert env.root_states[0, 7:9].abs().sum() > 0
    assert not env.root_states[env.high_platform_mask, 7:13].any()
    env._randomize_dof_props(torch.arange(3))
    assert env.Kp_factors[0].unique().numel() > 1

    env.traversal = Mock()
    env.course_mask = torch.tensor([False, True, True])
    env.course_spawn = torch.tensor([[0., 0.], [1., 2.], [3., 4.]])
    env.base_init_state = torch.tensor([0., 0., .6, 0., 0., 0., 1., 0., 0., 0., 0., 0., 0.])
    env._reset_root_states(torch.tensor([1, 2]))
    torch.testing.assert_close(env.root_states[1:, :2], env.course_spawn[1:])
    assert not env.root_states[1:, 7:13].any()

    # A large platform heading error can terminate M20 training but not a fixed playback attempt.
    env.traversal = env.joint_angles = None
    env.cfg.env = SimpleNamespace(fail_to_terminal_time_s=.5)
    env.termination_contact_indices = []
    env.contact_forces = torch.zeros(3, 4, 3)
    env.projected_gravity = torch.tensor([[0., 0., -1.]]).repeat(3, 1)
    env.reset_buf = torch.zeros(3, dtype=torch.bool)
    env.time_out_buf = env.reset_buf.clone()
    env.play_success = env.reset_buf.clone()
    env.fail_buf = torch.zeros(3, dtype=torch.long)
    env.play_step_limit = env.max_episode_length = 1000
    env.episode_length_buf[0] = 1000
    env.commands[1:, 3] = .9
    env.check_termination()
    assert env.terminal_reasons == {0: "time_limit"}
