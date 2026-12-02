"""Numerical checks on the same reward methods used in the recovery environment."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import torch

from legged_gym.terrains.recovery_rewards import configure_recovery_rewards


def make_robot(count):
    path = Path(__file__).parents[1] / "envs" / "nezha" / "recovery_rewards.py"
    spec = spec_from_file_location("nezha_recovery_reward_test", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    robot = module.RecoveryRewardsMixin()
    robot.cfg = SimpleNamespace(
        rewards=SimpleNamespace(), recovery=SimpleNamespace(passive_steps=100, steps_per_iteration=24),
    )
    configure_recovery_rewards(robot.cfg.rewards)
    robot.LEG_JOINT_IDS = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]
    robot.wheel_indices = [3, 7, 11, 15]
    robot.recovery_body_indices = list(range(9))
    robot.wheel_body_indices = [9, 10, 11, 12]
    robot.common_step_counter = 24
    robot.max_episode_length = 250
    robot.episode_length_buf = torch.full((count,), 250)
    robot.base_height = torch.full((count,), 0.52)
    robot.projected_gravity = torch.tensor([[0., 0., -1.]]).repeat(count, 1)
    robot.base_lin_vel = torch.zeros(count, 3)
    robot.base_ang_vel = torch.zeros(count, 3)
    robot.default_dof_pos = torch.tensor([[0., 0.8, -1.6, 0.] * 4])
    robot.dof_pos = robot.default_dof_pos.repeat(count, 1)
    robot.dof_vel = torch.zeros(count, 16)
    robot.dof_acc = torch.zeros_like(robot.dof_vel)
    robot.torques = torch.zeros_like(robot.dof_vel)
    robot.actions = torch.zeros_like(robot.dof_vel)
    robot.last_actions = torch.zeros_like(robot.actions)
    robot.contact_forces = torch.zeros(count, 13, 3)
    robot.contact_forces[:, robot.wheel_body_indices, 2] = 50.0
    robot.rew_buf = torch.zeros(count)
    robot.reward_scales = {name: rate * 0.020 for name, rate in vars(robot.cfg.rewards.scales).items()}
    robot.reward_names = list(robot.reward_scales)
    robot.reward_functions = [getattr(robot, "_reward_" + name) for name in robot.reward_names]
    robot.episode_sums = {name: torch.zeros(count) for name in robot.reward_names}
    return robot


def test_recovery_episode_clock_and_signed_unclipped_reward():
    robot = make_robot(5)
    robot.episode_length_buf[:] = torch.tensor([100, 101, 125, 250, 101])
    robot.dof_vel[-1, 0] = 200.0
    robot.compute_reward()
    progress = (robot.episode_length_buf / 250.0) ** 3
    expected = 0.020 * (212.0 * progress + 5.0)
    expected[0] = 0.0
    expected[-1] -= 0.020 * 0.003 * 200.0 ** 2
    torch.testing.assert_close(robot.rew_buf, expected)
    assert robot.rew_buf[-1] < 0.0
    assert all(sums[0] == 0.0 for sums in robot.episode_sums.values())
    torch.testing.assert_close(sum(robot.episode_sums.values()), robot.rew_buf)


def test_pose_and_costs_use_interleaved_legs_and_physical_wheel_speeds():
    robot = make_robot(2)
    robot.episode_length_buf[:] = torch.tensor([125, 250])
    robot.dof_pos[:, 0] += 0.5
    robot.dof_pos[:, robot.wheel_indices] = 800.0
    robot.dof_vel[:, robot.wheel_indices] = -20.0
    robot.dof_acc[:, robot.wheel_indices] = 100.0
    robot.torques[:, robot.wheel_indices] = 100.0
    robot.actions[:, robot.wheel_indices] = 5.0
    robot.projected_gravity[:] = torch.tensor([1., 0., 0.])
    robot.compute_reward()
    terms = robot.episode_sums
    ed = torch.tensor([0.125, 1.0])
    torch.testing.assert_close(terms["recovery_stand_joint_pos"], ed * 42 * 0.020 * torch.exp(torch.tensor(-1.)))
    torch.testing.assert_close(terms["recovery_joint_deviation"], torch.full((2,), -0.002 * 0.020 * 0.25))
    torch.testing.assert_close(terms["recovery_wheel_velocity"], ed * -0.003 * 0.020 * 4 * 20 ** 2)
    torch.testing.assert_close(terms["recovery_wheel_leg_coord"], (1.0 - ed) * 5 * 0.020)
    for name in ("recovery_joint_velocity", "recovery_joint_acceleration", "recovery_torques", "recovery_action_rate_legs"):
        assert not terms[name].any()


def test_height_and_orientation_and_progression_of_behavior_costs():
    robot = make_robot(3)
    robot.base_height[:] = torch.tensor([0.42, 0.52, 0.62])
    robot.projected_gravity[1:] = torch.tensor([[1., 0., 0.], [0., 0., 1.]])
    robot.contact_forces[:, 1, 0] = 120.0
    robot.actions[:, 5] = 2.0
    robot.cfg.recovery.steps_per_iteration = 12
    robot.compute_reward()
    terms = robot.episode_sums
    torch.testing.assert_close(terms["recovery_base_height"], 120 * 0.020 * torch.tensor([-1., 0., 0.]).exp())
    torch.testing.assert_close(terms["recovery_base_orientation"], 50 * 0.020 * torch.tensor([0., -2., -4.]).exp())
    cw = 0.3 * 0.968 ** 2
    torch.testing.assert_close(terms["recovery_body_collision"], torch.full((3,), -0.01 * 0.020 * 50 ** 2 * cw))
    torch.testing.assert_close(terms["recovery_action_rate_legs"], torch.full((3,), -0.002 * 0.020 * 4 * cw))


def test_standing_requires_upright_body_leg_pose_quiet_speeds_and_four_loaded_wheels():
    robot = make_robot(12)
    robot.episode_length_buf[1] = 100
    robot.base_height[2:4] = torch.tensor([0.30, 0.70])
    robot.projected_gravity[4] = torch.tensor([0., 0., 1.])
    robot.dof_pos[5, 0] += 1.0
    robot.base_lin_vel[6, 0] = 0.20
    robot.base_ang_vel[7, 1] = 0.50
    robot.dof_vel[8, 2] = 0.60
    robot.dof_vel[9, 3] = 2.0
    robot.contact_forces[10, 11, :] = torch.tensor([50., 0., 0.])
    robot.contact_forces[11, 8, 2] = 20.0
    robot.dof_pos[0, robot.wheel_indices] = 100.0
    assert robot.recovery_stable().tolist() == [True] + [False] * 11
    support = robot._reward_recovery_support_state()
    assert support[0] == 1.0 and support[2] == 0.0 and support[10] == 0.0
