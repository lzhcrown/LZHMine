"""Check the landed-stair reward math without loading Isaac Gym."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import torch

from legged_gym.terrains.w1w2_rewards import configure_rewards


def make_robot():
    path = Path(__file__).parents[1] / "envs" / "nezha" / "w1w2_rewards.py"
    spec = spec_from_file_location("w1w2_test_rewards", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    robot = module.W1W2Rewards()
    robot.cfg = SimpleNamespace(rewards=SimpleNamespace())
    configure_rewards(robot.cfg.rewards)
    robot.commands = torch.zeros(3, 5)
    robot.commands[:, 4] = 0.45
    robot.commands[1:, 0] = 0.5
    robot.projected_gravity = torch.tensor([[0., 0., -1.]]).repeat(3, 1)
    robot.base_lin_vel = torch.zeros(3, 3)
    robot.stair_course = SimpleNamespace(relief=torch.tensor([0., 0., 1.]),
                                         ground_span=torch.tensor([0., 0., 0.2]))
    return robot


def test_height_command_and_supported_posture_relief():
    robot = make_robot()
    robot.LEG_JOINT_IDS = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]
    robot.default_dof_pos = torch.zeros(1, 16)
    robot.dof_pos = torch.zeros(3, 16)
    robot.dof_pos[:, [0, 1]] = torch.tensor([0.3, 0.4])
    robot.dof_pos[:, 3] = 100.0  # unbounded wheel angle never enters posture error
    torch.testing.assert_close(robot._reward_joint_pos_penalty(), torch.tensor([2.5, 0.5, 0.25]))
    torch.testing.assert_close(robot._reward_moving_hip_default(), torch.tensor([0., 0.3, 0.15]))
    torch.testing.assert_close(robot._reward_stand_still(), torch.tensor([0.7, 0., 0.]))

    robot.base_height = torch.full((3,), 0.5)
    robot.commands[0, 4] = 0.5
    torch.testing.assert_close(robot._reward_base_height(), torch.tensor([0., 0.0025, 0.0025]))
    torch.testing.assert_close(robot._reward_height_tracking(), torch.exp(torch.tensor([0., -1., -0.5])))


def test_rolling_contact_hysteresis_and_single_wheel_relief():
    robot = make_robot()
    robot.wheel_body_indices = [0, 1, 2, 3]
    robot.wheel_indices = [3, 7, 11, 15]
    robot.dof_vel = torch.ones(3, 16)
    robot.contact_forces = torch.zeros(3, 4, 3)
    robot.contact_forces[:, 1:, 2] = 2.0
    robot.last_contacts = torch.ones(3, 4, dtype=torch.bool)
    torch.testing.assert_close(robot._reward_wheel_vel_penalty(), torch.tensor([4., 1., 1.]))
    torch.testing.assert_close(robot._reward_wheel_contact_loss(), torch.zeros(3))
    torch.testing.assert_close(robot._reward_wheel_contact_loss(), torch.tensor([0., 1., 0.5]))
    robot.contact_forces[:, 1, 2] = 0.0
    robot._reward_wheel_contact_loss()
    torch.testing.assert_close(robot._reward_wheel_contact_loss(), torch.tensor([0., 2., 2.]))
