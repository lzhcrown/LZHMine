"""Score the G7 v2 profile on CPU through the Nezha reward dispatcher."""

import torch

from legged_gym.terrains.g7_v2_rewards import configure_platform_rewards
from test_platform_rewards import robot


def test_g7_v2_rewards_on_approach_platform_and_at_rest(robot):
    rewards = robot.cfg.rewards
    configure_platform_rewards(rewards)
    assert rewards.base_height_target == rewards.platform_base_height_target == 0.52
    assert robot.high_platform_mask.tolist() == [False, True, True]
    robot.platform_scales = {name: weight * robot.dt for name, weight in rewards.platform_scales.items()}
    robot.reward_scales = {"termination": -100.0, "orientation": -200.0}
    robot.rew_buf = torch.zeros(3)
    robot.commands = torch.tensor([[0., 0.2, 0.], [0.1, 0., 0.], [0., 0., 4.]])
    robot.base_lin_vel = torch.tensor([[0.3, -0.2, 0.1], [0.1, 0., -0.1], [0., 0., 2.]])
    robot.base_ang_vel = torch.tensor([[0.1, 20., -0.2]]).repeat(3, 1)
    robot.base_height = torch.tensor([0.62, 0.52, 0.42])

    # One hip, one non-hip leg joint and a continuous wheel are displaced.
    # The moving and standing gates partition the 12 leg joints by XY command.
    robot.default_dof_pos = torch.arange(16, dtype=torch.float32)[None] * 0.25
    robot.dof_pos = robot.default_dof_pos.repeat(3, 1)
    robot.dof_pos[:, [4, 10, 15]] += torch.tensor([0.2, -0.3, 85.0])
    signs = torch.tensor([-1., 1.] * 8)
    robot.dof_vel = (signs * torch.arange(1, 17)).repeat(3, 1)
    robot.last_dof_vel = robot.dof_vel - signs * 2 * robot.dt
    robot.torques = (2 * signs.roll(1)).repeat(3, 1)
    robot.torques[:, 0] *= -1

    robot._prepare_reward_function()
    robot.compute_reward()
    expected_rates = {
        "tracking_lin_vel": 3.0 * torch.exp(-torch.tensor([0.25, 0., 0.]) / 0.25),
        "lin_vel_z": -2.0 * torch.tensor([0.01, 0.01, 4.]),
        "ang_vel_xz": torch.full((3,), -0.05 * (0.1**2 + 0.2**2)),
        "joint_power": torch.full((3,), -2.5e-4 * 2 * sum(range(1, 17))),
        "joint_acc_l1": torch.full((3,), -2.2e-5 * 16 * 2),
        "moving_leg_posture": -0.6 * torch.tensor([0.13, 0., 0.]),
        "standing_leg_posture": -1.5 * torch.tensor([0., 0.13, 0.13]),
        "hip_default": torch.full((3,), -0.2**2),
        "base_height": -10.0 * torch.tensor([0.01, 0., 0.01]),
    }
    assert set(robot.reward_names) == set(expected_rates)
    for name, expected in expected_rates.items():
        torch.testing.assert_close(robot.episode_sums[name], expected * robot.dt)
    expected_total = sum(expected_rates.values()) * robot.dt
    assert expected_total[0] > 0 and expected_total[2] < 0
    torch.testing.assert_close(robot.rew_buf, expected_total.clamp_min(0.))
    torch.testing.assert_close(robot.episode_sums["platform_positive_clip"], (-expected_total).clamp_min(0.))
