"""Saved Dreamwaq reward profiles apply on blocks and pits."""

import torch

from experiments.wf_platform import configure_environment as configure_wf_platform
from experiments.registry import clone_config
from legged_gym.terrains.platform_rewards import dreamwaq_highplatform_reward_scales
from test_cts_experiments import actual_config_module
from test_platform_rewards import robot


def test_dreamwaq_pitch_penalty_and_signed_sum_on_both_platform_shapes(robot, actual_config_module):
    cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    configure_wf_platform(cfg)
    cfg.rewards.platform_reward_profile = "dreamwaq_highplatform"
    cfg.rewards.platform_scales = dreamwaq_highplatform_reward_scales()
    robot.cfg.rewards = cfg.rewards
    robot.platform_scales = {name: scale * robot.dt for name, scale in cfg.rewards.platform_scales.items()}
    robot.reward_scales = {"ang_vel_xy": cfg.rewards.scales.ang_vel_xy * robot.dt}
    robot.reward_names = ["ang_vel_xy"]
    robot.reward_functions = [robot._reward_ang_vel_xy]
    robot.rew_buf = torch.zeros(3)
    robot.episode_sums = {"ang_vel_xy": torch.zeros(3)}
    robot.base_ang_vel = torch.tensor([[0., 2., 0.], [0., 2., 0.], [0., 0., 2.]])
    assert robot.high_platform_mask.tolist() == [False, True, True]
    robot.compute_reward()
    torch.testing.assert_close(robot.rew_buf, robot.dt * torch.tensor([-.2 * 4, -.05 * 4, 0.]))
