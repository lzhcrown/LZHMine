"""Keep the G12 comparison confined to the block/pit reward."""

import torch

from experiments.registry import clone_config, get_experiment
from test_cts_experiments import actual_config_module, config_dict, cpu_task_registry
from test_platform_rewards import robot


def test_dreamwaq_platform_profile_keeps_the_v1_environment(actual_config_module, cpu_task_registry):
    baseline = clone_config(actual_config_module.NezhaMoECTSCfg())
    variant = clone_config(baseline)
    v1, v2 = get_experiment("g12_v1"), get_experiment("g12_v2")
    v1.configure_environment(baseline)
    v2.configure_environment(variant)
    assert v1.POLICY == v2.POLICY
    expected = config_dict(cpu_task_registry, baseline)
    expected["rewards"].update(
        platform_base_height_target=0.55, platform_reward_profile="dreamwaq_highplatform",
        platform_heading_target=0.0, platform_scales={
            "tracking_lin_vel": 3., "tracking_ang_vel": 1.5, "lin_vel_z": -2.,
            "ang_vel_xy": -.05, "orientation": -.2, "base_height": -5.,
            "torques": -4e-5, "dof_vel": -1e-3, "dof_acc": -2.5e-7,
            "collision": -1., "action_rate": -.01, "stand_still": -.5,
            "dof_pos_limits": -5., "dof_vel_limits": -10., "hip_default": -.25,
            "run_still": -.15, "highplatform_yaw": -3.5,
        },
    )
    assert config_dict(cpu_task_registry, variant) == expected


def test_dreamwaq_pitch_penalty_and_signed_sum_on_both_platform_shapes(robot, actual_config_module):
    cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
    get_experiment("g12_v2").configure_environment(cfg)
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
