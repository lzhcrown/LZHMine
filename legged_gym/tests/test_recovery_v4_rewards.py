"""CPU checks for the Method 1 transfer, including frame/episode boundaries."""

import torch

from legged_gym.terrains.recovery_v4_rewards import configure_recovery_v4_rewards
from test_dreamwaq_cts_training_rules import load_classes
from test_recovery_rewards import make_robot


def make_v4_robot(count):
    base = make_robot(count)
    mixin = load_classes("envs/nezha/recovery_v4_rewards.py", torch=torch)["RecoveryV4RewardsMixin"]

    class Robot(mixin, type(base)):
        pass

    robot = Robot()
    robot.__dict__.update(vars(base))
    robot.dt = 0.020
    robot.cfg.recovery.steps_per_iteration = 48
    configure_recovery_v4_rewards(robot.cfg.rewards)
    robot.reward_scales = {k: v * robot.dt for k, v in vars(robot.cfg.rewards.scales).items()}
    robot.reward_names = list(robot.reward_scales)
    robot.reward_functions = [getattr(robot, "_reward_" + name) for name in robot.reward_names]
    robot.episode_sums = {name: torch.zeros(count) for name in robot.reward_names}
    return robot


def test_source_clock_masks_costs_and_passive_policy_requests():
    robot = make_v4_robot(4)
    robot.episode_length_buf[:] = torch.tensor([1, 100, 101, 250])
    robot.actions[:, 2] = 1.0
    robot.actions[:, robot.wheel_indices] = 10.0
    robot.contact_forces[:, 1, 0] = 80.0
    robot.dof_pos[:, 2] += 0.5
    robot.dof_vel[:, 1] = 1.0
    robot.compute_reward()
    terms = robot.episode_sums
    ed = (torch.tensor([0, 99, 100, 249]) / 250).pow(3)
    cw = .3 * .968 ** (24 / 48)
    torch.testing.assert_close(terms["recovery_base_height"], 120 * .020 * ed)
    torch.testing.assert_close(terms["recovery_stand_joint_pos"], 42 * .020 * ed * torch.exp(torch.tensor(-1.)))
    torch.testing.assert_close(terms["recovery_joint_velocity"], torch.full((4,), -.003 * .020))
    torch.testing.assert_close(terms["recovery_joint_deviation"], torch.tensor([0., 0., 1., 1.]) * -.002 * .020 * .25)
    torch.testing.assert_close(terms["recovery_action_rate_legs"], torch.full((4,), -.002 * .020 * cw))
    torch.testing.assert_close(terms["recovery_body_collision"], torch.full((4,), -.01 * .020 * cw * 50 ** 2))
    torch.testing.assert_close(terms["recovery_support_state"], torch.tensor([0., 0., 5., 5.]) * .020)
    torch.testing.assert_close(sum(terms.values()), robot.rew_buf)

    robot.episode_length_buf.fill_(2)
    for values in terms.values():
        values.zero_()
    robot.compute_reward()
    assert not terms["recovery_body_collision"].any()
    assert (terms["recovery_action_rate_legs"] < 0.).all()
    assert not terms["recovery_step_counter"].any()


def test_nezha_height_support_force_norm_and_all_joint_pose():
    robot = make_v4_robot(4)
    robot.base_height[:] = torch.tensor([.42, .52, .40, .72])
    robot.contact_forces[:, robot.wheel_body_indices, :] = torch.tensor([2., 0., 0.])
    robot.contact_forces[3, 9, :] = torch.tensor([0., 0., 1.])
    robot.dof_pos[0, 3] = .5
    assert robot._reward_recovery_joint_deviation().tolist() == [0.] * 4
    torch.testing.assert_close(robot._reward_recovery_stand_joint_pos(), torch.tensor([-1., 0., 0., 0.]).exp())
    torch.testing.assert_close(robot._reward_recovery_base_height(), torch.tensor([-1., 0., -1.44, 0.]).exp())

    robot.base_height[:] = torch.tensor([.299, .300, .301, .52])
    assert robot._reward_recovery_support_state().tolist() == [0., 0., 1., 0.]


def test_source_last_second_frame_indicator_is_independent_of_g7_standing_test():
    robot = make_v4_robot(7)
    robot.episode_length_buf[:2] = torch.tensor([200, 201])  # source steps 199 and 200
    robot.dof_pos[2, 3] = .5
    robot.dof_vel[3, 3] = .1
    robot.base_height[4] = .30
    robot.projected_gravity[5, 0] = .1
    robot.contact_forces[6] = 0.
    robot.compute_reward()
    indicator = robot.episode_sums["recovery_success_rate"] / robot.reward_scales["recovery_success_rate"]
    assert indicator.tolist() == [0., 1., 0., 0., 0., 0., 1.]
    assert robot.recovery_stable().tolist() == [True, True, True, True, False, True, False]


def test_source_metric_retains_last_frame_before_reset_clears_sums(monkeypatch):
    robot = make_v4_robot(3)
    base = type(robot).__bases__[1]

    def reset_and_clear(env, ids):
        env.extras["episode"] = {}
        for values in env.episode_sums.values():
            values[ids] = 0.

    monkeypatch.setattr(base, "reset_idx", reset_and_clear, raising=False)
    robot.extras = {"recovery_outcomes": {}}
    name = "recovery_success_rate"
    robot.episode_sums[name] = torch.tensor([0., 20., 50.]) * robot.reward_scales[name]
    robot.reset_idx(torch.tensor([1, 2]))
    assert not robot.episode_sums[name].any()
    torch.testing.assert_close(robot.extras["episode"]["recovery_source_last_second_fraction"], torch.tensor(.7))
