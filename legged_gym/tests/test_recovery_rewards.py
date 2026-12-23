"""Dog27 Recovery numeric parity using Nezha's real reward dispatch on CPU."""

import math
from types import SimpleNamespace

import pytest
import torch

from legged_gym.terrains.recovery_rewards import configure_recovery_rewards
from test_dreamwaq_cts_training_rules import load_classes
from test_platform_rewards import robot


@pytest.fixture
def recovery(robot):
    mixin = load_classes("envs/nezha/recovery_rewards.py", torch=torch, math=math)["RecoveryRewardsMixin"]

    class Recovery(mixin, type(robot)):
        pass

    env = Recovery.__new__(Recovery)
    env.__dict__.update(vars(robot))
    n = env.num_envs
    configure_recovery_rewards(env.cfg.rewards, effort_reference=225.)
    env.cfg.recovery = SimpleNamespace(target_speed=2.5)
    env.platform_scales = {}
    env.reward_scales = vars(env.cfg.rewards.scales).copy()
    env.rew_buf = torch.zeros(n)
    env.wheel_indices = [3, 7, 11, 15]
    env.recovery_body_indices = list(range(9))
    env.wheel_body_indices = [9, 10, 11, 12]
    env.contact_forces = torch.zeros(n, 13, 3)
    env.contact_forces[:, env.wheel_body_indices, 2] = 50.
    env.wheel_contact = torch.ones(n, 4, dtype=torch.bool)
    env.base_height = torch.full((n,), 0.53)
    env.projected_gravity = torch.tensor([[0., 0., -1.]]).repeat(n, 1)
    env.base_lin_vel = torch.zeros(n, 3)
    env.base_ang_vel = torch.zeros(n, 3)
    env.default_dof_pos = torch.tensor([[0., .8, -1.6, 0.] * 4])
    env.dof_pos = env.default_dof_pos.repeat(n, 1)
    env.dof_pos_limits = torch.tensor([[-.54, .54], [-.155, 2.455], [-2.41, -.79], [-1., 1.]] * 4)
    env.dof_vel = torch.zeros(n, 16)
    env.torques = torch.zeros(n, 16)
    env.actions = torch.zeros(n, 12)
    env.last_actions = torch.zeros_like(env.actions)
    env.target_velocity = torch.zeros_like(env.actions)
    env._prepare_reward_function()
    return env


def test_dog27_rates_unclipped_and_integrated_once(recovery):
    env = recovery
    assert vars(env.cfg.rewards.scales) == {
        "upright": 1.2, "stand": 3., "stable": 1.5, "standing_spin": -.40,
        "standing_drift": -.35, "standing_target_rate": -.25, "effort": -.60,
        "action_rate": -.06, "joint_limits": -2., "body_spin": -.04,
    }
    assert env.cfg.rewards.soft_dof_pos_limit == .9
    env.projected_gravity[1:] = torch.tensor([[1., 0., 0.], [0., 0., 1.]])
    env.base_ang_vel[2, 0] = 30.
    env.compute_reward()
    expected = env.dt * torch.tensor([1.2 + 3. + 1.5, .6, -.04 * 900])
    torch.testing.assert_close(env.rew_buf, expected)
    torch.testing.assert_close(sum(env.episode_sums.values()), expected)
    # An immediate posture change must not reuse the previous step's quality.
    env.projected_gravity[0, 2] = 1.
    assert not env.recovered().any()
    env.compute_reward()
    assert env.rew_buf[0] == 0.
    torch.testing.assert_close(sum(env.episode_sums.values()), expected + env.rew_buf)


def test_support_tilt_and_leg_pose_determine_quality(recovery):
    env = recovery
    env.wheel_contact[0, 2:] = False
    env.wheel_contact[1, 3] = False
    env.projected_gravity[1, 2] = -.91
    env.dof_pos[:, env.wheel_indices] = 1000.
    env.dof_pos[2, env.LEG_JOINT_IDS] += .1
    quality = torch.tensor([.5, .75 * .5, math.exp(-.04)])
    torch.testing.assert_close(env._reward_stand(), quality)
    assert env.recovered().tolist() == [False, False, True]
    env.base_lin_vel[:, 1] = torch.tensor([.25, 0., .249])
    env.base_ang_vel[:, 2] = torch.tensor([0., .7, .699])
    env.wheel_contact[:] = True
    env.projected_gravity[:, 2] = -1.
    assert env.recovered().tolist() == [False, False, True]
    torch.testing.assert_close(env._reward_stable(), env.recovered().float())


def test_standing_gate_world_drift_and_limited_target_speed(recovery):
    env = recovery
    env.projected_gravity[:, 2] = -(.82 + .18 * torch.tensor([.25, .625, 1.]))
    env.base_ang_vel[:, :2] = torch.tensor([.3, -.4])
    env.root_states[:, 7:10] = torch.tensor([[.2, 0., 0.], [0., 0., .14], [0., -.2, .14]])
    env.target_velocity[0] = 2.5
    env.target_velocity[1, :6] = -2.5
    env.target_velocity[2] = 5.
    torch.testing.assert_close(env._reward_standing_spin(), torch.tensor([0., .25, .5]))
    torch.testing.assert_close(env._reward_standing_drift(), torch.tensor([0., .25, 2. / 3.]))
    torch.testing.assert_close(env._reward_standing_target_rate(), torch.tensor([0., .25, 1.]))
    torch.testing.assert_close(env._reward_body_spin(), torch.full((3,), .25))
    assert not env._reward_action_rate().any()


def test_policy_rate_leg_limits_and_effort_include_correct_axes(recovery):
    env = recovery
    env.actions[:, 11] = 1.
    env.last_actions[:, 11] = -1.
    env.dof_pos[:, env.wheel_indices] = 800.
    env.dof_pos[0, 4] = -.6
    env.dof_pos[0, 14] = -.7
    env.dof_pos[1, 9] = 2.6
    env.torques[:, 15] = 56.
    env.torques[1, 10] = -225.
    env.torques[2, 4] = 150.
    torch.testing.assert_close(env._reward_joint_limits(), torch.tensor([.06 + .09, .145, 0.]))
    torch.testing.assert_close(env._reward_action_rate(), torch.full((3,), 4.))
    torch.testing.assert_close(env._reward_effort(), (56. ** 2 + torch.tensor([0., 225., 150.]).square()) / (16 * 225. ** 2))
    with pytest.raises(ValueError, match="effort_reference"):
        configure_recovery_rewards(SimpleNamespace(), effort_reference=0.)


def test_strict_nezha_hold_does_not_modify_dog27_reward(recovery):
    env = recovery
    env.base_height[1] = .35
    env.contact_forces[2, 8, 2] = 20.
    assert env.recovery_stable().tolist() == [True, False, False]
    assert env.recovered().all()
    env.compute_reward()
    torch.testing.assert_close(env.rew_buf, torch.full((3,), 5.7 * env.dt))
