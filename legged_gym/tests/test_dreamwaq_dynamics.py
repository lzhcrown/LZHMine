"""CPU probes for the M20 CTS reset, actuator randomization, and push rules."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from test_platform_rewards import robot


@pytest.fixture
def dynamics(robot, monkeypatch):
    # Use Nezha's actual Python PD equations and mock the native tensor setters.
    base = ModuleType("legged_gym.envs.base.legged_robot")
    base.LeggedRobot = type(robot).__bases__[0]
    gym = ModuleType("isaacgym")
    gym.gymtorch = SimpleNamespace(unwrap_tensor=lambda tensor: tensor)
    monkeypatch.setitem(sys.modules, base.__name__, base)
    monkeypatch.setitem(sys.modules, gym.__name__, gym)
    path = Path(__file__).parents[1] / "envs/nezha/dreamwaq_dynamics.py"
    spec = importlib.util.spec_from_file_location("cpu_dreamwaq_dynamics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class CpuEnv(module.DreamwaqDynamicsMixin, type(robot)):
        pass

    env = CpuEnv.__new__(CpuEnv)
    env.__dict__.update(vars(robot))
    env.cfg.control = SimpleNamespace(action_scale=.25, vel_scale=10., control_type="P")
    env.cfg.domain_rand = SimpleNamespace(
        randomize_kp=True, kp_range=[.9, 1.1], randomize_kd=True, kd_range=[.9, 1.1],
        randomize_motor_strength=True, motor_strength_range=[.8, 1.2],
        randomize_initial_joint_pos=True, initial_joint_pos_range=[.5, 1.5],
        push_robots=True, max_push_vel_xy=1., max_push_ang_vel=.6,
    )
    env.cfg.terrain.spawn_xy_range = .5
    env.gym, env.sim = Mock(), object()
    env.num_dof = 16
    env.dof_state = torch.zeros(env.num_envs, 16, 2)
    env.dof_pos, env.dof_vel = env.dof_state.unbind(dim=2)
    env.default_dof_pos = torch.tensor([[0., .8, -1.6, 0.] * 4])
    env.wheel_indices = [3, 7, 11, 15]
    env.joint_pos_target = torch.zeros_like(env.dof_pos)
    env.Kp_factors = torch.ones_like(env.dof_pos)
    env.Kd_factors = torch.ones_like(env.dof_pos)
    env.motor_strength_factors = torch.ones_like(env.dof_pos)
    env.p_gains = torch.tensor([150., 150., 300., 0.] * 4)
    env.d_gains = torch.tensor([4., 4., 9., 1.2] * 4)
    env.torque_limits = torch.full((16,), 500.)
    return env


def test_independent_joint_multipliers_apply_to_pd_and_persist(dynamics):
    env = dynamics
    env._randomize_dof_props(torch.tensor([0, 2]))
    for factors, lo, hi in ((env.Kp_factors, .9, 1.1), (env.Kd_factors, .9, 1.1),
                            (env.motor_strength_factors, .8, 1.2)):
        assert ((factors >= lo) & (factors <= hi)).all()
        assert factors[0].unique().numel() > 1
        assert (factors[1] == 1.).all()
    env.dof_pos[:] = env.default_dof_pos
    env.dof_vel[:] = .5
    actions = torch.ones_like(env.dof_pos)
    measured = env._compute_torques(actions)
    expected = env.p_gains * env.Kp_factors * .25 - env.d_gains * env.Kd_factors * .5
    wheels = env.wheel_indices
    expected[:, wheels] = env.d_gains[wheels] * env.Kd_factors[:, wheels] * (10. - .5)
    torch.testing.assert_close(measured, expected * env.motor_strength_factors)
    torch.testing.assert_close(env._compute_torques(actions), measured)


def test_reset_and_highplatform_push_exclusion(dynamics):
    env = dynamics
    env.base_init_state = torch.tensor([0., 0., .6, 0., 0., 0., 1., 0., 0., 0., 0., 0., 0.])
    env.env_origins = torch.tensor([[4., 4., -.8], [8., 4., 0.], [12., 4., 0.]])
    env.custom_origins = True
    ids = torch.tensor([0, 1])
    env._reset_dofs(ids)
    active = env.default_dof_pos[0] != 0
    ratio = env.dof_pos[ids][:, active] / env.default_dof_pos[:, active]
    assert ((.5 <= ratio) & (ratio <= 1.5)).all()
    assert (env.dof_pos[:, ~active] == 0).all()
    env._reset_root_states(ids)
    assert ((env.root_states[ids, :2] - env.env_origins[ids, :2]).abs() <= .5).all()
    torch.testing.assert_close(env.root_states[ids, 2], env.env_origins[ids, 2] + .6)
    torch.testing.assert_close(env.root_states[ids, 3:7], env.base_init_state[3:7].expand(2, -1))
    assert (env.root_states[ids, 7:13].abs() <= .5).all()
    env.high_platform_mask = torch.tensor([True, False, True])
    before = env.root_states.clone()
    env._push_robots()
    torch.testing.assert_close(env.root_states[[0, 2]], before[[0, 2]])
    torch.testing.assert_close(env.root_states[:, 9], before[:, 9])
    assert not torch.equal(env.root_states[1, 7:9], before[1, 7:9])
    assert (env.root_states[1, 7:9].abs() <= 1.).all()
    assert (env.root_states[1, 10:13].abs() <= .6).all()
