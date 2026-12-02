"""Exercise the recovery control loop and episode boundaries without native PhysX."""
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from test_dreamwaq_cts_training_rules import load_classes
from test_platform_rewards import robot


@pytest.fixture
def env(robot):
    gymtorch = SimpleNamespace(unwrap_tensor=lambda tensor: tensor)
    cts = load_classes("envs/nezha/nezha_moe_cts_env.py", NezhaRobot=type(robot),
                       torch=torch, gymtorch=gymtorch)["NezhaMoECTSEnv"]
    rewards = load_classes("envs/nezha/recovery_rewards.py", math=math, torch=torch)["RecoveryRewardsMixin"]
    cls = load_classes("envs/nezha/recovery_env.py", NezhaMoECTSEnv=cts, RecoveryRewardsMixin=rewards,
                       torch=torch, gymtorch=gymtorch, math=math)["NezhaRecoveryEnv"]
    env = cls.__new__(cls)
    env.__dict__.update(vars(robot))
    env.cfg.recovery = SimpleNamespace(initial_pose="random", drop_height=1.1, leg_angle_noise=.3,
                                       passive_steps=100, hold_steps=50, fallen_tilt_deg=45.,
                                       prone_height=.35, contact_force=1.)
    env.sim, env.gym = object(), Mock()
    env.episode_length_buf = torch.zeros(3, dtype=torch.long)
    env.recovery_group = torch.full_like(env.episode_length_buf, -1)
    env.recovery_stable_steps = torch.zeros_like(env.episode_length_buf)
    env.time_out_buf = torch.zeros(3, dtype=torch.bool)
    env.reset_buf = torch.ones(3, dtype=torch.long)
    env.max_episode_length = 250
    env.extras = {}
    return env


def test_all_substeps_are_floppy_until_each_envs_handover(env):
    env.episode_length_buf[:] = torch.tensor([99, 100, 225])
    env.cfg.normalization = SimpleNamespace(clip_actions=100.)
    env.cfg.control = SimpleNamespace(decimation=4, control_type="P", action_scale=.25, vel_scale=3.)
    env.cfg.domain_rand = SimpleNamespace(delay=False, randomize_torque_scale=False, randomize_motor_strength=False)
    env.sim_params = SimpleNamespace(dt=.005)
    env.envs_steps_buf = torch.zeros(3, dtype=torch.long)
    env.num_dof = 16
    env.default_dof_pos = torch.zeros(1, 16)
    for name in ("actions", "torques", "joint_pos_target", "dof_pos", "dof_acc", "physics_dof_vel"):
        setattr(env, name, torch.zeros(3, 16))
    env.dof_pos.fill_(-.6)
    env.dof_vel = torch.ones(3, 16)
    env.p_gains = env.d_gains = torch.ones(16)
    env.torque_limits = torch.full((16,), 15.)
    env.wheel_indices = [3, 7, 11, 15]
    env.wheel_body_indices = [0, 1, 2, 3]
    env.wheel_contact_history = torch.zeros(3, 3, 4, 3)
    env.contact_forces = torch.zeros(3, 4, 3)
    env.render = Mock()
    env.post_physics_step = Mock(return_value=([], []))
    env.obs_buf = env.privileged_obs_buf = env.rew_buf = torch.empty(0)
    applied = []
    env.gym.set_dof_actuation_force_tensor.side_effect = lambda sim, tensor: applied.append(tensor.clone())
    env.step(torch.ones(3, 16))
    assert len(applied) == 4
    assert not env.actions[0].any() and env.actions[1:].all()
    for substep in applied:
        assert not substep[0].any()
        assert (substep[1:, env.LEG_JOINT_IDS] != 0.).all()
        assert (substep[1:, env.wheel_indices] != 0.).all()


def test_release_quaternions_and_per_env_indexed_reset(env):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        q = env._release_quaternions(4096)
    torch.testing.assert_close(q.norm(dim=1), torch.ones(4096))
    torch.testing.assert_close(q.square().mean(dim=0), torch.full((4,), .25), atol=.02, rtol=0.)
    env.env_origins = torch.tensor([[0., 0., 0.], [0., 3., 0.], [3., 0., 0.]])
    env.dof_state = torch.full((3, 16, 2), 2.)
    env.dof_pos, env.dof_vel = env.dof_state.unbind(dim=-1)
    env.default_dof_pos = torch.tensor([[0., .8, -1.6, 0.] * 4])
    env.dof_pos_limits = torch.tensor([[-.1, .1], [-.3, 2.6], [-2.5, -.7], [-1., 1.]] * 4)
    ids = torch.tensor([0, 2])
    env._reset_dofs(ids)
    assert (env.dof_state[1] == 2.).all()
    assert not env.dof_vel[ids].any()
    assert ((env.dof_pos[ids] - env.default_dof_pos).abs() <= .30001).all()
    assert not env.dof_pos[ids][:, [3, 7, 11, 15]].any()
    assert (env.dof_pos[ids] >= env.dof_pos_limits[:, 0]).all()
    assert (env.dof_pos[ids] <= env.dof_pos_limits[:, 1]).all()
    for name, expected in [("left", [-2**-.5, 0, 0, 2**-.5]), ("right", [2**-.5, 0, 0, 2**-.5]),
                           ("back", [1, 0, 0, 0]), ("prone", [0, 0, 0, 1])]:
        env.cfg.recovery.initial_pose = name
        env.root_states.fill_(8.)
        env._reset_root_states(ids)
        assert (env.root_states[1] == 8.).all()
        torch.testing.assert_close(env.root_states[ids, 3:7],
                                   torch.tensor(expected, dtype=torch.float).expand(2, -1))
        torch.testing.assert_close(env.root_states[ids, :3], env.env_origins[ids] + torch.tensor([0., 0., 1.1]))
        assert not env.root_states[ids, 7:].any()
    env.commands = torch.ones(3, 4)
    env._resample_commands(ids)
    assert not env.commands[ids].any() and env.commands[1].all()


def test_classification_uses_landed_pose_and_support(env):
    env.projected_gravity = torch.tensor([[0., 1., 0.], [0., -1., 0.], [0., 0., 1.], [0., 0., -1.],
                                          [0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])
    env.recovery_body_indices = [0, 1]
    env.contact_forces = torch.zeros(7, 3, 3)
    env.base_height = torch.full((7,), .29)
    env.contact_forces[:, 2, 2] = 100.  # wheels
    env.contact_forces[3, 1, 2] = 50.   # calf support although chassis is off ground
    env.contact_forces[5] = 0.          # side-on but still in flight
    assert env._settled_groups(torch.arange(7)).tolist() == [0, 1, 2, 3, -1, -1, 3]


def test_uninterrupted_final_hold_excludes_initially_upright_and_late_refall(env):
    env._settled_groups = Mock(return_value=torch.tensor([0, 1, -1]))
    stable = torch.ones(3, dtype=torch.bool)
    env.recovery_stable = lambda: stable
    for t in range(100, 251):
        stable[0] = t != 175  # final sustained hold starts at step 176
        stable[1] = t != 226  # outstanding transient recovery but <1 s at timeout
        env.episode_length_buf.fill_(t)
        env.check_termination()
        if t < 250:
            assert not env.reset_buf.any() and "recovery_outcomes" not in env.extras
    assert env.time_out_buf.all() and env.reset_buf.all()
    outcomes = env.extras["recovery_outcomes"]
    assert outcomes["env_ids"].tolist() == [0, 1, 2]
    assert outcomes["group"].tolist() == [0, 1, -1]
    assert outcomes["success"].tolist() == [True, False, False]
    assert outcomes["time_s"][0].item() == pytest.approx(2.50)
    assert outcomes["time_s"][1:].isnan().all()
    env._settled_groups.assert_called_once()
    env.episode_length_buf[:] = torch.tensor([0, 249, 2])
    env.check_termination()
    assert not env.reset_buf.any() and "recovery_outcomes" not in env.extras


def test_reset_observation_is_at_zero_elapsed_time(env):
    env.reset_idx = Mock()
    env.compute_observations = Mock()
    env.step = Mock(side_effect=AssertionError("reset must not advance physics"))
    env.obs_buf = torch.randn(3, 228)
    env.privileged_obs_buf = torch.randn(3, 295)
    env.time_out_buf.fill_(True)
    env.extras["recovery_outcomes"] = {"obsolete": True}
    obs, priv = env.reset()
    assert obs is env.obs_buf and priv is env.privileged_obs_buf
    assert "recovery_outcomes" not in env.extras and not env.time_out_buf.any()
    torch.testing.assert_close(env.reset_idx.call_args.args[0], torch.arange(3))
    env.compute_observations.assert_called_once()
