"""Exercise the real Nezha reset, control, reward and observation pipeline on CPU."""
import math
from types import SimpleNamespace
from unittest.mock import Mock
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch

from experiments.registry import get_experiment
from legged_gym.terrains.recovery_terrain import RecoverySpawn, RecoveryTerrain
from rsl_rl.utils.cts_observations import (
    CTSObservationHistory, UNIFIED_PROFILE, build_privileged_observations, build_proprioception,
    contact_history_features, extract_current_observation, normalize_height_command, observation_term_slice,
)
from rsl_rl.utils.recovery_observations import expand_leg_actions, recovery_proprioceptive_signals, recovery_target
from rsl_rl.utils.wf_curriculum import configure_wf_timing, is_wf_profile
from test_cts_experiments import load_config_module
from test_dreamwaq_cts_training_rules import load_classes
from test_platform_rewards import robot


@pytest.fixture
def env(robot, monkeypatch, request):
    """Stand in for PhysX tensor acquisition. All state transitions run through the real Gym classes."""
    gymtorch = SimpleNamespace(wrap_tensor=lambda value: value, unwrap_tensor=lambda value: value)
    base = type(robot)._init_buffers.__globals__

    def inverse(q, v):
        return base["quat_apply"](torch.cat((-q[:, :3], q[:, 3:]), 1), v)

    base.update(gymtorch=gymtorch, is_wf_profile=is_wf_profile, configure_wf_timing=configure_wf_timing,
                class_to_dict=lambda obj: vars(obj).copy(), get_axis_params=lambda *args: [0., 0., -1.],
                to_torch=torch.tensor, quat_rotate_inverse=inverse,
                quat_apply_yaw=lambda q, points: points,
                torch_rand_float=lambda lo, hi, size, device: torch.empty(size, device=device).uniform_(lo, hi))
    cts = load_classes("envs/nezha/nezha_moe_cts_env.py", NezhaRobot=type(robot),
                       torch=torch, gymtorch=gymtorch, quat_rotate_inverse=inverse,
                       UNIFIED_PROFILE=UNIFIED_PROFILE, contact_history_features=contact_history_features,
                       normalize_height_command=normalize_height_command,
                       CTSObservationHistory=CTSObservationHistory,
                       build_privileged_observations=build_privileged_observations)["NezhaMoECTSEnv"]
    rewards = load_classes("envs/nezha/recovery_rewards.py", math=math, torch=torch)["RecoveryRewardsMixin"]
    cls = load_classes("envs/nezha/recovery_env.py", NezhaMoECTSEnv=cts, RecoveryRewardsMixin=rewards,
                       torch=torch, gymtorch=gymtorch, math=math, RecoverySpawn=RecoverySpawn,
                       UNIFIED_PROFILE=UNIFIED_PROFILE, expand_leg_actions=expand_leg_actions,
                       build_privileged_observations=build_privileged_observations,
                       build_proprioception=build_proprioception, recovery_target=recovery_target,
                       recovery_proprioceptive_signals=recovery_proprioceptive_signals)["NezhaRecoveryEnv"]
    env = cls.__new__(cls)
    env.num_envs, key = getattr(request, "param", (3, "g7_v3"))
    env.device, env.uses_skill_id = "cpu", False
    env.root_states = torch.zeros(env.num_envs, 13)
    env.root_states[:, 6] = 1.
    cfg = load_config_module(monkeypatch).NezhaMoECTSCfg()
    get_experiment(key).configure_environment(cfg)
    cfg.noise.add_noise = False
    for key in dir(cfg.domain_rand):
        if key.startswith("randomize_") or key == "delay":
            setattr(cfg.domain_rand, key, False)
    env.cfg = cfg
    env.observation_config = cfg.env.observation_config
    env.num_actions, env.num_one_step_obs = cfg.env.num_actions, cfg.env.num_one_step_observations
    env.num_privileged_obs, env.num_obs = cfg.env.num_privileged_obs, cfg.env.num_observations
    env.sim_params = SimpleNamespace(dt=.005)
    env._parse_cfg(cfg)
    n = env.num_envs
    env.sim, env.gym = object(), Mock()
    env.envs = env.actor_handles = [None]
    env.viewer, env.render = None, Mock()
    env.up_axis_idx = 2
    env.terrain = RecoveryTerrain(cfg.terrain, n)
    env.height_samples = torch.as_tensor(env.terrain.heightsamples)
    env._get_env_origins()
    env.num_bodies = 17
    env.gym.acquire_actor_root_state_tensor.return_value = env.root_states
    env.gym.acquire_dof_state_tensor.return_value = torch.zeros(n, 16, 2)
    env.gym.acquire_net_contact_force_tensor.return_value = torch.zeros(n, env.num_bodies, 3)
    env.gym.acquire_rigid_body_state_tensor.return_value = torch.zeros(n, env.num_bodies, 13)
    env.gym.find_actor_rigid_body_handle.side_effect = [13, 14, 15, 16]
    env.feet_indices = torch.arange(13, 17)
    env.penalised_contact_indices = torch.arange(9)
    env.wheel_indices = torch.tensor([3, 7, 11, 15])
    joints = [j for j in ET.parse(cfg.asset.file).findall("joint") if j.get("type") != "fixed"]
    env.dof_names = [j.get("name") for j in joints]
    env.num_dof = env.num_dofs = len(joints)
    props = np.zeros(len(joints), dtype=[(k, float) for k in
                     ("lower", "upper", "velocity", "effort", "friction", "damping", "armature")])
    for key in ("lower", "upper", "velocity", "effort"):
        props[key] = [float(j.find("limit").get(key)) for j in joints]
    env._process_dof_props(props, 0)
    env.episode_length_buf = torch.zeros(n, dtype=torch.long)
    env.time_out_buf = torch.zeros(n, dtype=torch.bool)
    env.reset_buf = torch.ones(n, dtype=torch.long)
    env.obs_buf = torch.zeros(n, env.num_obs)
    env.privileged_obs_buf = torch.zeros(n, env.num_privileged_obs)
    env.rew_buf = torch.zeros(n)
    env._init_buffers()
    env._prepare_reward_function()
    env.reset()
    return env


@pytest.mark.parametrize("env", [(3, "g7_v4")], indirect=True)
def test_unified_recovery_keeps_wheel_rates_and_separates_commands_from_targets(env):
    schema = env.observation_config
    assert env.obs_buf.shape == (3, 350) and env.privileged_obs_buf.shape == (3, 328)
    assert not env.commands[:, :3].any() and env.commands[:, 4].eq(.53).all()
    env.episode_length_buf[:] = torch.tensor([399, 20, 20])
    env.encoder_bias.fill_(.01)
    env.dof_vel[:] = torch.arange(16.)
    env.dof_pos[:, 3::4] = 123.
    actions = torch.linspace(.6, 1., 12).expand(3, 12)
    history, priv, _, _, _, ids, terminal = env.step(actions)
    assert ids.tolist() == [0]
    frame = extract_current_observation(history, 5, [term["dim"] for term in schema["proprioceptive_terms"]])
    torch.testing.assert_close(frame, env.current_obs)
    expected_actions = torch.zeros(16)
    expected_actions[env.LEG_JOINT_IDS] = actions[1]
    for data, terms in ((frame, "proprioceptive_terms"), (priv, "privileged_terms")):
        def field(name):
            return data[:, observation_term_slice(schema[terms], name)]
        assert not field("velocity_commands").any()
        torch.testing.assert_close(field("height_command"), torch.full((3, 1), 2. / 11.))
        assert not field("joint_pos")[:, 3::4].any()
        bias = .01 if terms == "proprioceptive_terms" else 0.
        torch.testing.assert_close(field("joint_pos")[1, env.LEG_JOINT_IDS], torch.full((12,), bias))
        torch.testing.assert_close(field("joint_vel")[1], torch.arange(16.) * .05)
        torch.testing.assert_close(field("actions")[1], expected_actions)
        torch.testing.assert_close(field("applied_target")[1], torch.full((12,), .05))
        assert not field("actions")[0].any() and not field("applied_target")[0].any()
    assert not history[0, -60:].any()
    torch.testing.assert_close(terminal[0, -12:], torch.full((12,), .05))
    torch.testing.assert_close(terminal[0, observation_term_slice(schema["privileged_terms"], "actions")],
                               expected_actions)


def test_reset_history_and_partial_timeout(env):
    assert env.terrain_types.tolist() == [0, 1, 2]
    assert env.max_episode_length == 400
    assert env.obs_buf.shape == (3, 230) and env.privileged_obs_buf.shape == (3, 256)
    assert env.torques.shape == (3, 16) and env.actions.shape == (3, 12)
    torch.testing.assert_close(env.default_dof_pos, torch.tensor([[0., .8, -1.6, 0.] * 4]))
    torch.testing.assert_close(env.leg_limits, torch.tensor([[-.54, .54], [-.155, 2.455], [-2.41, -.79]] * 4))
    assert not env.current_obs[:, 6:].any() and not env.commands.any()
    env.gym.simulate.assert_not_called()
    env.episode_length_buf[:] = torch.tensor([399, 20, 20])
    env.root_states[2, 0] = env.env_origins[2, 0] + 2.51
    obs, priv, rew, done, infos, ids, terminal = env.step(torch.ones(3, 12))
    assert ids.tolist() == [0, 2] and done.tolist() == [1, 0, 1]
    assert infos["time_outs"].tolist() == [True, False, False]
    assert env.episode_length_buf.tolist() == [0, 21, 0]
    assert not env.safe_target[ids].sub(env.leg_reference).any()
    assert not env.last_actions[ids].any() and not env.feet_air_time[ids].any()
    assert not obs[ids, -60:].any() and not priv[ids, -12:].any()
    torch.testing.assert_close(terminal[:, -12:], torch.full((2, 12), .05))
    torch.testing.assert_close(extract_current_observation(obs, 5, [3, 3, 12, 12, 4, 12]), env.current_obs)
    assert torch.isfinite(rew).all() and "recovered" in infos["recovery_outcomes"]


def test_recovery_clips_both_torque_directions_at_nezha_urdf_limits(env):
    torch.testing.assert_close(env.recovery_caps, env.torque_limits)
    env.dof_vel[0].fill_(-100.)
    env.dof_vel[1].fill_(100.)
    tau = env._compute_torques(env.safe_target)
    torch.testing.assert_close(tau[0], env.torque_limits)
    torch.testing.assert_close(tau[1], -env.torque_limits)


def test_issued_target_advances_once_per_control_step_and_wheels_only_damp(env):
    env.episode_length_buf[:] = torch.tensor([0, 14, 15])
    env.dof_pos[0, 0] = .18
    env.dof_pos[1, 0] = -.18
    env.dof_vel[:, env.wheel_indices] = torch.tensor([2., -2., 30., -30.])
    applied = []
    env.gym.set_dof_actuation_force_tensor.side_effect = lambda sim, tensor: applied.append(tensor.clone())
    env.step(torch.full((3, 12), 3.))
    assert len(applied) == 4 and env.actions.eq(1.).all()
    torch.testing.assert_close(env.safe_target[:, 0], torch.tensor([.18, -.05, .05]))
    torch.testing.assert_close(env.target_velocity[:, 0], torch.tensor([0., -2.5, 2.5]))
    for tau in applied:
        torch.testing.assert_close(tau[:, 0], torch.tensor([0., 19.5, 7.5]))
        torch.testing.assert_close(tau[0, 3::4], torch.tensor([-2.4, 2.4, -36., 36.]))
    torch.testing.assert_close(env.feet_air_time, torch.full((3, 4), .02))
    env.step(torch.ones(3, 12))
    torch.testing.assert_close(env.safe_target[:, 0], torch.tensor([.18, 0., .1]))


def test_delay_uses_last_safe_position_and_contact_observations(env, monkeypatch):
    env.cfg.domain_rand.delay = True
    monkeypatch.setattr(torch, "randint", lambda high, size, device: torch.tensor([[0], [2], [4]]))
    env.episode_length_buf.fill_(20)
    env.contact_forces[:, 13, :] = torch.tensor([-2., 3., 10.])
    env.encoder_bias.fill_(.01)
    env.step(torch.ones(3, 12))
    torch.testing.assert_close(env.delayed_actions[:, :, 0],
                               torch.tensor([[.05]*4, [0., 0., .05, .05], [0.]*4]))
    torch.testing.assert_close(env.current_obs[:, 6:18], torch.full((3, 12), .01))
    torch.testing.assert_close(env.current_obs[:, -12:], torch.full((3, 12), .05))
    priv = env.privileged_obs_buf[0]
    assert not priv[6:18].any()
    torch.testing.assert_close(priv[220:224], torch.tensor([0., .02, .02, .02]))
    torch.testing.assert_close(priv[224:228], torch.tensor([1., 0., 0., 0.]))
    torch.testing.assert_close(priv[228:231], torch.tensor([-math.log(3), math.log(4), math.log(11)]))
    torch.testing.assert_close(priv[-12:], torch.full((12,), .05))


def test_classification_and_hold_exclude_upright_and_late_refall(env):
    env.episode_length_buf.fill_(15)
    env.projected_gravity[:] = torch.tensor([[0., 1., 0.], [0., 0., 1.], [0., 0., -1.]])
    env.base_height.fill_(.53)
    env.contact_forces[:, env.wheel_body_indices, 2] = 100.
    env.wheel_contact.fill_(True)
    env.check_termination()
    assert env.recovery_group.tolist() == [0, 2, -1]
    env.projected_gravity[:] = torch.tensor([0., 0., -1.])
    env.recovery_stable_steps[:] = torch.tensor([49, 48, 49])
    env.episode_length_buf.fill_(400)
    env.check_termination()
    outcomes = env.extras["recovery_outcomes"]
    assert outcomes["recovered"].tolist() == [True, True, True]
    assert outcomes["success"].tolist() == [True, False, False]


@pytest.mark.parametrize("env", [(1, "g7_v3")], indirect=True)
def test_single_slot_mixed_play_cycles_and_logs_completed_terrain(env):
    for previous, following in [(0, 1), (1, 2), (2, 0)]:
        env.episode_length_buf.fill_(399)
        outcome = env.step(torch.zeros(1, 12))[4]["recovery_outcomes"]
        assert outcome["terrain"].item() == previous
        assert env.terrain_types.item() == following
        torch.testing.assert_close(env.env_origins[0], env.terrain_origins[env.terrain_levels.item(), following])
    env.cfg.recovery.terrain_kind = "stairs"
    env._get_env_origins()
    env.reset()
    env.episode_length_buf.fill_(399)
    env.step(torch.zeros(1, 12))
    assert env.terrain_types.item() == 1


def test_random_friction_only_on_the_four_wheel_shapes(env):
    env.cfg.domain_rand.randomize_friction = True
    env.cfg.domain_rand.friction_range = [.45, .45]
    env.friction_shape_indices = [3, 6, 12, 15]
    shapes = [SimpleNamespace(friction=1.) for _ in range(22)]
    env._process_rigid_shape_props(shapes, 0)
    for i, shape in enumerate(shapes):
        assert float(shape.friction) == pytest.approx(.45 if i in env.friction_shape_indices else 1.)


def test_normalization_matches_pooled_rollout_statistics():
    from rsl_rl.modules.actor_critic_moe_cts import RunningObservationNorm
    norm = RunningObservationNorm(4)
    obs = torch.arange(28.).view(7, 4)
    norm.update(obs[:3])
    norm.update(obs[3:])
    torch.testing.assert_close(norm.mean, obs.mean(0))
    torch.testing.assert_close(norm.variance, obs.var(0, unbiased=False))
    torch.testing.assert_close(norm(obs), (obs - obs.mean(0)) / (obs.std(0, unbiased=False) + .01))
    assert norm.samples == 7
