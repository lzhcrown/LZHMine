"""Exercise the G12 wheel observations on CPU with scripted physics contacts."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from experiments.registry import clone_config, get_experiment
from rsl_rl.utils import cts_observations as obs
from test_cts_experiments import actual_config_module
from test_dreamwaq_cts_training_rules import load_classes
from test_platform_rewards import robot


@pytest.fixture
def make_env(robot, actual_config_module, monkeypatch):
    # Replace native simulator allocation and reset, keeping the CTS methods intact.
    monkeypatch.setattr(type(robot), "_init_buffers", lambda self: None)
    monkeypatch.setattr(type(robot), "reset_idx", lambda self, ids: None)
    cls = load_classes(
        "envs/nezha/nezha_moe_cts_env.py", NezhaRobot=type(robot), torch=torch, UNIFIED_PROFILE=obs.UNIFIED_PROFILE,
        gymtorch=SimpleNamespace(unwrap_tensor=lambda value: value),
        CTSObservationHistory=obs.CTSObservationHistory, contact_history_features=obs.contact_history_features,
        normalize_height_command=obs.normalize_height_command, build_proprioception=obs.build_proprioception,
        build_privileged_observations=obs.build_privileged_observations,
    )["NezhaMoECTSEnv"]

    def make(key="g12_v13"):
        e = cls.__new__(cls)
        e.cfg = clone_config(actual_config_module.NezhaMoECTSCfg())
        get_experiment(key).configure_environment(e.cfg)
        e.sim_params = e.cfg.sim
        e.cfg.domain_rand.delay = False
        e.cfg.terrain.mesh_type = "plane"
        n = e.num_envs = robot.num_envs
        e.device = robot.device
        e.observation_config = e.cfg.env.observation_config
        e.num_one_step_obs, e.num_privileged_obs = e.cfg.env.num_one_step_observations, e.cfg.env.num_privileged_obs
        e.obs_buf = torch.zeros(n, e.cfg.env.num_observations)
        e.privileged_obs_buf = torch.zeros(n, e.num_privileged_obs)
        e.add_noise = e.uses_skill_id = False
        e.num_height_points = 187
        e.measured_heights = torch.zeros(n, e.num_height_points)
        e.root_states = robot.root_states.clone()
        e.commands = torch.zeros(n, 5)
        e.commands[:, 4] = .53
        e.base_lin_vel = e.base_ang_vel = torch.zeros(n, 3)
        e.projected_gravity = torch.tensor([[0., 0., -1.]]).repeat(n, 1)
        for name in ("dof_pos", "default_dof_pos", "dof_vel", "actions", "dof_acc", "torques", "joint_pos_target"):
            setattr(e, name, torch.zeros(n, 16))
        e.num_wheels = 4
        e.wheel_indices = torch.tensor([3, 7, 11, 15])
        e.wheel_body_indices = torch.tensor([7, 2, 9, 3])  # FL, FR, RL, RR in non-sorted body slots
        e.contact_forces = torch.zeros(n, 12, 3)
        e.last_contacts = torch.zeros(n, 4, dtype=torch.bool)
        e._update_platform_heading_command = Mock()
        e._refresh_base_kinematics = Mock()
        e._init_buffers()
        return e

    return make


def test_unified_layout_extends_v13_without_changing_its_fields(make_env):
    old, new = make_env(), make_env("g12_v14")
    cfg = clone_config(new.cfg)
    get_experiment("g7_v4").configure_environment(cfg)
    assert cfg.env.observation_config == new.observation_config
    assert cfg.env.critic_frame_stack == new.cfg.env.critic_frame_stack == 1
    assert obs.observation_dimensions(new.observation_config) == (70, 350, 328)
    for group in ("proprioceptive_terms", "privileged_terms"):
        assert new.observation_config[group][:-1] == old.observation_config[group]
        assert new.observation_config[group][-1]["name"] == "applied_target"
    for e in (old, new):
        e.dof_vel[:] = torch.arange(16.)
        e._store_actions(torch.arange(16.).expand_as(e.actions) * 12.)
        e.compute_observations()
    torch.testing.assert_close(new.current_obs[:, :58], old.current_obs)
    torch.testing.assert_close(new.privileged_obs_buf[:, :316], old.privileged_obs_buf)
    expected = new.actions[:, new.LEG_JOINT_IDS] * .25
    torch.testing.assert_close(new.current_obs[:, -12:], expected)
    torch.testing.assert_close(new.privileged_obs_buf[:, -12:], expected)
    torch.testing.assert_close(new.obs_buf[:, -60:], expected.repeat(1, 5))


def test_only_privileged_frame_gains_twenty_wheel_features(make_env):
    v12, v13 = make_env("g12_v12"), make_env()
    forces = torch.tensor([[0., 0., 0.], [-.1, 0., 0.], [0., 4., 0.], [-2., 3., -10.]])
    for e in (v12, v13):
        e.contact_forces[:, 0] = 100.  # ignore collisions on other links
        e.contact_forces[:, e.wheel_body_indices] = forces
        e._record_wheel_contacts()
        e.compute_observations()

    assert obs.observation_dimensions(v13.observation_config) == (58, 232, 316)
    assert list(v13.cfg.asset.feet_names) == ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
    torch.testing.assert_close(v13.obs_buf, v12.obs_buf)
    torch.testing.assert_close(v13.privileged_obs_buf[:, :296], v12.privileged_obs_buf)
    assert "wheel_air_time" not in v12._raw_observations()
    extra = v13.privileged_obs_buf[0, 296:]
    torch.testing.assert_close(extra[:4], torch.tensor([v13.cfg.sim.dt, 0., 0., 0.]))
    torch.testing.assert_close(extra[4:8], torch.tensor([0., 1., 1., 1.]))
    torch.testing.assert_close(extra[8:].view(4, 3), forces.sign() * forces.abs().log1p())


def test_air_time_counts_substeps_and_resets_per_environment(make_env):
    e = make_env()
    e.gym, e.sim = Mock(), object()
    e.render, e._compute_torques = Mock(), Mock(return_value=torch.zeros_like(e.torques))
    e.post_physics_step = Mock(return_value=(None, None))
    e.envs_steps_buf = torch.zeros(e.num_envs, dtype=torch.long)
    e.rew_buf, e.reset_buf, e.extras = None, None, {}
    e.feet_air_time = torch.full((e.num_envs, 4), 7.)
    wheels = iter(e.wheel_body_indices)

    def touch_one_wheel(sim):
        e.contact_forces.zero_()
        e.contact_forces[:, next(wheels), 2] = 10.

    e.gym.refresh_net_contact_force_tensor.side_effect = touch_one_wheel
    e.step(torch.zeros_like(e.actions))
    ids = torch.tensor([0, 2])
    terminal = e.compute_termination_observations(ids)
    # The original signal still reports the peak and the three newest substeps.
    contact = obs.observation_term_slice(e.observation_config["privileged_terms"], "contact_force")
    history = torch.tensor([[0., 1., 1., 1.], [0., 0., 0., 1.], [0., 0., 1., 0.], [0., 1., 0., 0.]])
    torch.testing.assert_close(terminal[0, contact], history.flatten() * .01)
    expected = torch.tensor([3., 2., 1., 0.]) * e.sim_params.dt
    torch.testing.assert_close(terminal[:, 296:300], expected.expand(2, 4))
    torch.testing.assert_close(terminal[0, 300:304], torch.tensor([0., 0., 0., 1.]))
    assert (e.feet_air_time == 7.).all()
    e.reset_idx(ids)
    e.compute_observations()
    assert not e.privileged_obs_buf[ids, 296:].any()
    torch.testing.assert_close(e.privileged_obs_buf[1], terminal[0])
