"""Method 1 environment wiring with tensor states and mocked native Gym calls."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from rsl_rl.utils.cts_observations import build_privileged_observations, build_proprioception
from rsl_rl.utils.recovery_observations import recovery_method1_observation_config, recovery_proprioceptive_signals
from test_dreamwaq_cts_training_rules import load_classes


@pytest.fixture
def env():
    gymtorch = SimpleNamespace(unwrap_tensor=lambda tensor: tensor)
    cts = load_classes("envs/nezha/nezha_moe_cts_env.py", NezhaRobot=object, torch=torch, gymtorch=gymtorch,
                       build_privileged_observations=build_privileged_observations)["NezhaMoECTSEnv"]

    class ResetFixture(cts):
        LEG_JOINT_IDS = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]

        def _init_buffers(self):
            pass

        def reset_idx(self, env_ids):
            self.dof_pos[env_ids] = 0.8
            self.dof_vel[env_ids] = 0
            self.actions[env_ids] = 0

        def _compute_torques(self, actions):
            return actions.masked_fill((self.episode_length_buf < 100)[:, None], 0)

        def _process_rigid_body_props(self, props, env_id):
            return props

    cls = load_classes(
        "envs/nezha/recovery_v4_env.py", RecoveryV4RewardsMixin=type("Rewards", (), {}),
        NezhaRecoveryEnv=ResetFixture, NezhaMoECTSEnv=cts, torch=torch, gymtorch=gymtorch,
        gymapi=SimpleNamespace(LOCAL_SPACE="local"), recovery_proprioceptive_signals=recovery_proprioceptive_signals,
    )["NezhaRecoveryV4Env"]
    env = cls.__new__(cls)
    env.num_envs = 2
    env.num_dof = 16
    env.num_bodies = 13
    env.device = "cpu"
    env.dof_names = [f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR")
                     for joint in ("hip", "thigh", "calf", "foot")]
    env.wheel_indices = [3, 7, 11, 15]
    env.recovery_body_indices = torch.arange(9)
    env.wheel_body_indices = torch.arange(9, 13)
    env.cfg = SimpleNamespace(
        recovery=SimpleNamespace(contact_force=1.), normalization=SimpleNamespace(clip_actions=100.),
        control=SimpleNamespace(action_scale=.25, hip_action_scale=.125, vel_scale=.8, target_clip=100., decimation=4),
        domain_rand=SimpleNamespace(randomize_reset_wrench=True, push_robots=True, delay=False,
                                    reset_force_range=(3., 3.), reset_torque_range=(1., 1.),
                                    push_interval_range_s=(10., 15.), max_push_vel_xy=.5),
    )
    env.sim_params = SimpleNamespace(dt=.005)
    env.dt = .02
    env.max_episode_length_s = 5.
    env.envs_steps_buf = torch.zeros(2, dtype=torch.long)
    env.episode_length_buf = torch.tensor([3, 103])
    env.dof_pos = torch.arange(32, dtype=torch.float32).reshape(2, 16)
    env.default_dof_pos = torch.tensor([[0., .8, -1.6, 0.] * 4])
    env.dof_vel = env.dof_pos + 1
    env.physics_dof_vel = env.dof_vel.clone()
    env.dof_acc = env.torques = torch.zeros_like(env.dof_vel)
    env.actions = torch.rand_like(env.dof_pos)
    env.contact_forces = torch.zeros(2, 13, 3)
    env.rigid_body_external_forces = torch.zeros_like(env.contact_forces)
    env.rigid_body_external_torques = torch.zeros_like(env.contact_forces)
    env.wheel_contact_history = torch.zeros(2, 3, 4, 3)
    env.projected_gravity = torch.tensor([[0., 0., -1.]]).expand(2, 3)
    env.base_lin_vel = torch.zeros(2, 3)
    env.base_ang_vel = torch.ones(2, 3)
    env.root_states = torch.zeros(2, 13)
    env.root_states[:, 2] = torch.tensor([.52, 1.1])
    env.measured_heights = torch.zeros(2, 187)
    env.observation_config = recovery_method1_observation_config()
    env.num_privileged_obs = 285
    env.obs_buf = env.privileged_obs_buf = env.rew_buf = env.reset_buf = torch.empty(0)
    env.extras = {}
    env.gym = Mock()
    env.sim = object()
    env.render = Mock()
    env.post_physics_step = Mock(return_value=(None, None))
    env._init_buffers()
    return env


def test_terminal_observation_contacts_height_and_previous_step_are_aligned(env):
    env.contact_forces[1, 9:, 0] = torch.tensor([1., -2., 3., 0.])
    env.contact_forces[1, 0, 1] = -800.
    env.recovery_prev_pos.fill_(.3)
    env.recovery_prev_vel.fill_(.2)
    teacher = env.compute_termination_observations(torch.tensor([1]))
    student = build_proprioception(env._raw_observations(), env.observation_config)
    assert teacher.shape == (1, 285)
    torch.testing.assert_close(teacher[0, :78], student[1])
    assert (teacher[0, 50:62] == .3).all() and (teacher[0, 62:78] == .2).all()
    assert teacher[0, 84].item() == pytest.approx(1.1)
    torch.testing.assert_close(teacher[0, 85:89], torch.tensor([0., 1., 1., 0.]))
    assert teacher[0, 89] == 5.
    torch.testing.assert_close(teacher[0, 98:], torch.full((187,), .6))
    env.reset_idx(torch.tensor([0]))
    raw = env._raw_observations()
    torch.testing.assert_close(raw["leg_pos"][0], raw["previous_leg_pos"][0])
    assert raw["previous_leg_vel"][0].count_nonzero() == raw["actions"][0].count_nonzero() == 0
    torch.testing.assert_close(env.compute_termination_observations(torch.tensor([1])), teacher)


def test_actions_are_visible_during_passive_fall_and_history_is_sampled_once(env):
    env.reset_idx(torch.tensor([0, 1]))
    initial_pos = env.dof_pos.clone()
    supplied = torch.ones_like(env.actions)
    applied = []
    env.gym.set_dof_actuation_force_tensor.side_effect = lambda _, t: applied.append(t.clone())
    env.gym.simulate.side_effect = lambda _: env.dof_pos.add_(1.)
    env.step(supplied)
    torch.testing.assert_close(env.actions, supplied)
    torch.testing.assert_close(env.recovery_prev_pos, initial_pos)
    torch.testing.assert_close(env.dof_pos, initial_pos + 4)
    for substep in applied:
        assert substep[0].count_nonzero() == 0
        torch.testing.assert_close(substep[1], torch.tensor([.5, 1., 1., 1.] * 4))
    assert len(applied) == 4
    calls = env.gym.apply_rigid_body_force_tensors.call_args_list
    assert len(calls) == 4
    for _, force, torque, frame in (entry.args for entry in calls):
        assert frame == "local"
        assert (force[:, 0] == 3.).all() and (torque[:, 0] == 1.).all()
        assert force[:, 1:].count_nonzero() == torque[:, 1:].count_nonzero() == 0
    assert (env.recovery_push_time >= 10.).all()
    env._push_robots()
    env.gym.set_actor_root_state_tensor_indexed.assert_not_called()


def test_startup_randomization_uses_material_buckets_and_scales_only_the_trunk(env):
    dr = env.cfg.domain_rand
    dr.randomize_friction = dr.randomize_restitution = dr.randomize_recovery_mass = True
    dr.friction_range = (.3, .8)
    dr.restitution_range = (0., .5)
    dr.recovery_mass_scale_range = (1.1, 1.1)
    for i in range(2):
        shapes = [SimpleNamespace() for _ in range(16)]
        env._process_rigid_shape_props(shapes, i)
        materials = {tuple(pair) for pair in env.recovery_materials.tolist()}
        assert len(materials) == 64
        assert all((s.friction, s.restitution) in materials for s in shapes)
        assert all(.3 <= s.friction <= .8 and 0 <= s.restitution <= .5 for s in shapes)
    bodies = [SimpleNamespace(mass=44.), SimpleNamespace(mass=5.)]
    result = env._process_rigid_body_props(bodies, 0)
    assert [body.mass for body in result] == pytest.approx([48.4, 5.])


def test_extreme_actions_are_clipped_after_adding_joint_offsets_only_for_control(env):
    actions = torch.tensor([150., 398., -398., 119., -1200., -600., 600., -900.] * 2).repeat(2, 1)
    env._store_actions(actions)
    torch.testing.assert_close(env.actions, actions)
    raw = env._raw_observations()
    actor = build_proprioception(raw, env.observation_config)
    torch.testing.assert_close(actor[:, :16], raw["actions"].clamp(-100., 100.))
    # The fixture returns the input to Nezha's native position/velocity controller.
    # Row 1 is active. Apply its native gains/offsets to recover physical targets.
    mapped = env._compute_torques(env.actions)[1]
    legs = env.LEG_JOINT_IDS
    expected = (actions[1] * torch.tensor([.125, .25, .25, .8] * 4) + env.default_dof_pos[0]).clamp(-100., 100.)
    torch.testing.assert_close(mapped[legs] * .25 + env.default_dof_pos[0, legs], expected[legs])
    torch.testing.assert_close(mapped[env.wheel_indices] * .8, expected[env.wheel_indices])
