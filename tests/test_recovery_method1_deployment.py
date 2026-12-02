"""Check the Method 1 input and action contracts across training and replay."""

import pytest
import torch

from deploy.deploy_mujoco.runtime import NezhaCTSPolicyRuntime
from experiments.g7_all_moe.config import POLICY
from rsl_rl.modules.actor_critic_moe_cts import ActorCriticMoECTS
from rsl_rl.utils.cts_export import CTSStudentExporter
from rsl_rl.utils.cts_observations import (
    build_privileged_observations, build_proprioception, observation_dimensions,
)
from rsl_rl.utils.recovery_observations import recovery_method1_observation_config


def test_method1_teacher_mirrors_clean_actor_then_adds_privileged_terms():
    schema = recovery_method1_observation_config()
    assert observation_dimensions(schema) == (78, 78, 285)
    raw = {term["name"]: torch.full((4, term["dim"]), 0.3)
           for term in schema["privileged_terms"]}
    raw["priv_base_ang_vel"] = raw["base_ang_vel"]
    raw["body_contact_force"][:, :3] = torch.tensor([-10., 30., 600.])
    raw["height_scan"][:, :2] = torch.tensor([-2., 2.])
    clean = build_proprioception(raw, schema)
    noisy = build_proprioception(raw, schema, add_noise=True)
    teacher = build_privileged_observations(raw, schema)
    torch.testing.assert_close(teacher[:, :78], clean)
    assert (noisy[:, 16:50] != clean[:, 16:50]).any()
    torch.testing.assert_close(noisy[:, :16], clean[:, :16])
    torch.testing.assert_close(noisy[:, 50:], clean[:, 50:])
    torch.testing.assert_close(teacher[0, 89:92], torch.tensor([0., 0.3, 5.]))
    torch.testing.assert_close(teacher[0, 98:100], torch.tensor([-1., 1.]))


@pytest.mark.parametrize("extreme", [False, True])
def test_method1_student_history_action_order_and_control_survive_export(tmp_path, extreme):
    schema = recovery_method1_observation_config()
    model = ActorCriticMoECTS(
        **POLICY, num_actor_obs=78, num_critic_obs=285, num_one_step_obs=78, num_actions=16,
        history_length=1, observation_dims=[t["dim"] for t in schema["proprioceptive_terms"]],
        actor_hidden_dims=[16], critic_hidden_dims=[16], teacher_encoder_hidden_dims=[16],
        student_encoder_hidden_dims=[16],
    ).eval()
    if extreme:
        # Raw hip 200 should still request 25 rad. The thigh/calf cross
        # ±100 only after adding their standing offsets. Wheels also saturate.
        requested = torch.tensor([200., 399., -396., -1200., -240., -122., 160., 200.] * 2)
        heads = model.actor.moe.experts.experts
        with torch.no_grad():
            heads.weight.zero_()
            heads.bias.copy_(requested.repeat(model.actor_expert_num))
    path = tmp_path / "g7_v4.pt"
    control = {"action_scale": .25, "hip_action_scale": .125, "wheel_velocity_scale": .8, "target_clip": 100.0}
    CTSStudentExporter(model, schema, control).export(path)
    defaults = torch.tensor([0., .8, -1.6, 0.] * 4)
    runtime = NezhaCTSPolicyRuntime(str(path), defaults.tolist(), [10.] * 16, [2.] * 16)
    legs = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]
    wheels = [3, 7, 11, 15]
    pre_action_order = [4, 5, 6, 0, 1, 2, 12, 13, 14, 8, 9, 10, 7, 3, 15, 11]
    previous_actions = torch.zeros(16)
    for i in range(4):
        pos = torch.arange(16.) + i
        vel = -pos / 4
        if i in (0, 2):
            runtime.reset()
            previous_pos, previous_vel = pos, vel
            previous_actions = torch.zeros(16)
        gravity, angular = torch.tensor([0., 0., -1.]), torch.tensor([.1, .2, .3])
        expected = torch.cat((previous_actions[pre_action_order].clamp(-100., 100.), gravity, angular,
                              pos[legs], vel[legs], vel[wheels],
                              previous_pos[legs], previous_vel[legs], previous_vel[wheels]))
        with torch.no_grad():
            expected_action = model.act_inference(expected[None]).squeeze(0)
        actions, torques = runtime.step(angular, gravity, [0., 0., 0.], pos, vel)
        torch.testing.assert_close(runtime.observations.buffer[0, 0], expected)
        torch.testing.assert_close(actions, expected_action)
        if extreme:
            torch.testing.assert_close(runtime.previous_actions, requested)
        target = (defaults + actions * torch.tensor([.125, .25, .25, 0.] * 4)).clamp(-100., 100.)
        expected_torques = 10. * (target - pos) - 2. * vel
        expected_torques[wheels] = 2. * ((actions[wheels] * .8).clamp(-100., 100.) - vel[wheels])
        torch.testing.assert_close(torques, expected_torques)
        previous_pos, previous_vel, previous_actions = pos, vel, actions
