"""Keep fall-recovery scoring, passive release and student deployment aligned."""

import csv
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from legged_gym.scripts._recovery_play import configure_recovery_play, play_recovery


def test_recovery_reports_actual_takeover_pose_and_denominator(tmp_path, capsys):
    # Two simultaneous releases can land differently despite the same requested pose.
    outcomes = {"env_ids": torch.tensor([0, 1]), "group": torch.tensor([-1, 2]),
                "success": torch.tensor([False, True]), "time_s": torch.tensor([float("nan"), 1.24])}
    obs = torch.zeros(2, 228)
    env = SimpleNamespace(num_envs=2, get_observations=lambda: obs,
                          cfg=SimpleNamespace(recovery=SimpleNamespace(initial_pose="left")),
                          step=lambda _: (obs, None, None, None, {"recovery_outcomes": outcomes}))
    path = tmp_path / "results.csv"
    args = SimpleNamespace(recovery_episodes=2, recovery_csv=path, play_steps=None, headless=True)
    play_recovery(env, SimpleNamespace(act_inference=lambda inputs: inputs), args)
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["takeover_pose"] for row in rows] == ["nonfallen", "back"] * 2
    assert [row["episode"] for row in rows] == ["1", "1", "2", "2"]
    assert rows[0]["time_from_takeover_s"] == ""
    assert "success/fallen=2/2 (100.0%)" in capsys.readouterr().out


def test_recovery_rejects_traversal_objective():
    args = SimpleNamespace(terrain="plane", command_x=1., command_y=0., command_yaw=0.)
    with pytest.raises(ValueError, match="zero velocity"):
        configure_recovery_play(None, args)
    from legged_gym.evaluation.config import parse_args
    with pytest.raises(SystemExit):
        parse_args(["--group", "g7_v3"])


@pytest.mark.parametrize("version", ["g7_v3", "g7_v4"])
def test_exported_recovery_student_passively_falls_then_drives_at_zero_command(tmp_path, monkeypatch, version):
    mujoco = pytest.importorskip("mujoco")
    from deploy.deploy_mujoco import deploy_mujoco as deploy
    from experiments.g7_all_moe.config import POLICY
    from rsl_rl.modules.actor_critic_moe_cts import ActorCriticMoECTS
    from rsl_rl.utils.cts_export import CTSStudentExporter
    from rsl_rl.utils.cts_observations import default_observation_config, observation_dimensions
    from rsl_rl.utils.recovery_observations import recovery_method1_observation_config

    schema = recovery_method1_observation_config() if version == "g7_v4" else default_observation_config()
    current, history, privileged = observation_dimensions(schema)
    policy = ActorCriticMoECTS(**POLICY, num_actor_obs=history, num_critic_obs=privileged,
                              num_one_step_obs=current, num_actions=16,
                              history_length=schema["history_length"],
                              observation_dims=[t["dim"] for t in schema["proprioceptive_terms"]],
                              actor_hidden_dims=[16],
                              critic_hidden_dims=[16], teacher_encoder_hidden_dims=[16],
                              student_encoder_hidden_dims=[16]).eval()
    recovery = {"initial_pose": "random", "drop_height": 1.1, "leg_angle_noise": .3,
                "passive_steps": 100, "episode_length_s": 5.}
    control = {"recovery": recovery}
    if version == "g7_v4":
        control.update(hip_action_scale=.125, wheel_velocity_scale=.8, target_clip=100.0)
    path = tmp_path / (version + ".pt")
    CTSStudentExporter(policy, schema, control).export(path)
    args = SimpleNamespace(policy=str(path), config="nezha_moe_cts.yaml", device="cpu",
                           headless=True, vx=0., vy=0., yaw=0., duration=5.02,
                           recovery_pose="left", recovery_seed=10)
    samples = []
    mj_step = mujoco.mj_step

    def observe_step(model, data):
        samples.append((data.qpos[2], np.linalg.norm(data.qfrc_applied), data.qpos[3:7].copy()))
        mj_step(model, data)

    monkeypatch.setattr(mujoco, "mj_step", observe_step)
    deploy.run(args)
    heights, torques, quats = zip(*samples)
    assert len(torques) == 1004
    assert quats[0] == pytest.approx([2**-.5, -2**-.5, 0., 0.])
    assert heights[0] == pytest.approx(1.1)
    assert heights[399] < .70
    np.testing.assert_array_equal(torques[:400], 0.)
    assert max(torques[400:1000]) > 0.
    assert heights[1000] == pytest.approx(1.1)
    np.testing.assert_array_equal(torques[1000:], 0.)
