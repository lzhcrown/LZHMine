"""Keep fall-recovery scoring, terrain selection and student deployment aligned."""

import csv
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from legged_gym.scripts._recovery_play import configure_recovery_play, play_recovery


def test_recovery_reports_actual_takeover_pose_and_denominator(tmp_path, capsys):
    # Two simultaneous releases can land differently despite the same requested pose.
    outcomes = {"env_ids": torch.tensor([0, 1]), "group": torch.tensor([-1, 2]),
                "terrain": torch.tensor([1, 2]), "recovered": torch.tensor([True, True]),
                "success": torch.tensor([False, True]), "time_s": torch.tensor([float("nan"), 1.24])}
    obs = torch.zeros(2, 230)
    env = SimpleNamespace(num_envs=2, get_observations=lambda: obs,
                          terrain=SimpleNamespace(column_types=("flat", "stairs", "slope")),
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
    assert [r["terrain"] for r in rows] == ["stairs", "slope"] * 2
    assert all(r["recovered"] == "1" for r in rows)
    assert "success/fallen=2/2 (100.0%)" in capsys.readouterr().out


@pytest.mark.parametrize("kind", ["mixed", "flat", "stairs", "slope"])
def test_recovery_play_selects_terrain(kind):
    args = SimpleNamespace(terrain=kind, command_x=0., command_y=0., command_yaw=0.,
                           recovery_episodes=3, recovery_pose="back")
    cfg = SimpleNamespace(recovery=SimpleNamespace())
    configure_recovery_play(cfg, args)
    assert (cfg.recovery.terrain_kind, cfg.recovery.initial_pose) == (kind, "back")


def test_recovery_rejects_traversal_objective():
    args = SimpleNamespace(terrain="plane", command_x=1., command_y=0., command_yaw=0.)
    with pytest.raises(ValueError, match="zero velocity"):
        configure_recovery_play(None, args)
    from legged_gym.evaluation.config import parse_args
    with pytest.raises(SystemExit):
        parse_args(["--group", "g7_v3"])


@pytest.fixture(params=["g7_v3", "g7_v4"])
def recovery_student(tmp_path, request):
    from experiments.registry import get_experiment
    from rsl_rl.modules.actor_critic_moe_cts import ActorCriticMoECTS

    cfg = SimpleNamespace(**{k: SimpleNamespace() for k in (
        "env", "asset", "commands", "control", "domain_rand", "init_state", "normalization", "rewards", "terrain",
    )})
    cfg.commands.ranges = SimpleNamespace()
    group = get_experiment(request.param)
    group.configure_environment(cfg)
    schema = cfg.env.observation_config
    policy = ActorCriticMoECTS(
        **group.POLICY, num_actor_obs=cfg.env.num_observations, num_critic_obs=cfg.env.num_privileged_obs,
        num_one_step_obs=cfg.env.num_one_step_observations, num_actions=12,
        history_length=5, observation_dims=[t["dim"] for t in schema["proprioceptive_terms"]],
        actor_hidden_dims=[16], critic_hidden_dims=[16], teacher_encoder_hidden_dims=[16],
        student_encoder_hidden_dims=[16],
    ).eval()
    control = dict(
        default_dof_pos=[0., .8, -1.6, 0.] * 4,
        p_gains=[150., 150., 300., 0.] * 4, d_gains=[4., 4., 4., 1.2] * 4,
        torque_limits=[150., 150., 225., 56.] * 4, control_dt=.02,
        clip_actions=cfg.normalization.clip_actions,
        recovery=dict(vars(cfg.recovery), episode_length_s=cfg.env.episode_length_s,
                      leg_limits=[[-.54, .54], [-.155, 2.455], [-2.41, -.79]] * 4),
    )
    return policy, schema, control, tmp_path / (group.KEY + ".pt")


@pytest.mark.parametrize("saturate", [True, False])
def test_recovery_export_replays_history_targets_and_damping(recovery_student, saturate):
    from deploy.deploy_mujoco.runtime import NezhaCTSPolicyRuntime
    from rsl_rl.utils.cts_export import CTSStudentExporter
    from rsl_rl.utils.cts_observations import CTSObservationHistory

    policy, schema, control, path = recovery_student
    width = policy.num_actor_obs
    policy.actor_normalizer.update(torch.arange(4 * width, dtype=torch.float).reshape(4, width) / 100.)
    if saturate:
        with torch.no_grad():
            experts = policy.actor.moe.experts.experts
            experts.weight.zero_()
            experts.bias.copy_(torch.tensor([3., -2., 2.] * 4 * policy.actor_expert_num))
    CTSStudentExporter(policy, schema, control).export(path)
    runtime = NezhaCTSPolicyRuntime(str(path), control["default_dof_pos"], control["p_gains"],
                                    control["d_gains"], torque_limits=control["torque_limits"])
    assert runtime.num_actions == 12
    caps = torch.tensor(control["torque_limits"])
    torch.testing.assert_close(runtime.torque_limits, caps)
    history = CTSObservationHistory(1, schema)
    legs = [i for i in range(16) if i % 4 != 3]
    q0 = torch.tensor(control["default_dof_pos"])
    target = q0[legs]
    previous = torch.zeros(16)
    gravity, omega = torch.tensor([0., 1., 0.]), torch.tensor([.1, .2, .3])
    lower, upper = torch.tensor(control["recovery"]["leg_limits"]).T
    for age in range(40):
        q = q0 + (.12 if age == 0 else .2)
        q[3::4] = 10. + age
        dq = torch.arange(16.) / 5
        dq[-1] = 70.
        if width == 350:
            positions = q - q0
            positions[3::4] = 0.
            frame = torch.cat((omega * .25, gravity, torch.zeros(3), positions, dq * .05, previous,
                               torch.tensor([2. / 11.]), target - q0[legs]))
        else:
            frame = torch.cat((omega, gravity, q[legs] - q0[legs], dq[legs], dq[3::4], target - q0[legs]))
        with torch.no_grad():
            expected = policy.act_inference(history.update(frame[None]))[0].clamp(-1., 1.)
        actions, torques = runtime.step(omega, gravity, [0.] * 3, q, dq)
        previous[legs] = actions
        torch.testing.assert_close(history.buffer, runtime.observations.buffer)
        torch.testing.assert_close(actions, expected)
        if age == 0:
            target = q[legs]
        goal = q[legs] if age < 15 else q0[legs] + actions * torch.where(
            actions >= 0, upper - q0[legs], q0[legs] - lower)
        target += (goal - target).clamp(-.05, .05)
        torch.testing.assert_close(runtime.safe_target, target)
        expected_tau = -torch.tensor(control["d_gains"]) * dq
        expected_tau[legs] += (target - q[legs]) * torch.tensor(control["p_gains"])[legs]
        torch.testing.assert_close(torques, expected_tau.clamp(-caps, caps))
        # Recomputing the PD response at 200 Hz must not advance the target.
        runtime.compute_torques(actions, q + .01, dq + 1.)
        torch.testing.assert_close(runtime.safe_target, target)
    if saturate:
        torch.testing.assert_close(target, torch.tensor([.54, -.155, -.79] * 4))
    runtime.reset()
    runtime.step(omega, gravity, [0.] * 3, q0, dq)
    torch.testing.assert_close(runtime.safe_target, q0[legs])
    assert runtime.observations.buffer[:, :, -12:].count_nonzero() == 0


def test_recovery_rejects_missing_or_unsafe_limits(recovery_student):
    from deploy.deploy_mujoco.runtime import NezhaCTSPolicyRuntime
    from rsl_rl.utils.cts_export import CTSStudentExporter

    policy, schema, control, _ = recovery_student
    control["recovery"]["torque_limits"][0] = 151.
    missing = "must output 16 actions" if policy.num_actor_obs == 350 else "matching observation"
    for expected in ("torque_limits", missing):
        exported = CTSStudentExporter(policy, schema, control)
        with pytest.raises(ValueError, match=expected):
            NezhaCTSPolicyRuntime(None, control["default_dof_pos"], control["p_gains"],
                                  control["d_gains"], policy=exported)
        control.pop("recovery", None)


def test_exported_recovery_student_runs_through_settling_then_resets(recovery_student, monkeypatch):
    mujoco = pytest.importorskip("mujoco")
    from deploy.deploy_mujoco import deploy_mujoco as deploy
    from rsl_rl.utils.cts_export import CTSStudentExporter

    policy, schema, control, path = recovery_student
    # A deterministic zero policy maintains the nominal target after settling.
    with torch.no_grad():
        policy.actor.moe.experts.experts.weight.zero_()
        policy.actor.moe.experts.experts.bias.zero_()
    CTSStudentExporter(policy, schema, control).export(path)
    args = SimpleNamespace(policy=str(path), config="nezha_moe_cts.yaml", device="cpu",
                           headless=True, vx=0., vy=0., yaw=0., duration=8.02,
                           recovery_pose="left", recovery_seed=10)
    samples = []
    mj_step = mujoco.mj_step

    def observe_step(model, data):
        samples.append((data.qpos.copy(), data.qfrc_applied[6:].copy(), data.ncon))
        mj_step(model, data)

    monkeypatch.setattr(mujoco, "mj_step", observe_step)
    deploy.run(args)
    assert len(samples) == 1604
    for i in (0, 1600):
        q, tau, contacts = samples[i]
        assert q[3:7] == pytest.approx([2**-.5, -2**-.5, 0., 0.])
        assert q[7:] == pytest.approx(control["default_dof_pos"])
        assert contacts == 0
        np.testing.assert_array_equal(tau, 0.)
    torques = np.array([tau for _, tau, _ in samples])
    assert np.abs(torques[:60]).max() > 0.
    assert np.abs(torques[60:1600]).max() > 0.
    assert (np.abs(torques) <= np.array(control["recovery"]["torque_limits"])).all()
