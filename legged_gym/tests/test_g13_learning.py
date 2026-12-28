"""Exercise the joint CTS update and checkpoint with three independent sample groups."""

from types import SimpleNamespace

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from rsl_rl.runners.on_policy_runner_cts import MoECTSOnPolicyRunner
from rsl_rl.storage.rollout_storage_cts import normalize_task_advantages
from rsl_rl.utils.cts_observations import unified_observation_config
from rsl_rl.utils.recovery_observations import LEG_INDICES, WHEEL_INDICES
from test_cts_runner import FakeVectorEnv, runner_config


class JointBatch(FakeVectorEnv):
    # Each group has one student and three teachers.
    num_envs = 12
    num_obs, num_privileged_obs, num_one_step_obs = 350, 328, 70
    dt = 0.02

    def __init__(self):
        super().__init__()
        self.observation_config = unified_observation_config()
        self.tasks = torch.arange(self.num_envs) // 4
        self.high_platform_mask = self.tasks == 1
        self.recovery_mask = self.tasks == 2
        self.rewards = 1.0 + self.tasks.float() + 0.01 * torch.arange(self.num_envs)
        self.cfg = SimpleNamespace(
            control=SimpleNamespace(action_scale=0.3, vel_scale=5.0),
            normalization=SimpleNamespace(clip_actions=100.0),
            joint_recovery=SimpleNamespace(
                recovery=SimpleNamespace(steps_per_iteration=24),
                normalization=SimpleNamespace(clip_actions=1.),
                env=SimpleNamespace(episode_length_s=4.0),
            ),
        )

    def get_critic_task_ids(self):
        return self.tasks

    def step(self, actions):
        assert not actions[8:, WHEEL_INDICES].any()
        assert actions[:8, WHEEL_INDICES].any() and actions[8:, LEG_INDICES].any()
        obs, privileged, _, dones, infos, *extra = super().step(actions)
        if dones.any():
            success = torch.tensor([True, False, True, True])
            infos["recovery_outcomes"] = dict(
                env_ids=torch.arange(8, 12), group=torch.arange(4),
                success=success, recovered=success, terrain=torch.zeros(4),
            )
        return obs, privileged, self.rewards, dones, infos, *extra


def joint_config():
    cfg = runner_config("moe")
    cfg["policy"].update(recovery_conditioned=True, critic_type="moe", critic_task_count=3)
    cfg["algorithm"].update(schedule="adaptive", temporal_loss_coef=0.1, num_mini_batches=1)
    return cfg


@pytest.mark.parametrize("per_batch", [False, True])
def test_joint_runner_separates_rewards_advantages_and_recovery_statistics(tmp_path, per_batch):
    torch.manual_seed(83)
    cfg = joint_config()
    cfg["algorithm"]["normalize_advantage_per_mini_batch"] = per_batch
    env = JointBatch()
    runner = MoECTSOnPolicyRunner(env, cfg, str(tmp_path), log_task_value_diagnostics=True)
    runner.learn(1)
    events = EventAccumulator(str(tmp_path)).Reload()
    storage = runner.alg.storage
    raw = (storage.returns - storage.values).squeeze(-1)
    expected = torch.empty_like(raw)
    for task, name in enumerate(("ordinary", "high_platform", "recovery")):
        mask = storage.task_ids == task
        expected[mask] = (raw[mask] - raw[mask].mean()) / raw[mask].std()
        total = env.rewards[env.tasks == task].mean().item() * env.max_episode_length
        assert events.Scalars(f"Train/{name}_reward")[0].value == pytest.approx(total)
        assert events.Scalars(f"Value/{name}/samples")[0].value == mask.sum().item()
        assert events.Scalars(f"Value/{name}/teacher_samples")[0].value == 9
        assert events.Scalars(f"Value/{name}/student_samples")[0].value == 3
        assert events.Scalars(f"Loss/value_{name}")[0].value == pytest.approx(raw[mask].square().mean().item())
    torch.testing.assert_close(storage.advantages[..., 0], raw if per_batch else expected)
    # The single PPO batch has an initial likelihood ratio of one in both modes.
    split = runner.alg.teacher_num_envs
    for role, subset in (("teacher", expected[:, :split]), ("student", expected[:, split:])):
        actual = events.Scalars(f"Loss/{role}_surrogate")[0].value
        assert actual == pytest.approx(-subset.mean().item(), abs=1.e-5)
    assert events.Scalars("Recovery/fallen_success_rate")[0].value == 0.75
    assert events.Scalars("Recovery/student_fallen_success_rate")[0].value == 1.0
    assert events.Scalars("Loss/temporal_valid_pairs")[0].value == 24
    control = runner._control_config()
    assert "recovery" not in control
    assert control["joint_recovery"] == dict(steps_per_iteration=3, episode_length_s=4.0,
                                             leg_indices=list(LEG_INDICES), clip_actions=1.)
    resumed = MoECTSOnPolicyRunner(JointBatch(), cfg, resume_path=tmp_path / "model_1.pt")
    assert resumed.current_learning_iteration == 1
    torch.testing.assert_close(resumed.alg.policy.state_dict(), runner.alg.policy.state_dict())


def test_ppo_excludes_passive_wheels_from_density_entropy_gradient_and_adaptive_kl():
    torch.manual_seed(84)
    env = JointBatch()
    runner = MoECTSOnPolicyRunner(env, joint_config())
    alg = runner.alg
    for _ in range(runner.num_steps_per_env):
        actions = alg.act(env.observations, env.privileged, task_ids=env.tasks)
        _, _, rewards, dones, infos, *_ = env.step(actions)
        alg.process_env_step(rewards, dones, infos)
    batch = next(alg.storage.mini_batch_generator(1))
    log_prob, _, means, stds, entropy, *_ = alg._batch_results(batch)
    recovery = batch["task_ids"] == 2
    normal = torch.distributions.Normal(means, stds)
    for actual, terms in ((log_prob, normal.log_prob(batch["actions"])), (entropy, normal.entropy())):
        torch.testing.assert_close(actual[recovery], terms[recovery][:, LEG_INDICES].sum(-1))
        torch.testing.assert_close(actual[~recovery], terms[~recovery].sum(-1))
    torch.testing.assert_close(log_prob, batch["actions_log_prob"].flatten())
    grad, = torch.autograd.grad((log_prob + entropy)[recovery].sum(), alg.policy.std)
    assert not grad[list(WHEEL_INDICES)].any()
    assert grad[list(LEG_INDICES)].ne(0).all()

    old = means.detach().clone()
    old[:, 0] += 0.01  # Small nonzero KL for the legs alone.
    old[:, WHEEL_INDICES] += 100.0
    initial_rate = alg.learning_rate
    for mask, factor in ((recovery, 1.5), (~recovery, 1.0)):
        alg._adapt_learning_rate(means[mask], stds[mask], old[mask], stds[mask], batch["task_ids"][mask])
        assert alg.learning_rate == pytest.approx(initial_rate * factor)


def test_task_normalization_handles_missing_and_singleton_groups():
    result = normalize_task_advantages(torch.tensor([1., 1., 100.]), torch.tensor([0, 0, 2]), 3)
    torch.testing.assert_close(result, torch.zeros(3))
    labels = torch.arange(72) % 3
    constant = torch.tensor([0.1, 1.1, 40.1])[labels]
    torch.testing.assert_close(normalize_task_advantages(constant, labels, 3), torch.zeros_like(constant))


def test_joint_runner_rejects_legacy_third_value():
    cfg = joint_config()
    cfg["runner"]["critic_task_names"] = ["ordinary", "high_platform", "maneuver"]
    with pytest.raises(ValueError, match="Joint recovery"):
        MoECTSOnPolicyRunner(JointBatch(), cfg)
