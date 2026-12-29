"""Value labels must survive resets, CTS reordering, PPO shuffling and resume."""

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from experiments.registry import get_experiment
from rsl_rl.runners.on_policy_runner_cts import MoECTSOnPolicyRunner
from rsl_rl.utils.cts_checkpoint import load_cts_checkpoint, validate_checkpoint_policy, validate_cts_checkpoint
from test_cts_runner import FakeVectorEnv, runner_config


class MixedEnv(FakeVectorEnv):
    num_envs = 32
    max_episode_length = 5

    def __init__(self):
        super().__init__()
        self.high_platform_mask = torch.arange(self.num_envs) % 5 == 0
        self.terrain = []

    def step(self, actions):
        self.terrain.append(self.high_platform_mask.clone())
        result = super().step(actions)
        # Simulate in-place terrain reassignment on asynchronous timeouts.
        self.high_platform_mask[result[3]] = ~self.high_platform_mask[result[3]]
        return result


def config(outputs=2, label=False, random_routing=False):
    cfg = runner_config("moe")
    cfg["seed"] = 10
    cfg["policy"].update(get_experiment("g12_v12").POLICY)
    cfg["policy"].update(critic_task_count=outputs, critic_label_input=label, critic_random_routing=random_routing)
    return cfg


@pytest.mark.parametrize("outputs,label,random_routing", [
    (1, False, False), (1, True, False), (2, False, True), (2, True, False), (2, False, False),
])
def test_routes_through_rollout_and_ppo(tmp_path, monkeypatch, outputs, label, random_routing):
    env = MixedEnv()
    cfg = config(outputs, label, random_routing)
    runner = MoECTSOnPolicyRunner(env, cfg, log_dir=str(tmp_path), log_task_value_diagnostics=True)
    env.episode_length_buf[:] = torch.arange(env.num_envs) % env.max_episode_length
    alg = runner.alg
    storage = alg.storage
    routes, dones = [], []
    update = alg.update

    def check_replay():
        if storage.platform_mask is not None:
            routes.append(storage.platform_mask.clone())
        dones.append(storage.dones[..., 0].clone())
        # Before the first optimizer step, every shuffled sample must reproduce its value.
        for batch in storage.mini_batch_generator(2):
            torch.testing.assert_close(alg._batch_results(batch)[1], batch["values"])
        # Check final bootstrap against the new observations in environment order.
        mask = runner._critic_inputs(env.high_platform_mask)["platform_mask"]
        last = torch.cat([
            alg.actor_critic.evaluate(env.observations[ids], env.privileged[ids], teacher,
                                      None if mask is None else mask[ids])
            for ids, teacher in ((alg.teacher_env_idxs, True), (alg.student_env_idxs, False))
        ])
        expected = storage.rewards[-1] + alg.gamma * last * ~storage.dones[-1]
        torch.testing.assert_close(storage.returns[-1], expected)
        return update()

    monkeypatch.setattr(alg, "update", check_replay)
    runner.learn(2)
    truth = torch.stack(env.terrain)[:, alg.env_order]
    events = EventAccumulator(str(tmp_path)).Reload()
    counts = events.Scalars("Value/high_platform/samples")
    assert [s.value for s in counts] == truth.reshape(2, -1).sum(dim=1).tolist()
    if outputs == 1 and not label:
        assert storage.platform_mask is None
    elif random_routing:
        labels = torch.cat(routes)
        changed = labels[1:] != labels[:-1]
        assert changed.any() and not (changed & ~torch.cat(dones)[:-1]).any()
        assert (labels != truth).any()
        fractions = events.Scalars("Routing/head1_fraction")
        assert [s.value for s in fractions] == pytest.approx([r.float().mean().item() for r in routes])
        assert events.Scalars("Routing/target_fraction")[0].value == pytest.approx(7 / 32)
    else:
        assert torch.equal(torch.cat(routes), truth)
    model = tmp_path / "model_2.pt"
    resumed = MoECTSOnPolicyRunner(MixedEnv(), cfg, resume_path=model)
    assert resumed.current_learning_iteration == 2
    if random_routing:
        # All simulator slots restart. Continue the saved RNG stream with fresh draws.
        rng = torch.Generator().set_state(load_cts_checkpoint(model)["critic_routing_rng_state"])
        assert torch.equal(resumed._random_critic_mask, torch.rand(env.num_envs, generator=rng) < 7 / 32)
        with pytest.raises(ValueError, match="critic_random_routing"):
            validate_checkpoint_policy(load_cts_checkpoint(model), get_experiment("g12_v12").POLICY)
    if label:
        mislabeled = load_cts_checkpoint(model)
        mislabeled["policy_config"]["critic_label_input"] = False
        with pytest.raises(ValueError, match="critic_label_input"):
            validate_cts_checkpoint(mislabeled)
    resumed.learn(1)


def test_random_route_stream_is_seeded_separately_from_training():
    rng_states = []
    for random_routing in (False, True):
        torch.manual_seed(5)
        runner = MoECTSOnPolicyRunner(MixedEnv(), config(random_routing=random_routing))
        runner.learn(1)
        rng_states.append(torch.get_rng_state())
    assert torch.equal(*rng_states)


@pytest.mark.parametrize("target", [1, 2])
def test_warm_start_adds_zero_label_weight_to_gate_and_backbone(tmp_path, target):
    source = MoECTSOnPolicyRunner(MixedEnv(), config(outputs=1))
    path = tmp_path / "shared.pt"
    source.save(path)
    runner = MoECTSOnPolicyRunner(MixedEnv(), config(outputs=target, label=True))
    runner.initialize_from(path)
    history, privileged = torch.randn(6, 228), torch.randn(6, 295)
    expected = source.alg.actor_critic.evaluate(history, privileged)
    for label in (True, False):
        mask = torch.full((6,), label)
        actual = runner.alg.actor_critic.evaluate(history, privileged, platform_mask=mask)
        torch.testing.assert_close(actual, expected)
