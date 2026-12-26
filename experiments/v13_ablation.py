"""Parameter-matched Student / Actor / Critic controls for G12 v13."""

from experiments.g12_v13.config import POLICY as V13_POLICY, RUNNER as V13_RUNNER
from experiments.registry import G12_V13_MOE_GROUPS, G12_W1W2_REVISIONS


def ablation_policy(key):
    """Keep each v13 MoE intact or replace it with a three-hidden-layer MLP.

    Widths match all trainable weights and biases, including the original gate.
    Each dense layer contributes (input_width + 1) * output_width parameters.
    """
    student, actor, critic = G12_V13_MOE_GROUPS[key][1:]
    policy = dict(V13_POLICY)
    if student == "0":  # 232 -> 32, 1,161,224 parameters
        policy.update(student_encoder_type="mlp", expert_num=0,
                      student_encoder_hidden_dims=[1072, 572, 492])
    if actor == "0":  # 90 -> 16, 669,448 parameters
        policy.update(actor_type="mlp", actor_expert_num=0,
                      actor_hidden_dims=[1012, 456, 244])
    if critic == "0":  # 348 -> 2, 919,192 parameters, same terrain selection
        policy.update(critic_type="mlp", critic_expert_num=0,
                      critic_hidden_dims=[920, 494, 288])
    return policy


def ablation_runner(key):
    code = G12_V13_MOE_GROUPS[key]
    revision = G12_W1W2_REVISIONS[key][-1]
    return {
        **V13_RUNNER,
        "experiment_key": key,
        "experiment_revision": revision,
        "experiment_name": "nezha_moe_cts/" + key,
        "run_name": key,
        "wandb_group": key,
        "wandb_tags": ["nezha", "cts", key, "dog27", "stairs", code, revision],
        "wandb_notes": f"G12 v13 {code}: parameter-matched Student, Actor and Critic ablation.",
    }
