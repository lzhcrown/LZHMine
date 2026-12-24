"""Validate and transfer a CTS starting point with compatible student and actor experts."""

import torch

from rsl_rl.modules.frozen_terrain_encoder import TERRAIN_LATENT_DIM

from .cts_checkpoint import normalize_policy_config
from .cts_observations import add_privileged_wheel_contacts, add_skill_id, observation_dimensions


RESIDUAL_POLICY_KEYS = frozenset((
    "residual_enabled", "residual_hidden_dims", "residual_action_scales",
))
WARM_START_TARGET_KEYS = RESIDUAL_POLICY_KEYS | {
    "critic_type", "critic_expert_num", "critic_task_count", "teacher_map_attention", "student_frozen_terrain",
    "critic_label_input", "critic_random_routing",
}
BASE_STRUCTURE_KEYS = (
    "student_encoder_type", "expert_num", "actor_type", "actor_expert_num",
)


def base_policy_config(config):
    return {key: value for key, value in normalize_policy_config(config).items()
            if key not in WARM_START_TARGET_KEYS}


def expand_critic_outputs(source, source_policy, target_policy):
    """Initialize each new task from the ordinary output of the same MoE expert."""
    old = source_policy["critic_task_count"]
    new = target_policy["critic_task_count"]
    if new == old:
        return
    if new < old:
        raise ValueError("Initialization cannot discard a trained task value head")
    # Keep platform at index 1. A dual critic becomes [ordinary, platform, ordinary].
    indices = list(range(old)) + [0] * (new - old)
    select_critic_outputs(source, source_policy, indices)


def select_critic_outputs(source, source_policy, indices):
    """Copy task outputs within each expert without touching the shared layers or gate."""
    shape = (source_policy["critic_expert_num"], source_policy["critic_task_count"])
    for suffix in ("weight", "bias"):
        key = "critic.moe.experts.experts." + suffix
        per_expert = source[key].unflatten(0, shape)
        source[key] = per_expert[:, indices].flatten(0, 1)


def _inference_schema(schema):
    """Compare input encodings independently of sensor noise and the requested clearance."""
    terms = [dict(term, noise=0.) if term["name"] in ("joint_pos", "joint_vel") else term
             for term in schema["proprioceptive_terms"]]
    encoding = dict(schema, proprioceptive_terms=terms)
    if "height_command" in schema:
        encoding["height_command"] = schema["height_command"].copy()
        encoding["height_command"].pop("default_m", None)
    return encoding


def transfer_skill_inputs(state, checkpoint, target_policy, target_schema):
    """Transfer canonical trailing skill or wheel contact inputs between compatible schemas.

    Appended columns start at zero. Dropping the student's ID preserves its
    source prediction when the ID is fixed to zero throughout the history.
    The critic consumes the privileged frame even on student rollouts.
    """
    from torch.nn.functional import pad

    source_schema = checkpoint["observation_config"]
    base = base_policy_config(checkpoint["policy_config"])
    current, history, privileged = observation_dimensions(target_schema)
    source_current, source_history, source_privileged = observation_dimensions(source_schema)
    if _inference_schema(source_schema) != _inference_schema(target_schema):
        if (any(t["name"] == "wheel_air_time" for t in target_schema["privileged_terms"])
                and not any(t["name"] == "wheel_air_time" for t in source_schema["privileged_terms"])):
            extended_schema = add_privileged_wheel_contacts(source_schema)
        else:
            student_has_id = any(term["name"] == "skill_id" for term in target_schema["proprioceptive_terms"])
            extended_schema = add_skill_id(source_schema, privileged_only=not student_has_id)
        if _inference_schema(extended_schema) != _inference_schema(target_schema):
            raise ValueError("Initialization observation schema differs from checkpoint")
        base.update(num_one_step_obs=current, num_actor_obs=history, num_critic_obs=privileged,
                    observation_dims=[term["dim"] for term in target_schema["proprioceptive_terms"]])
    if base != base_policy_config(target_policy):
        raise ValueError("Initialization must preserve the complete base policy configuration")

    privileged_delta = privileged - source_privileged
    if privileged_delta:
        teacher_key = "teacher_encoder.0.network.0.weight"
        state[teacher_key] = pad(state[teacher_key], (0, privileged_delta))
        query_key = "teacher_encoder.map_attention.query.weight"
        if query_key in state:
            state[query_key] = pad(state[query_key], (0, privileged_delta))
    for module, columns in (("student_moe_encoder", history - source_history),
                            ("actor", current - source_current), ("critic", privileged_delta)):
        if module == "critic" and target_policy["critic_type"] == "task_mlp":
            if columns and checkpoint["policy_config"]["critic_type"] == "task_mlp":
                for task in range(target_policy["critic_task_count"]):
                    key = f"critic.heads.{task}.network.0.weight"
                    state[key] = pad(state[key], (0, columns))
            continue
        add_label = (module == "critic" and target_policy.get("critic_label_input", False)
                     and not checkpoint["policy_config"].get("critic_label_input", False))
        if columns or add_label:
            for layer in ("experts.backbone", "gating_network.0"):
                key = "{}.moe.{}.network.0.weight".format(module, layer)
                if module == "critic" and checkpoint["policy_config"].get("critic_label_input", False):
                    # New privileged channels precede the existing trailing label.
                    state[key] = torch.cat((pad(state[key][:, :-1], (0, columns)), state[key][:, -1:]), dim=1)
                else:
                    state[key] = pad(state[key], (0, columns + int(add_label)))

    # First remove any obsolete student ID columns, then append independent
    # zero columns for the frozen map code. Old histories retain their outputs.
    if target_policy["student_frozen_terrain"] and not checkpoint["policy_config"].get("student_frozen_terrain", False):
        for layer in ("experts.backbone", "gating_network.0"):
            key = "student_moe_encoder.moe.{}.network.0.weight".format(layer)
            state[key] = pad(state[key], (0, TERRAIN_LATENT_DIM))


def validate_initialization_source(checkpoint, target_policy):
    """Check model and training compatibility before explicitly warm-starting a CTS run."""
    source = normalize_policy_config(checkpoint["policy_config"])
    target = normalize_policy_config(target_policy)
    if "task_moe" in (source["actor_type"], target["actor_type"]):
        raise ValueError("Task-routed action heads do not support --init_from; "
                         "use --from_scratch or --resume a matching checkpoint")
    if source["teacher_frozen_terrain"] or target["teacher_frozen_terrain"]:
        raise ValueError("--init_from is unsupported for frozen terrain policies")
    if (any(term["name"] == "skill_id" for term in checkpoint["observation_config"]["proprioceptive_terms"])
            and target.get("observation_dims") != source["observation_dims"]
            and not target["teacher_map_attention"]):
        raise ValueError("Initialization cannot discard trained skill_id inputs")
    if source["residual_enabled"]:
        raise ValueError("--init_from requires a non-residual all-MoE checkpoint; use --resume for a residual run")
    if source["critic_task_count"] > target["critic_task_count"]:
        raise ValueError("Initialization cannot discard a trained task value head")
    if source["critic_label_input"] and not target["critic_label_input"]:
        raise ValueError("Initialization cannot discard a trained critic_label_input")
    if source["teacher_map_attention"] and not target["teacher_map_attention"]:
        raise ValueError("Initialization cannot discard trained teacher map attention")
    if source["student_frozen_terrain"] and not target["student_frozen_terrain"]:
        raise ValueError("Initialization cannot discard the trained student geometry inputs")
    for name in ("student_encoder_type", "actor_type"):
        if source[name] != "moe" or target[name] != "moe":
            raise ValueError("--init_from requires all-MoE source and target policies")
    critic_types = (source["critic_type"], target["critic_type"])
    if critic_types not in (("moe", "moe"), ("moe", "task_mlp"), ("task_mlp", "task_mlp")):
        raise ValueError("Unsupported critic architectures for --init_from: {} -> {}".format(*critic_types))
    if critic_types == ("moe", "moe") and source["critic_expert_num"] != target["critic_expert_num"]:
        raise ValueError("Initialization checkpoint differs in critic_expert_num")
    for key in BASE_STRUCTURE_KEYS:
        if source[key] != target[key]:
            raise ValueError("Initialization checkpoint differs in " + key)
    saved = checkpoint.get("train_config", {})
    if "algorithm" not in saved or "num_steps_per_env" not in saved.get("runner", {}):
        raise ValueError("Initialization requires a training checkpoint with algorithm and rollout settings")
    return source
