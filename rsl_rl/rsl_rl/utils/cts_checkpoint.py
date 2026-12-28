"""Versioned MoE-CTS checkpoints shared by training, play and export."""

import copy
import math
import os
import torch
from rsl_rl.utils.cts_observations import (
    default_observation_config, observation_dimensions, validate_observation_config, validate_teacher_task_scan,
)
from rsl_rl.utils.recovery_observations import WHEEL_INDICES


ARCHITECTURE = "nezha_moe_cts"
FORMAT_VERSION = 1
DIMENSION_KEYS = (
    "num_actor_obs", "num_critic_obs", "num_one_step_obs", "num_actions",
    "history_length", "observation_dims",
)
STRUCTURE_KEYS = (
    "student_encoder_type", "expert_num", "actor_type", "actor_expert_num",
    "critic_type", "critic_expert_num",
    "critic_task_count", "critic_label_input", "critic_random_routing",
    "recovery_conditioned",
    "teacher_map_attention", "teacher_frozen_terrain", "student_frozen_terrain",
    "residual_enabled", "residual_hidden_dims", "residual_action_scales",
)


def validate_critic_task_count(task_count, critic_type, critic_label_input=False, critic_random_routing=False):
    if type(task_count) is not int or task_count not in (1, 2, 3):
        raise ValueError("critic_task_count must be 1, 2 or 3")
    if task_count == 3 and critic_type != "moe":
        raise ValueError("critic_task_count=3 requires a MoE critic")
    if not isinstance(critic_label_input, bool) or not isinstance(critic_random_routing, bool):
        raise ValueError("critic_label_input and critic_random_routing must be booleans")
    if critic_label_input and (critic_type != "moe" or task_count == 3):
        raise ValueError("critic_label_input requires a one- or two-output MoE critic")
    if critic_random_routing and (critic_type != "moe" or task_count != 2 or critic_label_input):
        raise ValueError("critic_random_routing requires a two-output MoE critic without critic_label_input")


def validate_recovery_wheels(observation_config):
    if tuple(observation_config.get("wheel_indices", ())) != WHEEL_INDICES:
        raise ValueError("recovery_conditioned requires wheel_indices [3, 7, 11, 15]")


def validate_recovery_conditioning(enabled, actor_type, task_count, num_actions,
                                   residual_enabled, student_frozen_terrain, observation_config=None):
    if not isinstance(enabled, bool):
        raise ValueError("recovery_conditioned must be a boolean")
    if not enabled:
        return
    if actor_type != "moe" or task_count != 3 or num_actions != 16:
        raise ValueError("recovery_conditioned requires a shared 16-action MoE actor and critic_task_count=3")
    if residual_enabled or student_frozen_terrain:
        raise ValueError("recovery_conditioned does not support residual actions or a student height scan")
    if observation_config is not None:
        validate_recovery_wheels(observation_config)


def normalize_policy_config(policy_config):
    """Make all CTS module types explicit, preserving legacy checkpoint defaults."""
    policy = copy.deepcopy(policy_config)
    task_count = policy.setdefault("critic_task_count", 1)
    validate_critic_task_count(task_count, policy.get("critic_type", "mlp"),
                               policy.setdefault("critic_label_input", False),
                               policy.setdefault("critic_random_routing", False))
    for key in ("teacher_map_attention", "teacher_frozen_terrain", "student_frozen_terrain"):
        if not isinstance(policy.setdefault(key, False), bool):
            raise ValueError(key + " must be a boolean")
    if policy["teacher_map_attention"] and policy["teacher_frozen_terrain"]:
        raise ValueError("teacher_map_attention and teacher_frozen_terrain are mutually exclusive")
    for type_key, count_key, legacy_type in (
        ("student_encoder_type", "expert_num", "moe"),
        ("actor_type", "actor_expert_num", "mlp"),
        ("critic_type", "critic_expert_num", "mlp"),
    ):
        module_type = policy.setdefault(type_key, legacy_type)
        if type_key == "actor_type" and module_type == "task_moe":
            count = policy.setdefault(count_key, 2)
            if type(count) is not int or count != 2 or policy.get("critic_type") != "task_mlp":
                raise ValueError("task_moe requires two task action heads paired with the task_mlp critic")
            continue
        if type_key == "critic_type" and module_type == "task_mlp":
            if task_count != 2:
                raise ValueError("task_mlp requires critic_task_count=2 (ordinary and high platform)")
            count = policy.setdefault(count_key, 0)
            if type(count) is not int or count != 0:
                raise ValueError("task_mlp has no soft-routing experts; use critic_expert_num=0")
            continue
        if module_type not in ("mlp", "moe"):
            raise ValueError("Unsupported CTS {}: {}".format(type_key, module_type))
        if module_type == "mlp":
            policy[count_key] = 0
        else:
            count = policy.setdefault(count_key, 8)
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise ValueError("MoE {} must be a positive integer".format(count_key))
    enabled = policy.setdefault("residual_enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("residual_enabled must be a boolean")
    widths = policy.setdefault("residual_hidden_dims", [128, 64])
    if not isinstance(widths, (list, tuple)) or not widths or any(
            isinstance(width, bool) or not isinstance(width, int) or width < 1
            for width in widths):
        raise ValueError("Residual hidden dimensions must be positive integers")
    policy["residual_hidden_dims"] = list(widths)
    scales = policy.setdefault("residual_action_scales", None)
    if enabled:
        if policy["actor_type"] != "moe":
            raise ValueError("Action residual experiments require a MoE Actor")
        if not isinstance(scales, (list, tuple)) or not scales:
            raise ValueError("Enabled residual requires explicit per-action scales")
        if any(isinstance(scale, bool) or not math.isfinite(float(scale)) or float(scale) <= 0
               for scale in scales):
            raise ValueError("Residual scales must be finite and strictly positive")
        if "num_actions" in policy and len(scales) != policy["num_actions"]:
            raise ValueError("Residual action scales must have one entry per action")
        policy["residual_action_scales"] = [float(scale) for scale in scales]
    elif scales is not None:
        raise ValueError("Disabled residual must not configure action scales")
    validate_recovery_conditioning(
        policy.setdefault("recovery_conditioned", False), policy["actor_type"], task_count,
        policy.get("num_actions", 16), enabled, policy["student_frozen_terrain"],
    )
    return policy


def resolve_map_encoder_checkpoint(frozen, path, resuming):
    """A fresh frozen map encoder needs stage-one weights. Resume carries its own copy."""
    if path is None:
        if frozen and not resuming:
            raise ValueError("A fresh frozen terrain policy requires --map_encoder_checkpoint")
        return None
    if not frozen:
        raise ValueError("--map_encoder_checkpoint requires a frozen terrain policy")
    if resuming:
        raise ValueError("--resume restores its own terrain encoder; omit --map_encoder_checkpoint")
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(path):
        raise FileNotFoundError("Map encoder checkpoint does not exist: " + path)
    return path


def validate_checkpoint_policy(checkpoint, expected_policy, *, inference=False):
    """Match training structures; permit the archived G13 critic for student-only inference."""
    if expected_policy is None:
        return checkpoint
    policy = normalize_policy_config(checkpoint["policy_config"])
    expected = normalize_policy_config(expected_policy)
    if (inference and expected["critic_type"] == "task_mlp"
            and policy["critic_type"] == "moe" and policy["critic_expert_num"] == 8
            and policy["critic_task_count"] == 2 and policy["student_frozen_terrain"]):
        # Both G13 students predate the replacement of the training-only MoE critic.
        expected.update(critic_type="moe", critic_expert_num=8)
    spec = checkpoint.get("observation_config", {})
    if "num_critic_obs" in expected:
        privileged_width = sum(term["dim"] for term in spec.get("privileged_terms", ()))
        if expected["num_critic_obs"] != privileged_width:
            raise ValueError("Checkpoint privileged observation width does not match the selected experiment")
        # The archived G12 v6 requests the WF privileged frame plus one task ID.
        # Other raw-input task critics may still use the original WF schema.
        if (expected["critic_type"] == "task_mlp" and not expected["student_frozen_terrain"]
                and not expected["teacher_map_attention"] and not expected["teacher_frozen_terrain"]
                and privileged_width == observation_dimensions(default_observation_config())[2] + 1):
            validate_teacher_task_scan(spec)
    has_skill = any(term["name"] == "skill_id" for term in spec.get("proprioceptive_terms", ()))
    if ("observation_dims" in expected and expected["observation_dims"] != policy.get("observation_dims")
            or has_skill and "observation_dims" not in expected):
        if has_skill and expected["teacher_map_attention"] and policy["teacher_map_attention"]:
            raise ValueError("Checkpoint observation_dims include the legacy student skill_id. "
                             "Use a compatible explicit --init_from migration before changing student inputs.")
        raise ValueError("Checkpoint observation_dims do not match the selected experiment")
    if (expected["teacher_map_attention"] or expected["teacher_frozen_terrain"]) and not any(
            term["name"] == "skill_id" for term in spec.get("privileged_terms", ())):
        raise ValueError("The terrain teacher requires skill_id in the checkpoint's privileged observations")
    for key in STRUCTURE_KEYS:
        if policy[key] != expected[key]:
            raise ValueError(
                "Checkpoint {}={!r} does not match this experiment's {}={!r}. "
                "Use the matching experiment entry point or start a fresh training run."
                .format(key, policy[key], key, expected[key])
            )
    return checkpoint


def validate_checkpoint_actor(checkpoint, expected_actor_type, expected_actor_expert_num=None):
    """Reject cross-experiment checkpoints before restoring or exporting them."""
    if expected_actor_type is None:
        return checkpoint
    policy = normalize_policy_config(checkpoint["policy_config"])
    if policy["actor_type"] != expected_actor_type:
        raise ValueError(
            "Checkpoint actor_type={!r} does not match this experiment's actor_type={!r}. "
            "Use the matching experiment entry point or start a fresh training run."
            .format(policy["actor_type"], expected_actor_type)
        )
    if (expected_actor_expert_num is not None
            and policy["actor_expert_num"] != expected_actor_expert_num):
        raise ValueError(
            "Checkpoint actor_expert_num={} does not match this experiment's actor_expert_num={}."
            .format(policy["actor_expert_num"], expected_actor_expert_num)
        )
    return checkpoint


def validate_cts_checkpoint(checkpoint):
    if checkpoint.get("architecture") != ARCHITECTURE:
        raise ValueError("Expected a Nezha MoE-CTS checkpoint; other architectures cannot be resumed.")
    if checkpoint.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported MoE-CTS checkpoint format version")
    for key in ("model_state_dict", "policy_config", "observation_config"):
        if key not in checkpoint:
            raise ValueError("MoE-CTS checkpoint is missing " + key)
    policy = normalize_policy_config(checkpoint["policy_config"])
    # Detect metadata/weight disagreement before constructing any network.
    for type_key, prefix in (
        ("student_encoder_type", "student_moe_encoder.moe."),
        ("actor_type", "actor.moe."),
        ("critic_type", "critic.moe."),
    ):
        has_moe = any(key.startswith(prefix) for key in checkpoint["model_state_dict"])
        if has_moe != (policy[type_key] == "moe"):
            raise ValueError("Checkpoint {} disagrees with saved weights".format(type_key))
    state = checkpoint["model_state_dict"]
    if policy["critic_type"] == "moe":
        # Grouped Conv1d packs every task output of one expert into adjacent rows.
        rows = policy["critic_expert_num"] * policy["critic_task_count"]
        for suffix in ("weight", "bias"):
            tensor = state.get("critic.moe.experts.experts." + suffix)
            if not isinstance(tensor, torch.Tensor) or tensor.shape[:1] != (rows,):
                raise ValueError("Checkpoint critic_task_count or critic_expert_num disagrees with saved weights")
    task_heads = {key.split(".", 3)[2] for key in state if key.startswith("critic.heads.")}
    expected_heads = {"0", "1"} if policy["critic_type"] == "task_mlp" else set()
    if task_heads != expected_heads:
        raise ValueError("Checkpoint critic_type or task value heads disagree with saved weights")
    action_heads = {key.split(".", 3)[2] for key in state if key.startswith("actor.heads.")}
    task_actor = policy["actor_type"] == "task_moe"
    if (action_heads != ({"0", "1"} if task_actor else set())
            or any(key.startswith("actor.gate.") for key in state) != task_actor):
        raise ValueError("Checkpoint actor_type or task action heads disagree with saved weights")
    has_map_attention = any(key.startswith("teacher_encoder.map_attention.") for key in state)
    if has_map_attention != policy["teacher_map_attention"]:
        raise ValueError("Checkpoint teacher_map_attention disagrees with saved weights")
    has_frozen_terrain = any(key.startswith("teacher_encoder.terrain_encoder.") for key in state)
    if has_frozen_terrain != policy["teacher_frozen_terrain"]:
        raise ValueError("Checkpoint teacher_frozen_terrain disagrees with saved weights")
    student_map_prefix = "student_moe_encoder.terrain_encoder."
    has_student_map = any(key.startswith(student_map_prefix) for key in state)
    if has_student_map != policy["student_frozen_terrain"]:
        raise ValueError("Checkpoint student_frozen_terrain disagrees with saved weights")
    if has_frozen_terrain and has_student_map:
        # v1 shares one physical encoder. A conflicting second copy must not
        # overwrite the first as load_state_dict traverses the module tree.
        teacher_prefix = "teacher_encoder.terrain_encoder."
        teacher_map = {k[len(teacher_prefix):]: v for k, v in state.items() if k.startswith(teacher_prefix)}
        student_map = {k[len(student_map_prefix):]: v for k, v in state.items() if k.startswith(student_map_prefix)}
        if teacher_map.keys() != student_map.keys() or any(
                not torch.equal(v, student_map[k]) for k, v in teacher_map.items()):
            raise ValueError("Checkpoint contains conflicting weights for the shared frozen terrain encoder")
    has_residual = any(key.startswith("actor.residual.") for key in state)
    has_scales = "actor.residual_action_scales" in state
    if has_residual != policy["residual_enabled"] or has_scales != policy["residual_enabled"]:
        raise ValueError("Checkpoint residual configuration disagrees with saved weights")
    if has_scales:
        scales = state["actor.residual_action_scales"].detach().cpu()
        expected_scales = torch.tensor(policy["residual_action_scales"], dtype=scales.dtype)
        if scales.shape != expected_scales.shape or not torch.allclose(
                scales, expected_scales, rtol=1e-6, atol=1e-8):
            raise ValueError("Checkpoint residual action scales disagree with metadata")
    spec = checkpoint["observation_config"]
    validate_observation_config(spec)
    if policy["recovery_conditioned"]:
        validate_recovery_wheels(spec)
    runner = checkpoint.get("train_config", {}).get("runner", {})
    legacy_v6 = runner.get("experiment_key") == "g12_v6" and runner.get("experiment_revision") is None
    if task_actor or legacy_v6:
        validate_teacher_task_scan(spec)
    for key in DIMENSION_KEYS:
        if key not in policy:
            raise ValueError("Checkpoint policy_config is missing " + key)
    dims = [int(term["dim"]) for term in spec["proprioceptive_terms"]]
    privileged_dim = sum(int(term["dim"]) for term in spec["privileged_terms"])
    history = int(spec["history_length"])
    if spec.get("history_layout") != "term_major" or spec.get("history_order") != "oldest_first":
        raise ValueError("MoE-CTS requires term-major, oldest-first observations")
    expected = {
        "num_actor_obs": sum(dims) * history,
        "num_critic_obs": privileged_dim,
        "num_one_step_obs": sum(dims),
        "history_length": history,
        "observation_dims": dims,
    }
    for key, value in expected.items():
        if policy[key] != value:
            raise ValueError("Checkpoint observation schema disagrees with policy " + key)
    if policy["actor_type"] == "moe":
        width = sum(dims) + policy.get("latent_dim", 32) + int(policy["recovery_conditioned"])
        for layer in ("experts.backbone", "gating_network.0"):
            weight = state.get("actor.moe.{}.network.0.weight".format(layer))
            if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.size(1) != width:
                raise ValueError("Checkpoint recovery_conditioned or actor input width disagrees with saved weights")
    if policy["critic_type"] == "moe":
        width = privileged_dim + policy.get("latent_dim", 32) + int(policy["critic_label_input"])
        for layer in ("experts.backbone", "gating_network.0"):
            weight = state.get("critic.moe.{}.network.0.weight".format(layer))
            if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.size(1) != width:
                raise ValueError("Checkpoint critic_label_input or critic input width disagrees with saved weights")
    checkpoint["policy_config"] = policy
    return checkpoint


def load_cts_checkpoint(path, map_location="cpu"):
    # These are local training checkpoints, which also contain optimizer/config data.
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    return validate_cts_checkpoint(checkpoint)


def policy_from_checkpoint(checkpoint, device="cpu"):
    from rsl_rl.modules.actor_critic_moe_cts import ActorCriticMoECTS

    validate_cts_checkpoint(checkpoint)
    policy = ActorCriticMoECTS(**copy.deepcopy(checkpoint["policy_config"]),
                              observation_config=checkpoint["observation_config"]).to(device)
    policy.load_state_dict(checkpoint["model_state_dict"], strict=True)
    policy.observation_config = copy.deepcopy(checkpoint["observation_config"])
    policy.control_config = copy.deepcopy(checkpoint.get("control_config", {}))
    return policy.eval()
