"""Pure-Python experiment catalog; importing it does not load Isaac Gym."""

import copy
import importlib
from pathlib import Path


LEGACY_EXPERIMENT_KEYS = (
    "g0_mlp", "g1_student_moe", "g2_actor_moe", "g3_student_actor_moe",
    "g4_critic_moe", "g5_student_critic_moe", "g6_actor_critic_moe", "g7_all_moe",
)
RESIDUAL_EXPERIMENT_KEYS = (
    "g8_all_moe_control", "g9_all_moe_residual", "g10_all_moe_temporal",
    "g11_all_moe_residual_temporal",
)
G7_PLATFORM1_EXPERIMENT = "g7_platform1"
G7_PLATFORM2_EXPERIMENT = "g7_platform2"
G7_PLATFORM_EXPERIMENT_KEYS = (G7_PLATFORM1_EXPERIMENT, G7_PLATFORM2_EXPERIMENT)
PLATFORM_EXPERIMENT = "g12_high_platform"
PLATFORM_V1_EXPERIMENT = "g12_v1"
PLATFORM_V2_EXPERIMENT = "g12_v2"
PLATFORM_V3_EXPERIMENT = "g12_v3"
SKILL_V1_EXPERIMENT = "g13_v1"
SKILL_V2_EXPERIMENT = "g13_v2"
SKILL_EXPERIMENT_KEYS = (SKILL_V1_EXPERIMENT, SKILL_V2_EXPERIMENT)
TASK_CRITIC_EXPERIMENT_KEYS = (PLATFORM_V3_EXPERIMENT, *SKILL_EXPERIMENT_KEYS)
VERSIONED_PLATFORM_EXPERIMENT_KEYS = (PLATFORM_V1_EXPERIMENT, PLATFORM_V2_EXPERIMENT, *TASK_CRITIC_EXPERIMENT_KEYS)
PLATFORM_EXPERIMENT_KEYS = G7_PLATFORM_EXPERIMENT_KEYS + (PLATFORM_EXPERIMENT,) + VERSIONED_PLATFORM_EXPERIMENT_KEYS
EXPERIMENT_KEYS = LEGACY_EXPERIMENT_KEYS + RESIDUAL_EXPERIMENT_KEYS + PLATFORM_EXPERIMENT_KEYS
ALL_MOE_EXPERIMENT_KEYS = ("g7_all_moe",) + RESIDUAL_EXPERIMENT_KEYS + tuple(
    key for key in PLATFORM_EXPERIMENT_KEYS if key not in TASK_CRITIC_EXPERIMENT_KEYS
)
DEFAULT_EXPERIMENT = "g1_student_moe"
REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = REPO_ROOT / "deploy/deploy_mujoco/nezha/policy"
# Inference alias -> (training key, saved revision). Unversioned snapshots use None.
ARCHIVED_PLATFORM_EXPERIMENTS = {
    "g7_platform2_legacy": (G7_PLATFORM2_EXPERIMENT, None),
    "g7_platform2_dreamwaq_cts_env": (G7_PLATFORM2_EXPERIMENT, "dreamwaq_cts_env"),
    "g12_v2_legacy": (PLATFORM_V2_EXPERIMENT, None),
    "g12_v3_legacy": (PLATFORM_V3_EXPERIMENT, None),
    "g12_v4": ("g12_v4", None), "g12_v5": ("g12_v5", None), "g12_v6": ("g12_v6", None),
}


def archived_experiment_name(alias):
    key, revision = ARCHIVED_PLATFORM_EXPERIMENTS[alias]
    return "nezha_moe_cts/" + (key if revision is None else key + "_" + revision)


def validate_archived_checkpoint(alias, checkpoint):
    source, revision = ARCHIVED_PLATFORM_EXPERIMENTS[alias]
    saved = checkpoint.get("train_config", {}).get("runner", {})
    if (saved.get("experiment_key") != source or saved.get("experiment_revision") != revision
            or saved.get("experiment_name") != archived_experiment_name(alias)):
        raise ValueError("Expected an original {} checkpoint for {}".format(source, alias))
    if not checkpoint.get("environment_config"):
        raise ValueError("Archived play requires the saved environment_config")


def clone_config(config):
    """Copy public settings, including mutable defaults inherited from classes.

    Gym's BaseConfig instantiates nested classes but leaves list/dict defaults
    on their classes. A plain deepcopy of those instances still shares those
    defaults, so materialize public fields on each copied instance as well.
    """
    if not hasattr(config, "__dict__"):
        return copy.deepcopy(config)
    result = copy.deepcopy(config)
    for name in dir(config):
        if name.startswith("_"):
            continue
        value = getattr(config, name)
        if not callable(value):
            setattr(result, name, clone_config(value))
    return result


def get_experiment(key):
    if key not in EXPERIMENT_KEYS:
        raise ValueError("Unknown CTS experiment: {}".format(key))
    return importlib.import_module("experiments.{}.config".format(key))


def validate_experiment_revision(key, checkpoint):
    """Guard reward comparisons that share a policy shape, including reused names."""
    if key == G7_PLATFORM1_EXPERIMENT:
        source = checkpoint.get("train_config", {}).get("runner", {}).get("experiment_key")
        if source != key:
            raise ValueError(f"Expected a checkpoint from {key}, got {source!r}.")
        return
    if key not in (G7_PLATFORM2_EXPERIMENT, PLATFORM_V2_EXPERIMENT, PLATFORM_V3_EXPERIMENT):
        return
    revision = get_experiment(key).RUNNER["experiment_revision"]
    saved = checkpoint.get("train_config", {}).get("runner", {})
    if saved.get("experiment_key") != key or saved.get("experiment_revision") != revision:
        raise ValueError(f"Expected {key} checkpoint revision {revision!r}. Select a checkpoint from this experiment.")


def configure_experiment(train_cfg, key):
    """Create isolated config instances while keeping common PPO defaults."""
    experiment = get_experiment(key)
    train_cfg = clone_config(train_cfg)
    for section, overrides in (("policy", experiment.POLICY),
                               ("algorithm", getattr(experiment, "ALGORITHM", {})),
                               ("runner", experiment.RUNNER)):
        if not overrides:
            continue
        target = getattr(train_cfg, section)
        for name, value in overrides.items():
            setattr(target, name, copy.deepcopy(value))
    return train_cfg


def export_path(key):
    return str(REPO_ROOT / get_experiment(key).EXPORT_PATH)
