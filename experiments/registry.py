"""Pure-Python experiment catalog; importing it does not load Isaac Gym."""

import copy
import importlib
from pathlib import Path


G7_V1_EXPERIMENT = "g7_v1"
G7_V2_EXPERIMENT = "g7_v2"
G7_V3_EXPERIMENT = "g7_v3"
G7_V4_EXPERIMENT = "g7_v4"
RECOVERY_EXPERIMENT_KEYS = (G7_V3_EXPERIMENT, G7_V4_EXPERIMENT)
PLATFORM_V9_EXPERIMENT = "g12_v9"
PLATFORM_V10_EXPERIMENT = "g12_v10"
PLATFORM_V11_EXPERIMENT = "g12_v11"
PLATFORM_V12_EXPERIMENT = "g12_v12"
PLATFORM_V13_EXPERIMENT = "g12_v13"
PLATFORM_V14_EXPERIMENT = "g12_v14"
G13_V1_EXPERIMENT = "g13_v1"
# Bits identify the Student encoder, Actor and Critic, in that order.
G12_V13_MOE_GROUPS = {
    "g12_v13_mlp": "M000",
    "g12_v13_student_moe": "M100",
    "g12_v13_actor_moe": "M010",
    "g12_v13_student_actor_moe": "M110",
    "g12_v13_critic_moe": "M001",
    "g12_v13_student_critic_moe": "M101",
    "g12_v13_actor_critic_moe": "M011",
    PLATFORM_V13_EXPERIMENT: "M111",
}
G12_V13_ABLATION_KEYS = tuple(key for key in G12_V13_MOE_GROUPS if key != PLATFORM_V13_EXPERIMENT)
# Legbot v9 saved separate stair, platform and ordinary value outputs.
G12_V9_LEGBOT_REVISIONS = ("legbot_terrain_tasks", "legbot_v3_speed_curriculum")
# Height-conditioned mixed-course policies, grouped by their saved revisions.
G12_W1W2_REVISIONS = {
    PLATFORM_V9_EXPERIMENT: (*G12_V9_LEGBOT_REVISIONS, "v11_dog27_tracking_2_leg_motion_0p005"),
    PLATFORM_V10_EXPERIMENT: ("v4_stability_contact",),
    PLATFORM_V11_EXPERIMENT: ("v4_dog27_ordinary", "v4_dog27_platform_smoothing_0p008"),
    PLATFORM_V12_EXPERIMENT: ("v9_dog27_stair_progress_stall_0p25",),
    PLATFORM_V13_EXPERIMENT: ("v12_privileged_wheel_contacts",),
    PLATFORM_V14_EXPERIMENT: ("v13_unified_observations",),
    **{key: ("v13_matched_" + G12_V13_MOE_GROUPS[key],) for key in G12_V13_ABLATION_KEYS},
}
MIXED_COURSE_EXPERIMENT_KEYS = tuple(G12_W1W2_REVISIONS)
COURSE_EXPERIMENT_KEYS = (G7_V1_EXPERIMENT, G7_V2_EXPERIMENT, *RECOVERY_EXPERIMENT_KEYS,
                          *MIXED_COURSE_EXPERIMENT_KEYS, G13_V1_EXPERIMENT)
EXPERIMENT_KEYS = COURSE_EXPERIMENT_KEYS
ALL_MOE_EXPERIMENT_KEYS = tuple(key for key in COURSE_EXPERIMENT_KEYS if key not in G12_V13_ABLATION_KEYS)
DEFAULT_EXPERIMENT = PLATFORM_V12_EXPERIMENT
DEFAULT_TASK_NAME = "nezha_cts_" + DEFAULT_EXPERIMENT
REPO_ROOT = Path(__file__).resolve().parents[1]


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


def validate_experiment_revision(key, checkpoint, *, allow_archived=False):
    """Keep task-specific checkpoints paired with their training configuration."""
    runner = checkpoint.get("train_config", {}).get("runner", {})
    source = runner.get("experiment_key")
    if key == source == G13_V1_EXPERIMENT and runner.get("experiment_revision") != get_experiment(key).REVISION:
        raise ValueError("Expected a g13_v1 checkpoint with independent recovery samples")
    if key == source and key in RECOVERY_EXPERIMENT_KEYS:
        if runner.get("experiment_revision") != get_experiment(key).RUNNER["experiment_revision"]:
            raise ValueError(f"Expected the Dog27 Recovery {key} revision. Use a new 12-action checkpoint.")
    if source == key and key in G12_W1W2_REVISIONS:
        revision = get_experiment(key).RUNNER["experiment_revision"]
        saved_revision = runner.get("experiment_revision")
        if saved_revision != revision and not (allow_archived and saved_revision in G12_W1W2_REVISIONS[key]):
            raise ValueError(f"Expected a {key} {revision} checkpoint. This checkpoint uses an earlier revision.")
    if key is None or key == source:
        return
    if key in COURSE_EXPERIMENT_KEYS or source in COURSE_EXPERIMENT_KEYS:
        raise ValueError(f"Expected a checkpoint from {key}, got {source!r}.")


def configure_experiment(train_cfg, key):
    """Create isolated config instances while keeping common PPO defaults."""
    experiment = get_experiment(key)
    train_cfg = clone_config(train_cfg)
    if hasattr(experiment, "SEED"):
        train_cfg.seed = experiment.SEED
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
