"""Shared CTS experiment setup and entry points with lazy runtime imports."""

from experiments.registry import (
    G12_ARCHIVED_DUAL_REVISIONS, G12_V2_GENESIS_TRIPLE_REVISIONS, G12_V4_ABLATION_KEYS, G12_V9_LEGBOT_REVISIONS,
    PLATFORM_V1_EXPERIMENT, PLATFORM_V2_EXPERIMENT, PLATFORM_V9_EXPERIMENT,
    export_path, get_experiment, validate_experiment_revision,
)
from legged_gym.scripts._bootstrap import configure_runtime


def inference_experiment_config(key, checkpoint, expected_policy=None):
    """Select the original environment and architecture for a saved CTS student."""
    validate_experiment_revision(key, checkpoint, allow_archived=True)
    if key is None:
        return None, expected_policy
    experiment = get_experiment(key)
    if expected_policy is None:
        expected_policy = experiment.POLICY
    revision = checkpoint.get("train_config", {}).get("runner", {}).get("experiment_revision")
    if key == PLATFORM_V1_EXPERIMENT and revision is None:
        # Unversioned v1 used a WF map and two critic outputs, without a height command.
        return get_experiment("g7_all_moe").TASK_NAME, expected_policy
    if revision in G12_ARCHIVED_DUAL_REVISIONS.get(key, ()):
        return experiment.TASK_NAME, dict(expected_policy, critic_task_count=2)
    if ((key == PLATFORM_V2_EXPERIMENT and revision in G12_V2_GENESIS_TRIPLE_REVISIONS)
            or (key == PLATFORM_V9_EXPERIMENT and revision in G12_V9_LEGBOT_REVISIONS)):
        return experiment.TASK_NAME, dict(expected_policy, critic_task_count=3)
    if key in G12_V4_ABLATION_KEYS and revision is None:
        # G0–G6 originally shared the unmodified G7 WF environment and had one value output.
        return get_experiment("g7_all_moe").TASK_NAME, dict(expected_policy, critic_task_count=1)
    return experiment.TASK_NAME, expected_policy


def train_main(key):
    experiment = get_experiment(key)
    configure_runtime(isaac_gym=True)
    # The training module imports Isaac Gym before PyTorch.
    from legged_gym.scripts.train_nezha_moe_cts import train, training_args

    return train(training_args(), task_name=experiment.TASK_NAME)


def play_main(key):
    experiment = get_experiment(key)
    configure_runtime(isaac_gym=True)
    from legged_gym.scripts.play_nezha_moe_cts import PLAY_ARGUMENTS, get_args, play

    args = get_args(extra_custom_parameters=PLAY_ARGUMENTS)
    return play(
        args,
        task_name=experiment.TASK_NAME,
        export_path=export_path(key),
        expected_policy=experiment.POLICY,
    )


def export_main(key):
    experiment = get_experiment(key)
    configure_runtime()
    from legged_gym.scripts.export_nezha_moe_cts import export, parse_args

    args = parse_args(
        default_experiment=experiment.RUNNER["experiment_name"],
        default_output=export_path(key),
    )
    return export(
        args,
        expected_policy=experiment.POLICY,
        experiment_key=key,
    )
