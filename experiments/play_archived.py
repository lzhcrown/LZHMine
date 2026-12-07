"""Replay and export a historical platform checkpoint with its saved environment and policy."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.registry import (
    ARCHIVED_PLATFORM_EXPERIMENTS, PLATFORM_V1_EXPERIMENT, POLICY_DIR,
    archived_experiment_name, get_experiment,
)
from legged_gym.scripts._bootstrap import configure_runtime


if __name__ == "__main__":
    configure_runtime(isaac_gym=True)
    from legged_gym.scripts.play_nezha_moe_cts import PLAY_ARGUMENTS, get_args, play

    args = get_args(extra_custom_parameters=PLAY_ARGUMENTS + [
        {"name": "--group", "type": str, "choices": tuple(ARCHIVED_PLATFORM_EXPERIMENTS), "required": True},
    ])
    args.experiment_name = archived_experiment_name(args.group)
    # Unversioned platform snapshots (including the original g12_v4) use the WF environment.
    _, revisions = ARCHIVED_PLATFORM_EXPERIMENTS[args.group]
    base = PLATFORM_V1_EXPERIMENT if revisions == (None,) else args.group
    play(args, task_name=get_experiment(base).TASK_NAME,
         export_path=POLICY_DIR / (args.group + ".pt"), archived_group=args.group)
