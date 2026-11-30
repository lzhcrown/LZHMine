"""Replay and export an original G12 checkpoint using its own environment and policy snapshot."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.registry import ARCHIVED_PLATFORM_EXPERIMENTS, PLATFORM_V1_EXPERIMENT, POLICY_DIR, get_experiment
from legged_gym.scripts._bootstrap import configure_runtime


if __name__ == "__main__":
    configure_runtime(isaac_gym=True)
    from legged_gym.scripts.play_nezha_moe_cts import PLAY_ARGUMENTS, get_args, play

    args = get_args(extra_custom_parameters=PLAY_ARGUMENTS + [
        {"name": "--group", "type": str, "choices": tuple(ARCHIVED_PLATFORM_EXPERIMENTS), "required": True},
    ])
    args.experiment_name = "nezha_moe_cts/" + ARCHIVED_PLATFORM_EXPERIMENTS[args.group]
    # StudentPlayEnv restores this G12 environment from the archive before creating the robot.
    play(args, task_name=get_experiment(PLATFORM_V1_EXPERIMENT).TASK_NAME,
         export_path=POLICY_DIR / (args.group + ".pt"), archived_group=args.group)
