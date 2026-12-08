"""Run one Isaac Gym play step and export a MuJoCo student for each available experiment."""

import argparse
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.registry import (
    ARCHIVED_PLATFORM_EXPERIMENTS, EXPERIMENT_KEYS, REPO_ROOT, archived_experiment_name, get_experiment,
)
from legged_gym.scripts.export_nezha_moe_cts import resolve_checkpoint
from rsl_rl.utils.cts_checkpoint import load_cts_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    archived_only = tuple(key for key in ARCHIVED_PLATFORM_EXPERIMENTS if key not in EXPERIMENT_KEYS)
    mixed_with_wf_history = {
        key for key, (_, revisions) in ARCHIVED_PLATFORM_EXPERIMENTS.items()
        if key in EXPERIMENT_KEYS and None in revisions
    }
    groups = EXPERIMENT_KEYS + archived_only
    parser.add_argument("--groups", nargs="+", choices=groups, default=groups,
                        help="Export only these experiments (default: all experiments with checkpoints).")
    args = parser.parse_args()
    exported = []
    failed = []
    scripts = REPO_ROOT / "experiments"
    for key in args.groups:
        archived = key in archived_only
        experiment = archived_experiment_name(key) if archived else get_experiment(key).RUNNER["experiment_name"]
        try:
            checkpoint = resolve_checkpoint(experiment=experiment)
            if key in mixed_with_wf_history:
                # The unversioned WF model and the height-conditioned mixed course share a log directory.
                runner = load_cts_checkpoint(checkpoint)["train_config"]["runner"]
                archived = runner.get("experiment_revision") is None
        except FileNotFoundError:
            print("Skipping {} (no trained model)".format(key), flush=True)
            continue
        except Exception as exc:
            print("{}: {}".format(key, exc), file=sys.stderr)
            failed.append(key)
            continue
        entry = ([str(scripts / "play_archived.py"), "--group", key] if archived
                 else [str(scripts / key / "play.py")])
        print("Playing {} from {}".format(key, checkpoint), flush=True)
        result = subprocess.run([
            sys.executable, *entry,
            "--checkpoint_path", checkpoint, "--headless", "--terrain", "plane",
            "--sim_device", "cpu", "--rl_device", "cpu", "--pipeline", "cpu",
            "--num_threads", "1", "--play_num_envs", "1", "--play_steps", "1",
        ])
        if result.returncode:
            failed.append(key)
        else:
            exported.append(key)
    print("Exported {} policies: {}".format(len(exported), ", ".join(exported)))
    if failed:
        print("Failed experiments: {}".format(", ".join(failed)), file=sys.stderr)
    return 1 if failed or not exported else 0


if __name__ == "__main__":
    sys.exit(main())
