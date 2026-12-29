"""Run one Isaac Gym play step and export a MuJoCo student for each available experiment."""

import argparse
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.registry import EXPERIMENT_KEYS, REPO_ROOT, get_experiment
from legged_gym.scripts.export_nezha_moe_cts import resolve_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=EXPERIMENT_KEYS, default=EXPERIMENT_KEYS,
                        help="Export only these experiments (default: all experiments with checkpoints).")
    args = parser.parse_args()
    exported = []
    failed = []
    scripts = REPO_ROOT / "experiments"
    for key in args.groups:
        experiment = get_experiment(key).RUNNER["experiment_name"]
        try:
            checkpoint = resolve_checkpoint(experiment=experiment)
        except FileNotFoundError:
            print("Skipping {} (no trained model)".format(key), flush=True)
            continue
        except Exception as exc:
            print("{}: {}".format(key, exc), file=sys.stderr)
            failed.append(key)
            continue
        print("Playing {} from {}".format(key, checkpoint), flush=True)
        result = subprocess.run([
            sys.executable, str(scripts / key / "play.py"),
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
