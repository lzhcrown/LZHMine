"""Train the four remaining G12 v13 MoE ablations sequentially, one process per group."""

import argparse
from pathlib import Path
import shlex
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.registry import G12_V13_MOE_GROUPS, REPO_ROOT


GROUPS = (
    "g12_v13_actor_moe",
    "g12_v13_critic_moe",
    "g12_v13_mlp",
    "g12_v13_student_moe",
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--num_envs", type=int, default=4096, help="Parallel environments per group.")
    parser.add_argument("--max_iterations", type=int, default=20000, help="Iterations per group.")
    parser.add_argument("--seed", type=int, default=10, help="Use the same seed for every group.")
    parser.add_argument("--start-at", choices=GROUPS, default=GROUPS[0],
                        help="Skip earlier groups and train the selected group from scratch.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without launching Isaac Gym.")
    args = parser.parse_args(argv)
    if args.num_envs < 2 or args.max_iterations < 1:
        parser.error("--num_envs must be at least 2 and --max_iterations must be positive")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be a fixed nonnegative 32-bit integer")

    groups = GROUPS[GROUPS.index(args.start_at):]
    for index, key in enumerate(groups, 1):
        entry = REPO_ROOT / "experiments" / key / "train.py"
        command = [
            sys.executable, "-u", str(entry), "--from_scratch", "--headless",
            "--num_envs", str(args.num_envs), "--max_iterations", str(args.max_iterations),
            "--seed", str(args.seed),
        ]
        print(f"[{index}/{len(groups)}] {G12_V13_MOE_GROUPS[key]}  {shlex.join(command)}", flush=True)
        if args.dry_run:
            continue

        # A checkpoint from an earlier run must not count as this run's completion.
        log_root = REPO_ROOT / "logs" / "nezha_moe_cts" / key
        previous = set(log_root.glob("*"))
        try:
            result = subprocess.run(command, cwd=REPO_ROOT)
        except KeyboardInterrupt:
            print(f"Queue interrupted at {key}. No further groups launched.", file=sys.stderr)
            return 130
        if result.returncode:
            print(f"Queue stopped at {key} (exit {result.returncode}).", file=sys.stderr)
            return result.returncode if result.returncode > 0 else 128 - result.returncode
        final = next((p for p in log_root.glob(f"*/model_{args.max_iterations}.pt")
                      if p.parent not in previous and p.is_file() and p.stat().st_size), None)
        if final is None:
            print(f"Queue stopped at {key}: no new model_{args.max_iterations}.pt in {log_root}.",
                  file=sys.stderr)
            return 1
        print(f"Finished {key}: {final}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
