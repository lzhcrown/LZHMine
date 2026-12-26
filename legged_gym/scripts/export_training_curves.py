"""Export G12 TensorBoard scalars after training, without Isaac Gym or PyTorch.

Run from the project root. Select --suite v13 for the eight MoE configurations
or keep the default v12 A-E controls. Each run gets an unfiltered CSV. The comparison
tables align runs by TensorBoard step, with one column per run. Repeat --tag
to choose comparison curves instead of the defaults. Missing points stay blank.
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader

if __package__:
    from ._bootstrap import configure_runtime
else:
    from _bootstrap import configure_runtime

configure_runtime()
from experiments.registry import G12_V13_MOE_GROUPS


GROUPS = {
    "g12_v12_single": "A",
    "g12_v12_label_single": "B",
    "g12_v12": "C",
    "g12_v12_random_dual": "D",
    "g12_v12_label_dual": "E",
}
SUITES = {"v12": GROUPS, "v13": G12_V13_MOE_GROUPS}
DEFAULT_TAGS = (
    "Train/teacher_reward", "Train/student_reward", "Train/ordinary_reward", "Train/high_platform_reward",
    "Loss/value", "Loss/mean_latent_loss",
    "Episode/stair_full_flight_rate", "Episode/stair_failure_rate", "Episode/stair_supported_risers",
    "Dog27/turn_ang_vel_xy_rms", "Dog27/turn_yaw_mae", "Dog27/turn_xy_speed",
    "Dog27/lateral_ang_vel_xy_rms", "Dog27/lateral_mae",
    "Routing/head1_fraction",
    *("Terrain/{}/level_{}".format(t, m) for t in ("stairs_up", "stairs_down", "platform_pit", "platform_block")
      for m in ("mean", "max")),
    *("Value/{}/{}".format(t, m) for t in ("ordinary", "high_platform")
      for m in ("normalized_rmse", "explained_variance", "return_mean", "return_std",
                "raw_advantage_mean", "raw_advantage_std")),
)


def discover(root, groups=GROUPS):
    """Keep distinct run directories separate, including restarts with the same seed."""
    for folder in sorted({p.parent for p in root.rglob("events.out.tfevents.*") if p.is_file()}):
        config = folder / "config.json"
        training = json.loads(config.read_text(encoding="utf-8")).get("training", {}) if config.exists() else {}
        key = training.get("runner", {}).get("experiment_key") or folder.parent.name
        if key in groups:
            yield folder, key, training.get("seed", "")


def read_scalars(folder):
    # The CTS runner writes SummaryWriter.add_scalar (simple_value) events.
    # Process one run at a time without TensorBoard's display subsampling.
    rows = {}
    for path in sorted(folder.glob("events.out.tfevents.*")):
        for event in LegacyEventFileLoader(str(path)).Load():
            for value in event.summary.value:
                if not value.HasField("simple_value"):
                    continue
                row = rows.setdefault(event.step, {})
                tag = sys.intern(value.tag)
                previous = row.get(tag)
                if previous is None or event.wall_time >= previous[0]:
                    row[tag] = (event.wall_time, value.simple_value)
    return rows


def write_table(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def export(root, output, tags, suite="v12"):
    groups = SUITES[suite]
    runs = list(discover(root, groups))
    if not runs:
        raise ValueError("No G12 {} event logs under {}".format(suite, root))
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory to preserve existing exports")
    index, columns = [], []
    comparisons = {tag: [] for tag in tags}
    for folder, key, seed in sorted(runs, key=lambda r: (groups[r[1]], r[0])):
        rows = read_scalars(folder)
        if not rows:
            print("No scalar events in", folder)
            continue
        group = groups[key]
        run_id = "{}_seed{}_run{:03d}".format(group, seed if seed != "" else "NA", len(index) + 1)
        steps = sorted(rows)
        names = sorted({name for row in rows.values() for name in row})
        path = Path("runs") / (run_id + ".csv")
        write_table(output / path, ["iteration", "completed_iterations", *names],
                    ([step, step + 1, *(rows[step].get(name, (None, ""))[1] for name in names)]
                     for step in steps))
        columns.append(run_id)
        index.append([run_id, group, key, seed, str(folder), len(steps), steps[0], steps[-1], str(path)])
        for tag, series in comparisons.items():
            series.append({step: row[tag][1] for step, row in rows.items() if tag in row})
        print("{}: {} iterations, {} tags".format(run_id, len(steps), len(names)), flush=True)
        del rows
    if not index:
        raise ValueError("No recorded CTS scalars in the selected event files")
    write_table(output / "runs.csv", ["run_id", "group", "experiment", "seed", "source", "rows",
                                     "first_iteration", "last_iteration", "csv_path"], index)
    for tag, series in comparisons.items():
        steps = sorted(set().union(*series))
        if not steps:
            print("No points for", tag)
            continue
        filename = tag.replace("/", "__").replace("\\", "__") + ".csv"
        write_table(output / "compare" / filename, ["iteration", "completed_iterations", *columns],
                    ([s, s + 1, *(run.get(s, "") for run in series)] for s in steps))
    print("Exported {} runs to {}".format(len(index), output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=tuple(SUITES), default="v12")
    parser.add_argument("--log-dir", type=Path, default=Path("logs/nezha_moe_cts"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--tag", action="append", help="Exact comparison tag, e.g. Value/high_platform/normalized_rmse")
    args = parser.parse_args()
    destination = args.output_dir or Path(f"logs/g12_{args.suite}_csv") / datetime.now().strftime("%Y%m%d_%H%M%S")
    tags = DEFAULT_TAGS
    if args.suite == "v13":
        tags = tuple(tag for tag in tags if not tag.startswith("Routing/")) + (
            "Experts/gate_entropy", "ActorExperts/gate_entropy", "CriticExperts/gate_entropy",
            "Perf/total_timesteps", "Perf/fps",
        )
    try:
        export(args.log_dir.resolve(), destination.resolve(), args.tag or tags, args.suite)
    except (OSError, ValueError) as error:
        parser.error(str(error))
