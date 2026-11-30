#!/usr/bin/env python
"""Export a WF-CTS student without importing Isaac Gym or requiring a GPU."""

import argparse
import filecmp
import os
import re
from pathlib import Path

if __package__:
    from ._bootstrap import configure_runtime
else:
    from _bootstrap import configure_runtime

configure_runtime()

import torch

from experiments.registry import (
    ARCHIVED_PLATFORM_EXPERIMENTS, DEFAULT_EXPERIMENT, G7_PLATFORM2_EXPERIMENT, PLATFORM_V2_EXPERIMENT,
    PLATFORM_V3_EXPERIMENT, archived_experiment_name, export_path, get_experiment,
)
from rsl_rl.utils.cts_checkpoint import (
    load_cts_checkpoint, policy_from_checkpoint, validate_checkpoint_actor, validate_checkpoint_policy,
)
from rsl_rl.utils.cts_export import CTSStudentExporter


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
EXPERIMENT = "nezha_moe_cts/g1_student_moe"
DEFAULT_EXPORT_PATH = export_path(DEFAULT_EXPERIMENT)


def _latest_model(directory, accepts=None):
    candidates = []
    for path in directory.glob("model_*.pt"):
        match = re.fullmatch(r"model_(\d+)\.pt", path.name)
        if match and path.is_file():
            candidates.append((int(match.group(1)), path))
    return next((entry for entry in sorted(candidates, reverse=True)
                 if accepts is None or accepts(entry[1])), None)


def _newer_checkpoint(first, second):
    if first is None:
        return second
    if second is None:
        return first
    if first[0] == second[0] and not filecmp.cmp(first[1], second[1], shallow=False):
        raise ValueError("Different checkpoints at iteration {}: {} and {}. Select an explicit checkpoint."
                         .format(first[0], first[1], second[1]))
    return max(first, second)


def _uploaded_model(logs, experiment):
    # A short upload folder may contain more than one revision of a training recipe.
    for key in (G7_PLATFORM2_EXPERIMENT, PLATFORM_V2_EXPERIMENT, PLATFORM_V3_EXPERIMENT):
        current = get_experiment(key).RUNNER
        names = {rev: archived_experiment_name(alias)
                 for alias, (source, rev) in ARCHIVED_PLATFORM_EXPERIMENTS.items() if source == key}
        names[current["experiment_revision"]] = current["experiment_name"]
        if experiment not in names.values():
            continue

        def matches(path):
            runner = load_cts_checkpoint(str(path), map_location="cpu").get("train_config", {}).get("runner", {})
            if runner.get("experiment_key") != key:
                raise ValueError("Checkpoint in {} has a different experiment key".format(path))
            revision = runner.get("experiment_revision")
            if revision not in names:
                raise ValueError("Unknown checkpoint revision {!r} in {}".format(revision, path))
            saved_name = names[revision]
            if runner.get("experiment_name") != saved_name:
                raise ValueError("Inconsistent experiment name and revision in {}".format(path))
            return saved_name == experiment

        uploaded = _latest_model(logs / key, matches)
        if experiment != names[None]:
            uploaded = _newer_checkpoint(uploaded, _latest_model(logs / Path(experiment).name))
        return uploaded
    return _latest_model(logs / Path(experiment).name)


def resolve_checkpoint(checkpoint=None, run=None, experiment=EXPERIMENT):
    if checkpoint:
        path = os.path.abspath(checkpoint)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        return path
    logs = Path(REPO_ROOT) / "logs"
    root = logs / experiment
    uploaded = None
    if run not in (None, "-1", "latest"):
        run_dirs = [root / run]
    else:
        run_dirs = sorted((p for p in root.glob("*") if p.is_dir() and p.name not in ("exported", "play")),
                          key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
        run_dirs.append(root)
        if Path(experiment).parent == Path("nezha_moe_cts"):
            uploaded = _uploaded_model(logs, experiment)
    for directory in run_dirs:
        trained = _latest_model(directory)
        if trained is None:
            continue
        return str(_newer_checkpoint(trained, uploaded)[1])
    if uploaded is not None:
        return str(uploaded[1])
    raise FileNotFoundError("No model_<iteration>.pt for {} (run: {})".format(experiment, run or "latest"))


def export(args, expected_actor_type=None, expected_actor_expert_num=None, expected_policy=None, experiment_key=None):
    from experiments.registry import validate_experiment_revision

    path = resolve_checkpoint(args.checkpoint, args.run, getattr(args, "experiment", EXPERIMENT))
    checkpoint = load_cts_checkpoint(path, map_location="cpu")
    validate_experiment_revision(experiment_key, checkpoint)
    validate_checkpoint_policy(checkpoint, expected_policy, inference=True)
    validate_checkpoint_actor(checkpoint, expected_actor_type, expected_actor_expert_num)
    policy = policy_from_checkpoint(checkpoint, device="cpu").eval()
    output = os.path.abspath(args.output or DEFAULT_EXPORT_PATH)
    CTSStudentExporter(policy, checkpoint["observation_config"], checkpoint.get("control_config")).export(output)
    scripted = torch.jit.load(output, map_location="cpu").eval()
    with torch.inference_mode():
        probe = torch.randn(3, policy.num_actor_obs)
        scan = None
        if policy.student_frozen_terrain:
            scan_dim = policy.student_scan_slice.stop - policy.student_scan_slice.start
            scan = torch.randn(probe.size(0), scan_dim)
        expected, expected_probabilities, expected_actor_probabilities, _, _ = (
            policy.act_inference_with_diagnostics(probe, scan)
        )
        actual = scripted(probe, scan)
        probabilities = scripted.get_expert_probabilities(probe, scan)
        actor_probabilities = scripted.get_actor_expert_probabilities(probe, scan)
    if actual.shape != (3, policy.num_actions) or not torch.allclose(actual, expected, atol=1e-6, rtol=1e-5):
        raise RuntimeError("Exported student differs from the checkpoint policy")
    if (probabilities.shape != (3, scripted.get_num_experts())
            or not torch.allclose(probabilities, expected_probabilities, atol=1e-6, rtol=1e-5)):
        raise RuntimeError("Exported student expert probabilities differ from the checkpoint policy")
    if (actor_probabilities.shape != (3, scripted.get_num_actor_experts())
            or not torch.allclose(actor_probabilities, expected_actor_probabilities, atol=1e-6, rtol=1e-5)):
        raise RuntimeError("Exported actor expert probabilities differ from the checkpoint policy")
    print("checkpoint: {}".format(path))
    print("student:    {}".format(output))
    scan_description = " + height_scan [N,{}]".format(scan.size(1)) if scan is not None else ""
    print("validated:  history [N,{}]{}, actions [N,{}], student experts [N,{}], actor {} experts [N,{}]".format(
        policy.num_actor_obs, scan_description, policy.num_actions, scripted.get_num_experts(),
        scripted.get_actor_type(), scripted.get_num_actor_experts(),
    ))
    return output


def parse_args(default_experiment=EXPERIMENT, default_output=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="Explicit model_<iteration>.pt path")
    parser.add_argument("--run", help="Run name, absolute run directory, or latest (default)")
    parser.add_argument("--experiment", default=default_experiment)
    parser.add_argument("--output", default=default_output,
                        help="Exported policy path (default: {})".format(default_output or DEFAULT_EXPORT_PATH))
    return parser.parse_args()


if __name__ == "__main__":
    from experiments.registry import EXPERIMENT_KEYS, get_experiment

    args = parse_args()
    matching = [get_experiment(key) for key in EXPERIMENT_KEYS
                if get_experiment(key).RUNNER["experiment_name"] == args.experiment]
    if matching:
        experiment = matching[0]
        if args.output is None:
            args.output = os.path.join(REPO_ROOT, experiment.EXPORT_PATH)
        export(args, expected_policy=experiment.POLICY, experiment_key=experiment.KEY)
    else:
        export(args)
