#!/usr/bin/env python
"""Export a WF-CTS student without importing Isaac Gym or requiring a GPU."""

import argparse
import os
import re

if __package__:
    from ._bootstrap import configure_runtime
else:
    from _bootstrap import configure_runtime

configure_runtime()

import torch

from rsl_rl.utils.cts_checkpoint import (
    load_cts_checkpoint, policy_from_checkpoint, validate_checkpoint_actor, validate_checkpoint_policy,
)
from rsl_rl.utils.cts_export import CTSStudentExporter


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
EXPERIMENT = "nezha_moe_cts/g1_student_moe"
DEFAULT_EXPORT_PATH = os.path.join(REPO_ROOT, "deploy", "deploy_mujoco", "nezha", "policy", "g1_student_moe", "policy.pt")


def resolve_checkpoint(checkpoint=None, run=None, experiment=EXPERIMENT):
    if checkpoint:
        path = os.path.abspath(checkpoint)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        return path
    root = os.path.join(REPO_ROOT, "logs", experiment)
    if run not in (None, "-1", "latest"):
        run_dirs = [run if os.path.isabs(run) else os.path.join(root, run)]
    else:
        if not os.path.isdir(root):
            raise FileNotFoundError("No CTS runs in {}".format(root))
        run_dirs = [os.path.join(root, name) for name in os.listdir(root)
                    if os.path.isdir(os.path.join(root, name)) and name not in ("exported", "play")]
        run_dirs.sort(key=os.path.getmtime, reverse=True)
    for directory in run_dirs:
        candidates = []
        for filename in os.listdir(directory):
            match = re.fullmatch(r"model_(\d+)\.pt", filename)
            if match:
                candidates.append((int(match.group(1)), os.path.join(directory, filename)))
        if candidates:
            return max(candidates)[1]
    raise ValueError("No model_<iteration>.pt checkpoints in {}".format(root))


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
