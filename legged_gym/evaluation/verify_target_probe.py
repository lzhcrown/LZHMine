"""Validate paired Isaac Gym target perturbations using the saved CSVs and settings."""

import csv
import json
import re
from pathlib import Path

import numpy as np


LEGS = ("FL", "FR", "RL", "RR")
JOINTS = [f"{leg}_{joint}" for leg in LEGS for joint in ("hip", "thigh", "calf")]
RAW_ACTIONS = [f"{joint}_actor_raw_action" for joint in JOINTS + [f"{leg}_foot" for leg in LEGS]]
ARMS = ("baseline", "sham", "intervention")
HASH = "start_state_sha256"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read_trace(path, terrain):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        columns = next(reader)
        _require(len(set(columns)) == len(columns), f"Duplicate CSV columns: {path}")
        values = {name: [] for name in columns}
        for row in reader:
            _require(len(row) == len(columns), f"Incomplete CSV row: {path}")
            for name, value in zip(columns, row):
                values[name].append(value)
    labels = values.pop("terrain")
    _require(labels and all(label == terrain for label in labels), f"Wrong terrain: {path}")
    for name, column in values.items():
        if name == HASH:
            _require(all(re.fullmatch("[0-9a-f]{64}", item) for item in column), f"Invalid state hash: {path}")
            values[name] = np.asarray(column)
        else:
            values[name] = np.asarray(column, dtype=np.float64)
            _require(np.isfinite(values[name]).all(), f"Nonfinite {name}: {path}")
    return values


def _verify_arm(folder, terrain, arm):
    meta = json.loads((folder / "run.json").read_text())
    control = _read_trace(folder / "control.csv", terrain)
    physics = _read_trace(folder / "physics.csv", terrain)
    tag = f"{terrain}/{arm}"
    _require(meta["arm"] == arm and meta["terrain"] == terrain, f"Incorrect run metadata: {tag}")
    count, start, length = (meta[key] for key in ("step_count", "trigger_step", "pulse_steps"))
    dt, h = meta["control_dt_s"], meta["physics_dt_s"]
    _require(0 < start < start + length <= count and 0 < h <= dt, f"Invalid trial timing: {tag}")
    decimation = round(dt / h)
    _require(np.isclose(dt, decimation * h, rtol=1e-7, atol=1e-10), f"Invalid control period: {tag}")
    _require(np.array_equal(control["step"], np.arange(count)) and
             np.array_equal(physics["step"], np.repeat(np.arange(count), decimation)) and
             np.array_equal(physics["substep"], np.tile(np.arange(decimation), count)),
             f"Incomplete control or physics sequence: {tag}")
    for data, period in ((control, dt), (physics, h)):
        index = np.arange(len(data["step"]))
        for column, edges in (("t_start_s", index), ("t_end_s", index + 1)):
            _require(np.allclose(data[column], edges * period, atol=1e-8, rtol=1e-7), f"Clock mismatch: {tag}/{column}")
    for name in ("intervention_active", "pulse_window", "stable_start", "all_wheels_on_top_start"):
        _require(np.isin(control[name], [0, 1]).all() and
                 np.array_equal(physics[name], np.repeat(control[name], decimation)), f"Inconsistent {name}: {tag}")
    for key in physics.keys() - {"substep", "step", "t_start_s", "t_end_s"}:
        _require(np.array_equal(control[key], physics[key][decimation - 1::decimation]), f"Control endpoint mismatch: {tag}/{key}")
    stable_steps = max(1, round(meta["stability"]["consecutive_s"] / dt))
    stable_window = slice(start - stable_steps + 1, start + 1)
    _require(start + 1 >= stable_steps and (control["stable_start"][stable_window] == 1).all(),
             f"Trigger lacks the required stable approach: {tag}")
    if terrain.startswith("platform_"):
        _require(control["all_wheels_on_top_start"][start] == 1, f"Trigger outside platform: {tag}")
    mask = (physics["step"] >= start) & (physics["step"] < start + length)
    active = mask & (arm == "intervention")
    _require(np.array_equal(mask, physics["pulse_window"]), f"Incorrect pulse window: {tag}")
    _require(np.array_equal(active, physics["intervention_active"]), f"Unexpected intervention interval: {tag}")
    limit = meta["max_correction_rad"]
    scale, clip = meta["action_scale"], meta["clip_actions"]
    _require(np.isfinite([scale, clip, limit]).all() and scale > 0 and clip > 0 and limit >= 0, f"Invalid actuator parameters: {tag}")
    # Compute each target from the saved actor output independently of the controller logger.
    # v1's evaluation disables delay; action scaling and addition are both float32.
    for joint in JOINTS:
        default = np.float32(meta["default_angles_rad"][joint])
        raw = control[joint + "_actor_raw_action"].astype(np.float32)
        target = np.repeat(default + np.clip(raw, -clip, clip) * np.float32(scale), decimation)
        nominal = physics[joint + "_policy_target_rad"]
        _require(np.allclose(nominal, target, atol=4e-7, rtol=0), f"Actor target mismatch: {tag}/{joint}")
        applied = physics[joint + "_applied_target_rad"]
        delta = applied - nominal
        if joint != "FR_thigh":
            _require((delta == 0).all(), f"Unexpected applied target shift: {tag}/{joint}")
        else:
            expected = np.where(active, np.clip(default - nominal, -limit, limit), 0.)
            _require((delta[~active] == 0).all() and np.allclose(delta, expected, atol=4e-7, rtol=0),
                     f"Wrong FR thigh shift magnitude, direction or timing: {tag}")
            peak = float(np.max(np.abs(delta)))
            if arm == "intervention":
                _require(peak > 4e-7, f"No effective intervention: {tag}")
    _require(HASH in control and set(RAW_ACTIONS) <= control.keys(), f"Missing hashes or raw actions: {tag}")
    return meta, control, physics, peak


def verify_pair(root, terrain):
    """Return a JSON-serializable summary, raising if the comparison cannot be reproduced."""
    base = Path(root) / terrain
    arms = {arm: _verify_arm(base / arm, terrain, arm) for arm in ARMS}
    meta, control, physics, _ = arms["baseline"]
    trigger = meta["trigger_step"]
    for arm in ("sham", "intervention"):
        other_meta, other_control, other_physics, _ = arms[arm]
        for name in ("group", "checkpoint_sha256", "seed", "command_vx_m_s", "stability", "trigger_step",
                     "pulse_steps", "max_correction_rad", "control_dt_s", "physics_dt_s", "action_scale",
                     "clip_actions", "default_angles_rad", "physx_solver_threads", "isaac_gym_device",
                     "physics_engine"):
            _require(meta[name] == other_meta[name], f"Paired settings differ: {terrain}/{arm}/{name}")
        for expected, observed in ((control, other_control), (physics, other_physics)):
            _require(expected.keys() == observed.keys(), f"Paired CSV columns differ: {terrain}/{arm}")
            # Baseline and sham must agree for the entire trial. The intervention
            # must agree for all complete intervals preceding the pulse.
            prefix = slice(None) if arm == "sham" else slice(0, int((expected["step"] < trigger).sum()))
            for name in expected.keys() - {"pulse_window", "intervention_active"}:
                _require(np.array_equal(expected[name][prefix], observed[name][prefix]),
                         f"Unmatched trajectories: {terrain}/{arm}/{name}")
        for name in (HASH, *RAW_ACTIONS):
            _require(control[name][trigger] == other_control[name][trigger],
                     f"Different branch state or actor output: {terrain}/{arm}/{name}")
    return dict(terrain=terrain, trigger_step=trigger, pulse_steps=meta["pulse_steps"],
                trigger_state_sha256=str(control[HASH][trigger]), control_dt_s=meta["control_dt_s"],
                physics_dt_s=meta["physics_dt_s"], baseline_sham_identical=True,
                pretrigger_identical=True, trigger_raw_actions_identical=True,
                maximum_observed_target_shift_rad=arms["intervention"][3],
                sample_counts={arm: {"control": len(c["step"]), "physics": len(p["step"])}
                               for arm, (_, c, p, _) in arms.items()})
