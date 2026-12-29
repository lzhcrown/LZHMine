"""Exercise the v13 queue with short-lived subprocesses and no simulator."""

import json

import pytest

from experiments import train_v13_queue as queue
from experiments.registry import G12_V13_MOE_GROUPS, REPO_ROOT, get_experiment


EXPECTED = ("g12_v13_actor_moe", "g12_v13_critic_moe", "g12_v13_mlp", "g12_v13_student_moe")


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "REPO_ROOT", tmp_path)
    for key in EXPECTED:
        entry = tmp_path / "experiments" / key / "train.py"
        entry.parent.mkdir(parents=True)
        entry.write_text("""
import json, sys
from pathlib import Path

key = Path(__file__).parent.name
with Path('events').open('a') as stream:
    print(json.dumps([key, sys.argv[1:]]), file=stream)
exit_file = Path(__file__).with_suffix('.exit')
if exit_file.exists():
    sys.exit(int(exit_file.read_text()))
out = Path('logs/nezha_moe_cts') / key / 'new_run'
out.mkdir(parents=True)
steps = sys.argv[sys.argv.index('--max_iterations') + 1]
(out / ('model_' + steps + '.pt')).write_bytes(b'complete')
""")
    return tmp_path


def test_default_queue(jobs):
    assert queue.main([]) == 0
    events = [json.loads(line) for line in (jobs / "events").read_text().splitlines()]
    assert [key for key, _ in events] == list(EXPECTED)
    assert [G12_V13_MOE_GROUPS[key] for key in EXPECTED] == ["M010", "M001", "M000", "M100"]
    for key, args in events:
        assert (REPO_ROOT / "experiments" / key / "train.py").is_file()
        assert get_experiment(key).RUNNER["experiment_name"] == "nezha_moe_cts/" + key
        assert args == ["--from_scratch", "--headless", "--num_envs", "4096",
                        "--max_iterations", "20000", "--seed", "10"]


def test_start_at_and_preview(jobs):
    args = ["--start-at", EXPECTED[2], "--seed", "20", "--num_envs", "2048", "--max_iterations", "5"]
    assert queue.main(args + ["--dry-run"]) == 0
    assert not (jobs / "events").exists()
    assert queue.main(args) == 0
    events = [json.loads(line) for line in (jobs / "events").read_text().splitlines()]
    assert [key for key, _ in events] == list(EXPECTED[2:])
    for _, options in events:
        assert options[-6:] == ["--num_envs", "2048", "--max_iterations", "5", "--seed", "20"]


@pytest.mark.parametrize("exit_code", [0, 7])
def test_failure_or_missing_final_checkpoint_stops_queue(jobs, exit_code):
    key = EXPECTED[1]
    old_run = jobs / "logs" / "nezha_moe_cts" / key / "old_run"
    old_run.mkdir(parents=True)
    (old_run / "model_20000.pt").write_bytes(b'old')
    (jobs / "experiments" / key / "train.exit").write_text(str(exit_code))
    assert queue.main([]) == (exit_code or 1)
    assert [json.loads(line)[0] for line in (jobs / "events").read_text().splitlines()] == list(EXPECTED[:2])
