"""Run the G7 platform 1 student in MuJoCo."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.common import simulate_main
from experiments.registry import G7_PLATFORM1_EXPERIMENT


if __name__ == "__main__":
    simulate_main(G7_PLATFORM1_EXPERIMENT)
