"""Train the G7 platform 2 CTS policy."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.common import train_main
from experiments.registry import G7_PLATFORM2_EXPERIMENT


if __name__ == "__main__":
    train_main(G7_PLATFORM2_EXPERIMENT)
