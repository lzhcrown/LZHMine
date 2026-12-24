"""Train G12 v12 critic control B."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.common import train_main


if __name__ == "__main__":
    train_main("g12_v12_label_single")
