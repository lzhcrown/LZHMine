"""Export G12 v13 M101 with MoE Student and Critic."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.common import export_main


if __name__ == "__main__":
    export_main("g12_v13_student_critic_moe")
