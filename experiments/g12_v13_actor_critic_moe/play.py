"""Play G12 v13 M011 with MoE Actor and Critic."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.common import play_main


if __name__ == "__main__":
    play_main("g12_v13_actor_critic_moe")
