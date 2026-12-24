"""Two values selected by a random label fixed for each episode."""

from experiments.g12_v12.config import POLICY as V12_POLICY, configure_environment
from experiments.v12_ablation import ablation_runner


KEY = "g12_v12_random_dual"
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
POLICY = dict(V12_POLICY, critic_task_count=2, critic_random_routing=True)
RUNNER = ablation_runner(KEY, "Two values selected by a random label fixed for each episode.")
REVISION = RUNNER["experiment_revision"]
