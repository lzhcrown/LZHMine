"""One shared value without an explicit terrain label."""

from experiments.g12_v12.config import POLICY as V12_POLICY, configure_environment
from experiments.v12_ablation import ablation_runner


KEY = "g12_v12_single"
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
POLICY = dict(V12_POLICY, critic_task_count=1)
RUNNER = ablation_runner(KEY, "One shared value without an explicit terrain label.")
REVISION = RUNNER["experiment_revision"]
