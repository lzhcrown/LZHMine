"""One shared value with the platform label appended to the critic input."""

from experiments.g12_v12.config import POLICY as V12_POLICY, configure_environment
from experiments.v12_ablation import ablation_runner


KEY = "g12_v12_label_single"
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
POLICY = dict(V12_POLICY, critic_task_count=1, critic_label_input=True)
RUNNER = ablation_runner(KEY, "One shared value with the platform label appended to the critic input.")
REVISION = RUNNER["experiment_revision"]
