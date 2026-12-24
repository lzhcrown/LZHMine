"""Two values with the true platform label used for both input and output selection."""

from experiments.g12_v12.config import POLICY as V12_POLICY, configure_environment
from experiments.v12_ablation import ablation_runner


KEY = "g12_v12_label_dual"
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
POLICY = dict(V12_POLICY, critic_task_count=2, critic_label_input=True)
RUNNER = ablation_runner(KEY, "Two values with the true platform label used for both input and output selection.")
REVISION = RUNNER["experiment_revision"]
