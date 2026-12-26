"""G12 v13 M101 with MoE Student and Critic."""

from experiments.g12_v13.config import configure_environment
from experiments.v13_ablation import ablation_policy, ablation_runner


KEY = "g12_v13_student_critic_moe"
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
POLICY = ablation_policy(KEY)
RUNNER = ablation_runner(KEY)
REVISION = RUNNER["experiment_revision"]
