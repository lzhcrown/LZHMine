"""Train task-aligned action and value heads with a proprioceptive student gate."""

from experiments.common import configure_teacher_skill_observation
from experiments.g12_v1.config import POLICY as V1_POLICY, configure_environment as configure_v1
from experiments.registry import PLATFORM_V3_EXPERIMENT


KEY = PLATFORM_V3_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
ARTIFACT_NAME = "g12_v3_task_heads"
POLICY = dict(
    V1_POLICY, actor_type="task_moe", actor_expert_num=2,
    critic_type="task_mlp", critic_expert_num=0, critic_task_count=2,
    observation_dims=[3, 3, 3, 16, 16, 16], num_critic_obs=296,
)
ALGORITHM = {"task_gate_supervision_coef": 0.1}
RUNNER = {
    "experiment_key": KEY,
    "experiment_revision": "task_heads",
    "experiment_name": "nezha_moe_cts/" + ARTIFACT_NAME,
    "run_name": ARTIFACT_NAME,
    "wandb_group": ARTIFACT_NAME,
    "wandb_tags": ["nezha", "cts", KEY, "task_heads"],
    "wandb_notes": "Teacher and critic use ordinary/platform task heads. Student mixes both action heads from proprioception.",
}
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + ARTIFACT_NAME + "/policy.pt"


def configure_environment(cfg):
    configure_v1(cfg)
    configure_teacher_skill_observation(cfg)
