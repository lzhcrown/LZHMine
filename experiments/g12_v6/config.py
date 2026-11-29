"""Train a proprioceptive student with a task-conditioned teacher and two critics."""

from experiments.common import configure_teacher_skill_observation
from experiments.g12_v1.config import POLICY as V1_POLICY, configure_environment as configure_v1
from experiments.registry import PLATFORM_V6_EXPERIMENT


KEY = PLATFORM_V6_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
POLICY = dict(
    V1_POLICY,
    observation_dims=[3, 3, 3, 16, 16, 16],
    num_critic_obs=296,
    critic_type="task_mlp",
    critic_expert_num=0,
    critic_task_count=2,
)
RUNNER = {
    "experiment_key": KEY,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY],
    "wandb_notes": "G12 v1 curriculum and rewards with a 0.55 m target on all terrains, privileged task ID and independent terrain critics.",
}
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + "/policy.pt"


def configure_environment(cfg):
    configure_v1(cfg)
    cfg.rewards.base_height_target = 0.55
    cfg.rewards.platform_base_height_target = cfg.rewards.base_height_target
    configure_teacher_skill_observation(cfg)
