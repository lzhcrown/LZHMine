"""Student, actor and critic architecture ablation on the G12 v4 course."""

from experiments.g12_v4.config import POLICY as V4_POLICY, RUNNER as V4_RUNNER, configure_environment

KEY = "g5_student_critic_moe"
TASK_NAME = "nezha_cts_g5_student_critic_moe"
POLICY = {
    **V4_POLICY,
    "student_encoder_type": "moe",
    "expert_num": 8,
    "actor_type": "mlp",
    "actor_expert_num": 0,
    "critic_type": "moe",
    "critic_expert_num": 8,
}
RUNNER = {
    **V4_RUNNER,
    "experiment_key": KEY,
    "experiment_name": "nezha_moe_cts/g5_student_critic_moe",
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "w1w2", V4_RUNNER["experiment_revision"]],
    "wandb_notes": "CTS ablation g5_student_critic_moe: student=moe, actor=mlp, critic=moe",
}
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/g5_student_critic_moe.pt"

