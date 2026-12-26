"""Shared MoE architecture for Nezha locomotion and recovery experiments."""

POLICY = {
    "student_encoder_type": "moe",
    "expert_num": 8,
    "actor_type": "moe",
    "actor_expert_num": 8,
    "critic_type": "moe",
    "critic_expert_num": 8,
}
