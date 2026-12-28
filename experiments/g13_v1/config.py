"""Train G12 v14 locomotion and G7 v4 self-righting in one MoE-CTS batch."""

from experiments.g7_v4.config import configure_environment as configure_recovery
from experiments.g12_v14.config import POLICY as V14_POLICY, RUNNER as V14_RUNNER
from experiments.g12_v14.config import configure_environment as configure_motion
from experiments.registry import G13_V1_EXPERIMENT, clone_config


KEY = G13_V1_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "v14_independent_v4_recovery"
POLICY = dict(V14_POLICY, critic_task_count=3, recovery_conditioned=True)
RUNNER = {
    **V14_RUNNER,
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "stairs", "platform", "recovery"],
    "wandb_notes": "Shared actor, independent G12 v14 motion and G7 v4 recovery episodes.",
    "critic_task_names": ["ordinary", "high_platform", "recovery"],
    "init_at_random_ep_len": False,  # Only randomize the motion clocks in JointNezhaEnv.
}


def split_env_counts(total):
    """Reserve one fifth for recovery, leaving the G12 map's column ratio intact."""
    if total < 3:
        raise ValueError("g13_v1 needs at least one environment for each of the three tasks")
    recovery = (total + 4) // 5
    return total - recovery, recovery


def configure_environment(cfg):
    # Start both from pristine Nezha settings. Recovery replaces the reward
    # table, clears contact termination and uses a different position decoder.
    recovery = clone_config(cfg)
    configure_recovery(recovery)
    configure_motion(cfg)
    recovery.env.num_envs = split_env_counts(cfg.env.num_envs)[1]
    cfg.joint_recovery = recovery
