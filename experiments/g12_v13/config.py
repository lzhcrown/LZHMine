"""Add per-wheel contact features to the G12 v12 teacher and critic."""

from experiments.g12_v12.config import POLICY, RUNNER as V12_RUNNER, configure_environment as configure_v12
from experiments.registry import PLATFORM_V13_EXPERIMENT


KEY = PLATFORM_V13_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + KEY + ".pt"
REVISION = "v12_privileged_wheel_contacts"
RUNNER = {
    **V12_RUNNER,
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + KEY,
    "run_name": KEY,
    "wandb_group": KEY,
    "wandb_tags": ["nezha", "cts", KEY, "dog27", "stairs", REVISION],
    "wandb_notes": "G12 v12 with privileged wheel air times, contact flags and signed log XYZ forces.",
}


def configure_environment(cfg):
    from rsl_rl.utils.cts_observations import add_privileged_wheel_contacts, observation_dimensions

    configure_v12(cfg)
    schema = add_privileged_wheel_contacts(cfg.env.observation_config)
    cfg.env.observation_config = schema
    cfg.env.num_one_step_privileged_obs = cfg.env.num_privileged_obs = observation_dimensions(schema)[2]
