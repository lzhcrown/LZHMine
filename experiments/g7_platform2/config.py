"""Train Nezha G7 exclusively on Dreamwaq M20 CTS platform pits with 0.53 m clearance."""

from types import SimpleNamespace

from experiments.g7_all_moe.config import POLICY
from experiments.g7_platform2.dynamics import configure_dynamics
from experiments.registry import G7_PLATFORM2_EXPERIMENT
from legged_gym.terrains.dreamwaq_highplatform import configure_terrain
from legged_gym.terrains.platform_rewards import dreamwaq_highplatform_reward_scales


KEY = G7_PLATFORM2_EXPERIMENT
TASK_NAME = "nezha_cts_" + KEY
REVISION = "dreamwaq_cts_pit53"
ARTIFACT_NAME = KEY + "_" + REVISION
RUNNER = {
    "experiment_key": KEY,
    "experiment_revision": REVISION,
    "experiment_name": "nezha_moe_cts/" + ARTIFACT_NAME,
    "run_name": ARTIFACT_NAME,
    "wandb_group": ARTIFACT_NAME,
    "wandb_tags": ["nezha", "cts", ARTIFACT_NAME],
    "wandb_notes": "Nezha G7 on Dreamwaq M20 CTS platform pits, with a 0.53 m target base clearance.",
}
EXPORT_PATH = "deploy/deploy_mujoco/nezha/policy/" + ARTIFACT_NAME + ".pt"


def configure_environment(cfg):
    from rsl_rl.utils.cts_observations import default_observation_config

    configure_terrain(cfg.terrain)
    # The last terrain type in the native M20 map is its central platform pit.
    cfg.terrain.terrain_proportions = [0., 0., 0., 0., 0., 1.]
    configure_dynamics(cfg)
    cfg.env.episode_length_s = 20.
    cfg.commands.curriculum_profile = "dreamwaq_cts"
    cfg.commands.curriculum = True
    cfg.commands.max_curriculum = 1.25
    cfg.commands.num_commands = 4
    cfg.commands.resampling_time = 10.
    cfg.commands.heading_command = True
    cfg.commands.ranges.lin_vel_x = [-1., 1.]
    cfg.commands.ranges.lin_vel_y = [-.8, .8]
    cfg.commands.ranges.ang_vel_yaw = [-1., 1.]
    cfg.commands.ranges.heading = [-3.14, 3.14]
    cfg.commands.highplatform = {
        "lin_vel_x_pos": [0., 1.], "lin_vel_y": [0., 0.], "heading": [0., 0.],
        "max_heading_error": .5236,
    }
    cfg.asset.terminate_after_contacts_on = []
    cfg.rewards.platform_reward_profile = "dreamwaq_cts"
    cfg.rewards.platform_scales = dreamwaq_highplatform_reward_scales()
    cfg.rewards.scales = SimpleNamespace(**cfg.rewards.platform_scales)
    cfg.rewards.platform_heading_target = 0.
    cfg.rewards.base_height_target = cfg.rewards.platform_base_height_target = .53
    cfg.rewards.only_positive_rewards = False
    cfg.rewards.tracking_sigma = .25
    cfg.rewards.soft_dof_pos_limit = .9
    cfg.rewards.soft_dof_vel_limit = .95
    cfg.rewards.soft_torque_limit = .9
    cfg.rewards.max_contact_force = 200.

    # Preserve G7's observation layout and scaling; match the M20 joint sensor noise.
    schema = cfg.env.observation_config or default_observation_config(cfg.env.frame_stack)
    amplitudes = {"joint_pos": .01, "joint_vel": 1.5}
    for term in schema["proprioceptive_terms"]:
        if term["name"] in amplitudes:
            term["noise"] = amplitudes[term["name"]]
    cfg.env.observation_config = schema
    cfg.noise.add_noise = True
    cfg.noise.noise_level = 1.
