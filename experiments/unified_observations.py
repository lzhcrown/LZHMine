"""Common observation settings for the two independent Nezha ablations."""


def configure_unified_observations(cfg):
    from rsl_rl.utils.cts_observations import observation_dimensions, unified_observation_config

    schema = unified_observation_config()
    current, history, privileged = observation_dimensions(schema)
    cfg.commands.num_commands = 5
    cfg.env.observation_config = schema
    cfg.env.frame_stack = schema["history_length"]
    cfg.env.num_one_step_observations = current
    cfg.env.num_observations = history
    cfg.env.critic_frame_stack = 1
    cfg.env.num_one_step_privileged_obs = cfg.env.num_privileged_obs = privileged
