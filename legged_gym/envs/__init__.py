"""Task registration for the Nezha training framework."""

from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.envs.nezha import NezhaMoECTSCfg, NezhaMoECTSCfgPPO, NezhaMoECTSEnv
from legged_gym.envs.nezha.w1w2_env import W1W2NezhaEnv
from legged_gym.utils.task_registry import task_registry
from experiments.registry import (EXPERIMENT_KEYS, G7_V1_EXPERIMENT,
                                  clone_config, configure_experiment, get_experiment)


for _key in EXPERIMENT_KEYS:
    _experiment = get_experiment(_key)
    _env_cfg = NezhaMoECTSCfg()
    if hasattr(_experiment, "configure_environment"):
        _env_cfg = clone_config(_env_cfg)
        _experiment.configure_environment(_env_cfg)
    task_registry.register(
        _experiment.TASK_NAME,
        W1W2NezhaEnv if _key == G7_V1_EXPERIMENT else NezhaMoECTSEnv,
        _env_cfg,
        configure_experiment(NezhaMoECTSCfgPPO(), _key),
    )

__all__ = [
    "LeggedRobot",
    "NezhaMoECTSCfg",
    "NezhaMoECTSCfgPPO",
    "NezhaMoECTSEnv",
]
