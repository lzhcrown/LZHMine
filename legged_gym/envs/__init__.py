"""Task registration for the Nezha training framework."""

from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.envs.nezha import NezhaMoECTSCfg, NezhaMoECTSCfgPPO, NezhaMoECTSEnv
from legged_gym.envs.nezha.w1w2_env import W1W2NezhaEnv
from legged_gym.envs.nezha.mixed_course_env import MixedCourseNezhaEnv
from legged_gym.envs.nezha.recovery_env import NezhaRecoveryEnv
from legged_gym.utils.task_registry import task_registry
from experiments.g13_v1.env import JointNezhaEnv
from experiments.registry import (EXPERIMENT_KEYS, G7_V1_EXPERIMENT, G13_V1_EXPERIMENT,
                                  MIXED_COURSE_EXPERIMENT_KEYS, RECOVERY_EXPERIMENT_KEYS,
                                  clone_config, configure_experiment, get_experiment)


_env_classes = {G7_V1_EXPERIMENT: W1W2NezhaEnv,
                G13_V1_EXPERIMENT: JointNezhaEnv,
                **dict.fromkeys(RECOVERY_EXPERIMENT_KEYS, NezhaRecoveryEnv),
                **dict.fromkeys(MIXED_COURSE_EXPERIMENT_KEYS, MixedCourseNezhaEnv)}
for _key in EXPERIMENT_KEYS:
    _experiment = get_experiment(_key)
    _env_cfg = NezhaMoECTSCfg()
    if hasattr(_experiment, "configure_environment"):
        _env_cfg = clone_config(_env_cfg)
        _experiment.configure_environment(_env_cfg)
    task_registry.register(
        _experiment.TASK_NAME,
        _env_classes.get(_key, NezhaMoECTSEnv),
        _env_cfg,
        configure_experiment(NezhaMoECTSCfgPPO(), _key),
    )

__all__ = [
    "LeggedRobot",
    "NezhaMoECTSCfg",
    "NezhaMoECTSCfgPPO",
    "NezhaMoECTSEnv",
]
