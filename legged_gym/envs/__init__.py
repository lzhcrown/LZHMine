"""Task registration for the Nezha training framework."""

from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.envs.nezha import NezhaMoECTSCfg, NezhaMoECTSCfgPPO, NezhaMoECTSEnv
from legged_gym.envs.nezha.w1w2_env import W1W2NezhaEnv
from legged_gym.envs.nezha.mixed_course_env import MixedCourseNezhaEnv
from legged_gym.envs.nezha.recovery_env import NezhaRecoveryEnv
from legged_gym.envs.nezha.recovery_v4_env import NezhaRecoveryV4Env
from legged_gym.utils.task_registry import task_registry
from experiments.registry import (EXPERIMENT_KEYS, G7_V1_EXPERIMENT, G7_V3_EXPERIMENT, G7_V4_EXPERIMENT,
                                  PLATFORM_V2_EXPERIMENT, PLATFORM_V3_EXPERIMENT,
                                  clone_config, configure_experiment, get_experiment)


_env_classes = {G7_V1_EXPERIMENT: W1W2NezhaEnv, G7_V3_EXPERIMENT: NezhaRecoveryEnv,
                G7_V4_EXPERIMENT: NezhaRecoveryV4Env,
                PLATFORM_V2_EXPERIMENT: MixedCourseNezhaEnv, PLATFORM_V3_EXPERIMENT: MixedCourseNezhaEnv}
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
