"""Fixed-command student playback with the G12 v2 mixed course."""

from legged_gym.envs.nezha.mixed_course_env import MixedCourseNezhaEnv
from legged_gym.scripts._w1w2_play_env import W1W2StudentPlayEnv


class MixedCourseStudentPlayEnv(W1W2StudentPlayEnv, MixedCourseNezhaEnv):
    """Use W1W2 playback commands and the mixed environment's reward routing."""
