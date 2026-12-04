"""Fixed-command student playback with the G12 v2 mixed course."""

from legged_gym.envs.nezha.mixed_course_env import MixedCourseNezhaEnv
from legged_gym.scripts._w1w2_play_env import W1W2StudentPlayEnv


class MixedCourseStudentPlayEnv(W1W2StudentPlayEnv, MixedCourseNezhaEnv):
    """Use W1W2 playback commands and the mixed environment's reward routing."""

    def __init__(self, cfg, **kwargs):
        super().__init__(cfg=cfg, **kwargs)
        if self.viewer is not None and self.traversal is not None:
            # Frame the first robot's approach and the face it will meet.
            axis, sign = self.travel_axis, self.travel_sign
            spawn = self.course_spawn[0].tolist()
            face = spawn.copy()
            face[axis] = self.course_outer[0, 2 * axis + int(sign < 0)].item()
            eye = spawn.copy()
            eye[axis] = (spawn[axis] + face[axis]) / 2 - sign * 2.5
            eye[1 - axis] -= 5.
            self.set_camera([*eye, 2.3], [*face, self.course_height[0].item() / 2])
