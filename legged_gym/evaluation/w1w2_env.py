"""Independent evaluation of a height-conditioned W1W2 locomotion policy."""

from legged_gym.envs.nezha.w1w2_env import W1W2NezhaEnv
from legged_gym.evaluation.patch_env import PatchEvaluationEnv


class W1W2PatchEvaluationEnv(PatchEvaluationEnv, W1W2NezhaEnv):
    def _prepare_reward_function(self):
        # Dog27's ordinary terms belong to a training-only adapter, not to
        # W1W2NezhaEnv. Fixed trials use EvaluationEnv.compute_reward (zero).
        if getattr(self.cfg.rewards, "dog27", None) is not None:
            self.reward_scales = {}
        super()._prepare_reward_function()

    def _resample_commands(self, env_ids):
        super()._resample_commands(env_ids)
        self.commands[env_ids, 4] = self.cfg.rewards.base_height_target
