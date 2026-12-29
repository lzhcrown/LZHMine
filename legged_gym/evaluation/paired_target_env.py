"""Actuator-side right-front thigh perturbation for frozen-policy Isaac Gym trials."""

import math

from .w1w2_env import W1W2PatchEvaluationEnv


class PairedTargetEnv(W1W2PatchEvaluationEnv):
    """Keep the Actor's action and observation history intact during a target pulse."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fr_thigh_index = self.dof_names.index("FR_thigh_joint")
        self._action_scale = float(self.cfg.control.action_scale)
        if self.cfg.control.control_type != "P" or not (
                math.isfinite(self._action_scale) and self._action_scale > 0.):
            raise ValueError("The thigh target pulse requires positive-scale position control")
        self.fr_thigh_policy_target = self.dof_pos.new_zeros(self.num_envs)
        self._max_correction_rad = 0.
        self._perturbed_env = 0
        self.substep_sink = None

    def set_fr_thigh_correction(self, max_rad, env_id=0):
        """Set the target shift toward the default angle, capped in radians."""
        if not math.isfinite(max_rad) or max_rad < 0.:
            raise ValueError("The maximum target correction must be finite and nonnegative")
        if not 0 <= env_id < self.num_envs:
            raise ValueError("Selected environment is outside the simulation batch")
        self._max_correction_rad = float(max_rad)
        self._perturbed_env = env_id

    def _compute_torques(self, actions):
        # The caller already applied clipping and any actuator delay. Work on a
        # copy only during the pulse, leaving the policy's previous-action input intact.
        joint = self.fr_thigh_index
        self.fr_thigh_policy_target.copy_(
            self.default_dof_pos[:, joint] + actions[:, joint] * self._action_scale
        )
        if self._max_correction_rad > 0.:
            actions = actions.clone()
            offset = actions[self._perturbed_env, joint]
            max_shift = self._max_correction_rad / self._action_scale
            actions[self._perturbed_env, joint] = offset.sign() * (offset.abs() - max_shift).clamp_min(0.)
        # The standard hybrid controller generates the actual position targets and
        # clipped torques at every physics substep, including wheel velocity control.
        return super()._compute_torques(actions)

    def step(self, actions):
        self._substep_index = 0
        return super().step(actions)

    def _after_physics_substep(self):
        super()._after_physics_substep()
        if self.substep_sink is not None:
            # DOF and contact tensors were refreshed by the parent step. Refresh
            # the root for callers logging substep poses and world velocities.
            self.gym.refresh_actor_root_state_tensor(self.sim)
            self.substep_sink(self, self._substep_index)
        self._substep_index += 1
