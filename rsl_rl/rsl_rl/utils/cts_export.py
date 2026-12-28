"""Stateless TorchScript export of the WF-CTS student and shared actor."""

import copy
import json
import os
from typing import Optional, Tuple

import torch
from torch import nn
from rsl_rl.utils.cts_checkpoint import validate_recovery_wheels


class CTSStudentExporter(nn.Module):
    """Input is already preprocessed, term-major history; no internal cache."""

    __constants__ = ["actor_is_moe", "actor_supports_residual"]

    def __new__(cls, actor_critic=None, *args, **kwargs):
        # Separate TorchScript signatures keep a mandatory mode flag distinct
        # from the optional height_scan used by earlier students.
        if cls is CTSStudentExporter and getattr(actor_critic, "recovery_conditioned", False):
            return super().__new__(RecoveryStudentExporter)
        return super().__new__(cls)

    def __init__(self, actor_critic, observation_config=None, control_config=None):
        super().__init__()
        if observation_config is None:
            observation_config = getattr(actor_critic, "observation_config", None)
        if control_config is None:
            control_config = getattr(actor_critic, "control_config", None)
        if observation_config is None:
            raise ValueError("CTS export requires the training observation_config")
        if actor_critic.recovery_conditioned:
            validate_recovery_wheels(observation_config)
        dimensions = [term["dim"] for term in observation_config["proprioceptive_terms"]]
        if dimensions != actor_critic.observation_dims:
            raise ValueError("Export observation terms differ from the policy")
        if observation_config["history_length"] != actor_critic.history_length:
            raise ValueError("Export history length differs from the policy")
        if observation_config["history_order"] != "oldest_first" or observation_config["history_layout"] != "term_major":
            raise ValueError("CTS export requires oldest-first, term-major history")
        self.actor_normalizer = copy.deepcopy(actor_critic.actor_normalizer).cpu()
        self.student_encoder = copy.deepcopy(actor_critic.student_moe_encoder).cpu()
        self.actor = copy.deepcopy(actor_critic.actor).cpu()
        self.register_buffer("current_obs_indices", actor_critic.current_obs_indices.detach().clone().cpu())
        self.num_actor_obs = int(actor_critic.num_actor_obs)
        self.num_actions = int(actor_critic.num_actions)
        self.num_experts = int(actor_critic.expert_num)
        self.student_encoder_type = actor_critic.student_encoder_type
        self.actor_type = actor_critic.actor_type
        self.recovery_conditioned = actor_critic.recovery_conditioned
        self.actor_is_moe = self.actor_type in ("moe", "task_moe")
        self.actor_supports_residual = self.actor_type == "moe"
        self.actor_expert_num = int(actor_critic.actor_expert_num)
        self.critic_type = actor_critic.critic_type
        self.critic_expert_num = int(actor_critic.critic_expert_num)
        self.critic_task_count = int(actor_critic.critic_task_count)
        self.critic_label_input = actor_critic.critic_label_input
        self.critic_random_routing = actor_critic.critic_random_routing
        self.teacher_map_attention = actor_critic.teacher_map_attention
        self.teacher_frozen_terrain = actor_critic.teacher_frozen_terrain
        self.student_frozen_terrain = actor_critic.student_frozen_terrain
        self.history_length = int(actor_critic.history_length)
        self.observation_config_json = json.dumps(observation_config, sort_keys=True)
        self.control_config_json = json.dumps(control_config or {}, sort_keys=True)
        self.residual_enabled = bool(actor_critic.residual_enabled)
        self.residual_hidden_dims = list(actor_critic.residual_hidden_dims)
        self.residual_action_scales_json = json.dumps(actor_critic.residual_action_scales)
        self.residual_config_json = json.dumps({
            "residual_enabled": self.residual_enabled,
            "residual_hidden_dims": self.residual_hidden_dims,
            "residual_action_scales": actor_critic.residual_action_scales,
        }, sort_keys=True)

    def forward(self, history: torch.Tensor, height_scan: Optional[torch.Tensor] = None) -> torch.Tensor:
        mean, _, _, _, _ = self.forward_with_diagnostics(history, height_scan)
        return mean

    def _encode(self, history: torch.Tensor, height_scan: Optional[torch.Tensor]):
        if history.dim() != 2 or history.shape[1] != self.num_actor_obs:
            raise ValueError("CTS student expects a batch of flattened observation histories")
        history = self.actor_normalizer(history)
        latent, student_weights = self.student_encoder(history, height_scan)
        current = history.index_select(-1, self.current_obs_indices)
        return latent, current, student_weights

    @torch.jit.export
    def forward_with_diagnostics(
            self, history: torch.Tensor, height_scan: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        latent, current, student_weights = self._encode(history, height_scan)
        inputs = torch.cat((latent, current), dim=-1)
        if self.actor_is_moe:
            mean, actor_weights, coarse, correction = self.actor.forward_with_diagnostics(inputs)
        else:
            mean = self.actor(inputs)
            actor_weights = inputs.new_empty((inputs.shape[0], 0))
            coarse, correction = mean, torch.zeros_like(mean)
        return mean, student_weights, actor_weights, coarse, correction

    @torch.jit.export
    def get_residual_enabled(self) -> bool:
        return self.residual_enabled

    @torch.jit.export
    def get_residual_config_json(self) -> str:
        # Preserve original Python decimal values rather than reconstructing
        # metadata from float32 buffers (0.1 would become 0.10000000149...).
        return self.residual_config_json

    @torch.jit.export
    def get_residual_action_scales(self) -> torch.Tensor:
        if self.actor_supports_residual:
            return self.actor.residual_action_scales.clone()
        return self.current_obs_indices.new_empty((0,), dtype=torch.float32)

    @torch.jit.export
    def get_expert_probabilities(self, history: torch.Tensor, height_scan: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Keep the established deployment API referring to student experts.
        return self.student_encoder.get_expert_probabilities(self.actor_normalizer(history), height_scan)

    @torch.jit.export
    def get_actor_expert_probabilities(self, history: torch.Tensor, height_scan: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.actor_is_moe:
            latent, current, _ = self._encode(history, height_scan)
            return self.actor.get_expert_probabilities(torch.cat((latent, current), dim=-1))
        return history.new_empty((history.shape[0], 0))

    @torch.jit.export
    def get_recovery_conditioned(self) -> bool:
        return self.recovery_conditioned

    @torch.jit.export
    def get_actor_type(self) -> str:
        return self.actor_type

    @torch.jit.export
    def get_student_encoder_type(self) -> str:
        return self.student_encoder_type

    @torch.jit.export
    def get_critic_type(self) -> str:
        return self.critic_type

    @torch.jit.export
    def get_num_critic_experts(self) -> int:
        return self.critic_expert_num

    @torch.jit.export
    def get_critic_task_count(self) -> int:
        return self.critic_task_count

    @torch.jit.export
    def get_critic_label_input(self) -> bool:
        return self.critic_label_input

    @torch.jit.export
    def get_critic_random_routing(self) -> bool:
        return self.critic_random_routing

    @torch.jit.export
    def get_teacher_map_attention(self) -> bool:
        return self.teacher_map_attention

    @torch.jit.export
    def get_teacher_frozen_terrain(self) -> bool:
        return self.teacher_frozen_terrain

    @torch.jit.export
    def get_student_frozen_terrain(self) -> bool:
        return self.student_frozen_terrain

    @torch.jit.export
    def get_num_actor_experts(self) -> int:
        return self.actor_expert_num

    @torch.jit.export
    def get_architecture(self) -> str:
        return "nezha_moe_cts"

    @torch.jit.export
    def get_num_actor_obs(self) -> int:
        return self.num_actor_obs

    @torch.jit.export
    def get_num_actions(self) -> int:
        return self.num_actions

    @torch.jit.export
    def get_num_experts(self) -> int:
        return self.num_experts

    @torch.jit.export
    def get_history_length(self) -> int:
        return self.history_length

    @torch.jit.export
    def get_observation_config_json(self) -> str:
        return self.observation_config_json

    @torch.jit.export
    def get_control_config_json(self) -> str:
        return self.control_config_json

    def export(self, path):
        path = os.path.abspath(os.fspath(path))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.eval()
        scripted = torch.jit.script(self)
        scripted.save(path)
        metadata = {
            "architecture": "nezha_moe_cts",
            "format_version": 1,
            "num_actor_obs": self.num_actor_obs,
            "num_actions": self.num_actions,
            "num_experts": self.num_experts,
            "student_encoder_type": self.student_encoder_type,
            "student_frozen_terrain": self.student_frozen_terrain,
            "actor_type": self.actor_type,
            "actor_expert_num": self.actor_expert_num,
            "recovery_conditioned": self.recovery_conditioned,
            "critic_type": self.critic_type,
            "critic_expert_num": self.critic_expert_num,
            "critic_task_count": self.critic_task_count,
            "critic_label_input": self.critic_label_input,
            "critic_random_routing": self.critic_random_routing,
            "residual_enabled": self.residual_enabled,
            "residual_hidden_dims": self.residual_hidden_dims,
            "residual_action_scales": json.loads(self.residual_action_scales_json),
            "observation_config": json.loads(self.observation_config_json),
            "control_config": json.loads(self.control_config_json),
        }
        with open(os.path.splitext(path)[0] + ".json", "w", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        return path


class RecoveryStudentExporter(CTSStudentExporter):
    """Mode is supplied per sample by the controller, outside the history."""

    def _actor_inputs(self, history: torch.Tensor, recovery_active: torch.Tensor):
        # Accept both [N] flags and the [N,1] column supplied by batched controllers.
        if recovery_active.dim() == 2 and recovery_active.size(1) == 1:
            recovery_active = recovery_active.squeeze(1)
        latent, current, student_weights = self._encode(history, None)
        return self.actor.conditioned_inputs(latent, current, recovery_active), student_weights

    def forward(self, history: torch.Tensor, recovery_active: torch.Tensor) -> torch.Tensor:
        return self.forward_with_diagnostics(history, recovery_active)[0]

    @torch.jit.export
    def forward_with_diagnostics(
            self, history: torch.Tensor, recovery_active: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        inputs, student_weights = self._actor_inputs(history, recovery_active)
        mean, actor_weights, coarse, correction = self.actor.forward_with_diagnostics(inputs)
        return mean, student_weights, actor_weights, coarse, correction

    @torch.jit.export
    def get_actor_expert_probabilities(self, history: torch.Tensor, recovery_active: torch.Tensor) -> torch.Tensor:
        inputs, _ = self._actor_inputs(history, recovery_active)
        return self.actor.get_expert_probabilities(inputs)
