# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

import copy
import os
from datetime import datetime
from types import SimpleNamespace

from rsl_rl.runners import MoECTSOnPolicyRunner
from rsl_rl.utils.cts_checkpoint import (
    DIMENSION_KEYS, load_cts_checkpoint, resolve_map_encoder_checkpoint, validate_checkpoint_policy,
)
from rsl_rl.utils.cts_initialization import WARM_START_TARGET_KEYS, validate_initialization_source

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.terrains.wf import PLATFORM_TYPES
from experiments.g12_v2 import training as genesis_training
from experiments.registry import (COURSE_EXPERIMENT_KEYS, G7_V1_EXPERIMENT, G7_V2_EXPERIMENT,
                                  RECOVERY_EXPERIMENT_KEYS, G12_W1W2_REVISIONS, G12_V12_ABLATION_KEYS,
                                  G12_V13_ABLATION_KEYS, G13_V1_EXPERIMENT,
                                  MIXED_COURSE_EXPERIMENT_KEYS, PLATFORM_V1_EXPERIMENT, PLATFORM_V2_EXPERIMENT,
                                  PLATFORM_V4_EXPERIMENT,
                                  PLATFORM_V4_SINGLE_VALUE_EXPERIMENT, PLATFORM_V6_EXPERIMENT,
                                  PLATFORM_V7_EXPERIMENT, PLATFORM_V8_EXPERIMENT, PLATFORM_V9_EXPERIMENT,
                                  PLATFORM_V10_EXPERIMENT, PLATFORM_V11_EXPERIMENT, PLATFORM_V12_EXPERIMENT,
                                  PLATFORM_V13_EXPERIMENT, PLATFORM_V14_EXPERIMENT, clone_config,
                                  validate_experiment_revision)
from .helpers import (
    get_args, update_cfg_from_args, class_to_dict, update_class_from_dict,
    get_load_path, set_seed, parse_sim_params,
)


class TaskRegistry:
    def __init__(self):
        self.task_classes = {}
        self.env_cfgs = {}
        self.train_cfgs = {}

    def register(self, name, task_class, env_cfg, train_cfg):
        self.task_classes[name] = task_class
        self.env_cfgs[name] = clone_config(env_cfg)
        self.train_cfgs[name] = clone_config(train_cfg)

    def get_task_class(self, name):
        return self.task_classes[name]

    def get_cfgs(self, name):
        # Play/resume overrides must not mutate defaults for subsequent envs.
        env_cfg = copy.deepcopy(self.env_cfgs[name])
        train_cfg = copy.deepcopy(self.train_cfgs[name])
        env_cfg.seed = train_cfg.seed
        return env_cfg, train_cfg

    @staticmethod
    def _resume_path(train_cfg, log_root="default"):
        if not train_cfg.runner.resume:
            return None
        if train_cfg.runner.resume_path:
            return train_cfg.runner.resume_path
        if log_root == "default":
            log_root = os.path.join(LEGGED_GYM_ROOT_DIR, "logs", train_cfg.runner.experiment_name)
        if log_root is None:
            raise ValueError("Resume requires a log root or runner.resume_path")
        return get_load_path(log_root, train_cfg.runner.load_run, train_cfg.runner.checkpoint)

    @staticmethod
    def _validate_experiment_checkpoint(train_cfg, checkpoint):
        experiment_key = getattr(train_cfg.runner, "experiment_key", None)
        source_key = checkpoint.get("train_config", {}).get("runner", {}).get("experiment_key")
        # Archived checkpoints also carry task-specific environments and must not
        # silently restore them when resuming a different experiment.
        saved_platform_task = (source_key or "").startswith(("g7_platform", "g12_", "g13_"))
        if experiment_key != source_key and (
                experiment_key in COURSE_EXPERIMENT_KEYS or source_key in COURSE_EXPERIMENT_KEYS or saved_platform_task):
            hint = " Use --init_from to change training tasks."
            if (G7_V1_EXPERIMENT in (experiment_key, source_key) or G13_V1_EXPERIMENT in (experiment_key, source_key)
                    or getattr(train_cfg.policy, "teacher_frozen_terrain", False)
                    or checkpoint.get("policy_config", {}).get("teacher_frozen_terrain", False)):
                hint = " Use the matching experiment entry point."
            raise ValueError(
                "Resume requires the same experiment_key: "
                "checkpoint={!r}, target={!r}.{}".format(source_key, experiment_key, hint)
            )
        if experiment_key:
            validate_experiment_revision(experiment_key, checkpoint)
            validate_checkpoint_policy(checkpoint, class_to_dict(train_cfg.policy))

    @staticmethod
    def _restore_asset_path(env_cfg):
        """Relocate a stale checkout path without replacing an existing asset."""
        if hasattr(env_cfg, "joint_recovery"):
            TaskRegistry._restore_asset_path(env_cfg.joint_recovery)
        asset = getattr(env_cfg, "asset", None)
        configured_path = getattr(asset, "file", None)
        if configured_path is None:
            return
        resolved_path = os.fspath(configured_path).format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
        if os.path.isfile(resolved_path):
            return
        marker = os.sep + "resources" + os.sep
        if os.path.isabs(resolved_path) and marker in resolved_path:
            suffix = resolved_path.split(marker, 1)[1]
            relocated_path = os.path.join(LEGGED_GYM_ROOT_DIR, "resources", suffix)
            if os.path.isfile(relocated_path):
                asset.file = relocated_path
                return
            raise FileNotFoundError(
                "Checkpoint asset does not exist: {}. Relocated asset also missing: {}"
                .format(resolved_path, relocated_path)
            )
        raise FileNotFoundError("Checkpoint asset does not exist: " + resolved_path)

    @staticmethod
    def _initialization_path(train_cfg, args):
        path = getattr(args, "cts_init_from", None) or getattr(args, "init_from", None)
        if path is None:
            return None
        if getattr(train_cfg.policy, "recovery_conditioned", False):
            raise ValueError("g13_v1 uses a mode-conditioned actor. Use --from_scratch or --resume with g13_v1.")
        if getattr(train_cfg.policy, "teacher_frozen_terrain", False):
            raise ValueError("--init_from is unsupported for frozen terrain policies")
        if train_cfg.runner.resume or getattr(args, "from_scratch", False):
            raise ValueError("--init_from cannot be combined with --resume or --from_scratch")
        path = os.path.abspath(os.path.expanduser(path))
        if not os.path.isfile(path):
            raise FileNotFoundError("Initialization checkpoint does not exist: " + path)
        return path

    @staticmethod
    def restore_environment_config(env_cfg, saved, warm_start=False):
        """Load the saved WF map for replay or use the new map on a legacy warm start."""
        saved_rewards = saved.get("rewards", {})
        if not warm_start and "scales" in saved_rewards:
            # New mixed-course reward settings can be absent from earlier snapshots of the same task.
            rewards = getattr(env_cfg, "rewards", None)
            # Dog27 replaces the entire ordinary vocabulary. A recursive merge
            # would leave unrelated terms in the other experiment's table.
            if "dog27" in saved_rewards or hasattr(rewards, "dog27"):
                rewards.scales = SimpleNamespace()
            for field in ("wheel_stop_penalty_all_speeds", "wheel_stop_speed_threshold",
                          "maneuver_swing_time_s", "maneuver_clearance_m", "maneuver_step_cooldown_s",
                          "maneuver_min_swing_distance_m", "maneuver_contact_loss_scale", "maneuver_gait",
                          "maneuver_scales", "maneuver_overrides", "genesis_maneuver",
                          "legbot_scales", "legbot", "dog27"):
                if field not in saved_rewards and hasattr(rewards, field):
                    delattr(rewards, field)
            scales = getattr(rewards, "scales", None)
            for field in ("hip_action_smoothness", "thigh_calf_action_smoothness",
                          "turn_in_place_orientation", "maneuver_ang_vel_xy", "maneuver_step",
                          "maneuver_orientation", "maneuver_foot_height", "maneuver_contact_timing"):
                if field not in saved_rewards["scales"] and hasattr(scales, field):
                    delattr(scales, field)
        if not warm_start and "commands" in saved:
            for field in ("turn_in_place_ratio", "lateral_ratio", "maneuver_flat_rough_only",
                          "maneuver_terrain_types", "maneuver_turn_max_speed", "maneuver_turn_min_yaw",
                          "maneuver_lateral_min_speed", "maneuver_reserved_only"):
                if field not in saved["commands"] and hasattr(env_cfg.commands, field):
                    delattr(env_cfg.commands, field)
        if ("platform_scales" in saved_rewards and "platform_reward_profile" not in saved_rewards
                and getattr(getattr(env_cfg, "rewards", None), "platform_reward_profile", None)):
            # A pre-highplatform G12_v1 checkpoint carries the original M20
            # scales. Restore its formulas and clipping along with those scales.
            saved = dict(saved, rewards=dict(saved_rewards, platform_reward_profile=None,
                                             platform_heading_target=None))
        saved_terrain = saved.get("terrain", {})
        target = getattr(env_cfg, "terrain", None)
        if (not warm_start and "num_rows" in saved_terrain and "terrain_max_levels" not in saved_terrain
                and hasattr(target, "terrain_max_levels")):
            # Older mixed-course checkpoints predate per-terrain curriculum caps.
            vars(target).pop("terrain_max_levels", None)
        if (not warm_start and saved_terrain.get("generator_profile") == "legbot_wf"
                and "num_rows" in saved_terrain and "ordinary_max_level" not in saved_terrain
                and getattr(target, "ordinary_max_level", None) is not None):
            # Earlier G13 runs allowed every terrain to use all rows. Replay/resume their recorded map.
            vars(target).pop("ordinary_max_level", None)
        legacy_wf = (saved_terrain.get("generator_profile") == "legbot_wf"
                     and getattr(target, "generator_profile", None) == "legbot_wf"
                     and "num_rows" in saved_terrain and "difficulty_reference_rows" not in saved_terrain)
        if legacy_wf:
            saved_terrain = saved_terrain.copy()
            if warm_start:
                # New runs use the target curriculum; other source settings
                # (including tuned commands and rewards) still transfer.
                for key in ("num_rows", "wf_sub_terrains", "terrain_proportions"):
                    saved_terrain.pop(key, None)
                target_ranges = env_cfg.commands.wf_settings["terrain_max_command_ranges"]
            else:
                saved_terrain["difficulty_reference_rows"] = saved_terrain["num_rows"]
            saved = dict(saved, terrain=saved_terrain)
        elif warm_start and saved_terrain.get("generator_profile") == "legbot_wf":
            # The first 20-row maps still used the original 10 cm stair grid.
            # Transfer any tuned heights while adopting the target tread geometry.
            specs = saved_terrain.get("wf_sub_terrains", {}).copy()
            target_specs = getattr(target, "wf_sub_terrains", {})
            for kind in ("stairs_up", "stairs_down"):
                if (kind in specs and "horizontal_scale" not in specs[kind]
                        and "horizontal_scale" in target_specs.get(kind, {})):
                    specs[kind] = dict(specs[kind], step_width=target_specs[kind]["step_width"],
                                       horizontal_scale=target_specs[kind]["horizontal_scale"])
            if specs:
                saved = dict(saved, terrain=dict(saved_terrain, wf_sub_terrains=specs))
        update_class_from_dict(env_cfg, saved)
        if legacy_wf and warm_start:
            settings = env_cfg.commands.wf_settings
            ranges = settings["terrain_max_command_ranges"].copy()
            for kind in PLATFORM_TYPES:
                if kind not in ranges:
                    limits = ranges["obstacles"] if "obstacles" in ranges else target_ranges[kind]
                    ranges[kind] = copy.deepcopy(limits)
            env_cfg.commands.wf_settings = dict(settings, terrain_max_command_ranges=ranges)

    def make_env(self, name, args=None, env_cfg=None, env_class=None):
        args = get_args() if args is None else args
        if name not in self.task_classes:
            raise ValueError("Task with name: {} was not registered".format(name))
        default_env_cfg, train_cfg = self.get_cfgs(name)
        if env_cfg is None:
            env_cfg = default_env_cfg
        _, train_cfg = update_cfg_from_args(None, train_cfg, args)
        init_path = self._initialization_path(train_cfg, args)
        # Training supplies this option even when omitted. Play and standalone
        # environment construction do not need a stage-one artifact.
        if hasattr(args, "map_encoder_checkpoint"):
            resolve_map_encoder_checkpoint(
                (getattr(train_cfg.policy, "teacher_frozen_terrain", False)
                 or getattr(train_cfg.policy, "student_frozen_terrain", False)),
                args.map_encoder_checkpoint, train_cfg.runner.resume,
            )
        resume_path = self._resume_path(train_cfg)
        source_path = init_path or resume_path
        saved_runner = None
        if source_path is not None:
            checkpoint = load_cts_checkpoint(source_path)
            if init_path:
                validate_initialization_source(checkpoint, class_to_dict(train_cfg.policy))
            else:
                self._validate_experiment_checkpoint(train_cfg, checkpoint)
                saved_runner = checkpoint.get("train_config", {}).get("runner", {})
            experiment_key = getattr(train_cfg.runner, "experiment_key", None)
            saved_environment = checkpoint.get("environment_config", {})
            # Native training tasks own their terrain, commands and observation schema.
            keep_target_environment = init_path and (
                experiment_key in (G7_V1_EXPERIMENT, G7_V2_EXPERIMENT, *RECOVERY_EXPERIMENT_KEYS,
                                   *MIXED_COURSE_EXPERIMENT_KEYS)
                or checkpoint.get("train_config", {}).get("runner", {}).get("experiment_key") in (
                    G7_V2_EXPERIMENT, *RECOVERY_EXPERIMENT_KEYS, *G12_W1W2_REVISIONS)
                or saved_environment.get("terrain", {}).get("generator_profile") in (
                    "dreamwaq_highplatform", "w1w2_stair_course", "w1w2_with_platforms")
            )
            if not keep_target_environment:
                if saved_environment:
                    self.restore_environment_config(env_cfg, saved_environment, warm_start=bool(init_path))
                env_cfg.env.observation_config = copy.deepcopy(checkpoint["observation_config"])
            self._restore_asset_path(env_cfg)
            # Keep the resolved file even after a new run directory exists.
            if init_path:
                args.cts_init_from = init_path
            else:
                args.cts_resume_path = resume_path
        if genesis_training.enabled(args, train_cfg.runner, saved_runner) and not resume_path:
            genesis_training.configure_domain_randomization(env_cfg)
        env_cfg, _ = update_cfg_from_args(env_cfg, None, args)
        set_seed(env_cfg.seed)
        sim_params = parse_sim_params(args, {"sim": class_to_dict(env_cfg.sim)})
        if env_class is None:
            env_class = self.task_classes[name]
        env = env_class(
            cfg=env_cfg, sim_params=sim_params, physics_engine=args.physics_engine,
            sim_device=args.sim_device, headless=args.headless,
        )
        return env, env_cfg

    def make_alg_runner(self, env, name=None, args=None, train_cfg=None, log_root="default"):
        args = get_args() if args is None else args
        if getattr(args, "horovod", False):
            raise ValueError("MoE-CTS currently supports single-device training; remove --horovod")
        if train_cfg is None:
            if name is None:
                raise ValueError("Either name or train_cfg must be provided")
            _, train_cfg = self.get_cfgs(name)
        _, train_cfg = update_cfg_from_args(None, train_cfg, args)
        if train_cfg.runner_class_name != "MoECTSOnPolicyRunner":
            raise ValueError("This branch trains Nezha with MoECTSOnPolicyRunner")
        init_path = self._initialization_path(train_cfg, args)
        resume_path = getattr(args, "cts_resume_path", None) or self._resume_path(train_cfg, log_root)
        saved_runner = None
        if resume_path is not None:
            checkpoint = load_cts_checkpoint(resume_path)
            self._validate_experiment_checkpoint(train_cfg, checkpoint)
            # Architecture was checked before restoring the saved training settings.
            for key, value in checkpoint["policy_config"].items():
                if key not in DIMENSION_KEYS:
                    setattr(train_cfg.policy, key, copy.deepcopy(value))
            update_class_from_dict(train_cfg.algorithm, checkpoint["train_config"]["algorithm"])
            saved_runner = checkpoint["train_config"]["runner"]
            train_cfg.runner.num_steps_per_env = saved_runner["num_steps_per_env"]
            if (getattr(args, "run_name", None) is None
                    and not getattr(train_cfg.runner, "experiment_key", None)):
                train_cfg.runner.run_name = saved_runner.get("run_name") or (
                    "cts_actor_moe" if train_cfg.policy.actor_type == "moe" else "cts_mlp_baseline"
                )
            # Keep this experiment's labels, including when resuming a compatible
            # legacy checkpoint whose old directory is no longer an active group.
            if not getattr(train_cfg.runner, "experiment_key", None):
                for key in ("wandb_tags", "wandb_notes"):
                    if key in saved_runner:
                        setattr(train_cfg.runner, key, copy.deepcopy(saved_runner[key]))
        use_genesis = genesis_training.enabled(args, train_cfg.runner, saved_runner)
        if init_path is not None:
            checkpoint = load_cts_checkpoint(init_path)
            validate_initialization_source(checkpoint, class_to_dict(train_cfg.policy))
            # Retain the target experiment's architecture extensions while
            # restoring the shared backbone and source training hyperparameters.
            for key, value in checkpoint["policy_config"].items():
                if key not in DIMENSION_KEYS and key not in WARM_START_TARGET_KEYS:
                    setattr(train_cfg.policy, key, copy.deepcopy(value))
            # Switching either way between the v2 training profiles transfers
            # learned weights, but the new run owns its optimizer settings.
            source_genesis = checkpoint["train_config"]["runner"].get("genesis_training", False)
            if not use_genesis and not source_genesis:
                temporal_coef = getattr(train_cfg.algorithm, "temporal_loss_coef", 0.0)
                update_class_from_dict(train_cfg.algorithm, checkpoint["train_config"]["algorithm"])
                train_cfg.algorithm.temporal_loss_coef = temporal_coef
            train_cfg.runner.num_steps_per_env = checkpoint["train_config"]["runner"]["num_steps_per_env"]
        if use_genesis:
            genesis_training.configure_learner(train_cfg, resuming=resume_path is not None,
                                               warm_start=init_path is not None)
        if log_root == "default":
            log_root = os.path.join(LEGGED_GYM_ROOT_DIR, "logs", train_cfg.runner.experiment_name)
        log_dir = None if log_root is None else os.path.join(
            log_root, datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + train_cfg.runner.run_name,
        )
        if resume_path is not None:
            print("Loading model from: {}".format(resume_path))
        runner = MoECTSOnPolicyRunner(
            env, class_to_dict(train_cfg), log_dir, device=args.rl_device,
            map_encoder_checkpoint=getattr(args, "map_encoder_checkpoint", None), resume_path=resume_path,
            log_task_value_diagnostics=getattr(train_cfg.runner, "experiment_key", None) in (
                PLATFORM_V1_EXPERIMENT, PLATFORM_V2_EXPERIMENT, PLATFORM_V4_EXPERIMENT, PLATFORM_V4_SINGLE_VALUE_EXPERIMENT,
                PLATFORM_V6_EXPERIMENT, PLATFORM_V7_EXPERIMENT, PLATFORM_V8_EXPERIMENT, PLATFORM_V9_EXPERIMENT,
                PLATFORM_V10_EXPERIMENT, PLATFORM_V11_EXPERIMENT, PLATFORM_V12_EXPERIMENT, PLATFORM_V13_EXPERIMENT,
                PLATFORM_V14_EXPERIMENT, G13_V1_EXPERIMENT, *G12_V12_ABLATION_KEYS, *G12_V13_ABLATION_KEYS),
        )
        if init_path is not None:
            print("Initializing CTS policy with fresh optimizers from: " + init_path)
            initialized = runner.initialize_from(init_path)
            if initialized.get("critic") == "reinitialized_task_heads":
                print("Initialized two new independent value networks for ordinary and high-platform terrain.")
        return runner, train_cfg


task_registry = TaskRegistry()
