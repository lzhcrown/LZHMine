"""Optional Go2W Genesis training settings mapped to the Nezha CTS runner."""

from experiments.registry import PLATFORM_V2_EXPERIMENT


def enabled(args, runner, saved_runner=None):
    """A resume always follows its checkpoint, even if the flag was omitted."""
    requested = getattr(args, "genesis_training", False)
    if getattr(runner, "experiment_key", None) != PLATFORM_V2_EXPERIMENT:
        if requested:
            raise ValueError("--genesis_training is only supported by g12_v2")
        return False
    if saved_runner is None:
        return requested
    saved = saved_runner.get("genesis_training", False)
    if requested and not saved:
        raise ValueError("This checkpoint used standard G12 training. Use --init_from to enable --genesis_training.")
    return saved


def configure_domain_randomization(cfg):
    # wheel_quadruped_genesis@79a5ea6, locomotion/config/wheel_legged.yaml:221-232.
    # Use G12's per-environment contact material and gain multipliers. Nezha's
    # nominal gains, motor limits, reference pose and action delay remain intact.
    rand = cfg.domain_rand
    rand.randomize_friction = rand.randomize_payload_mass = rand.randomize_com_displacement = True
    rand.randomize_kp = rand.randomize_kd = True
    rand.friction_range = [0.2, 1.6]
    rand.payload_mass_range = [-1.5, 1.5]
    # progression.py:217-219 uses the configured 0.05 m as the full interval.
    rand.com_displacement_range = [-0.025, 0.025]
    rand.kp_range = [0.8, 1.2]
    rand.kd_range = [0.8, 1.2]


def configure_learner(cfg, *, resuming, warm_start):
    cfg.runner.genesis_training = True
    tags = getattr(cfg.runner, "wandb_tags", [])
    if "genesis_training" not in tags:
        cfg.runner.wandb_tags = [*tags, "genesis_training"]
    if resuming:
        return  # Saved PPO settings, learned policy and both Adam states take precedence.

    # wheel_legged.yaml:1-35. 24 Nezha steps at 50 Hz cover the same 0.48 s
    # as 48 Genesis steps at 100 Hz. Keep the CTS split and student optimizer.
    if not warm_start:
        # A warm start must keep both the learned std and its original policy metadata.
        cfg.policy.init_noise_std = 0.5
    ppo = cfg.algorithm
    ppo.learning_rate = 1e-4
    ppo.value_loss_coef = 0.5
    ppo.schedule = "adaptive"
    ppo.desired_kl = 0.01
    ppo.clip_param = 0.2
    ppo.entropy_coef = 0.01
    ppo.gamma = 0.99
    ppo.lam = 0.95
    ppo.max_grad_norm = 1.0
    ppo.num_learning_epochs = 5
    ppo.num_mini_batches = 4
    ppo.use_clipped_value_loss = True
