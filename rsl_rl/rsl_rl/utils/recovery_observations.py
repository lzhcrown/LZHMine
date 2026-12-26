"""Shared Nezha self-righting observation and 50 Hz position-target contract."""

from copy import deepcopy

import torch

from rsl_rl.utils.cts_observations import validate_observation_config


RECOVERY_PROFILE = "dog27_recovery_nezha"
WHEEL_INDICES = (3, 7, 11, 15)
LEG_INDICES = tuple(i for i in range(16) if i not in WHEEL_INDICES)


def expand_leg_actions(actions):
    """Insert a zero after each leg's three commands for the passive wheel."""
    legs = actions.unflatten(-1, (4, 3))
    return torch.nn.functional.pad(legs, (0, 1)).flatten(-2)


def recovery_observation_config():
    def term(name, dim, noise=0.0):
        return dict(name=name, dim=dim, scale=1.0, noise=noise, clip=[-1.e6, 1.e6])

    proprio = [
        term("base_ang_vel", 3, .2),
        term("projected_gravity", 3, .05),
        term("leg_pos_rel", 12, .01),
        term("leg_vel", 12, 1.5),
        term("wheel_vel", 4, 1.),
        term("applied_target", 12),
    ]
    privileged = deepcopy(proprio)
    for item in privileged:
        item["noise"] = 0.
    privileged[4:4] = [
        term("height_scan", 187),
        term("base_lin_vel", 3),
        term("wheel_air_time", 4),
        term("wheel_contact", 4),
        term("wheel_contact_forces", 12),
    ]
    return validate_observation_config({
        "schema_version": 1,
        "observation_profile": RECOVERY_PROFILE,
        "history_length": 5,
        "history_order": "oldest_first",
        "history_layout": "term_major",
        "wheel_indices": list(WHEEL_INDICES),
        "height_offset": 0.,
        "height_grid_order": "xy",
        "contact_history_length": 3,  # CTS physics buffer, only the newest contact enters the critic.
        "proprioceptive_terms": proprio,
        "privileged_terms": privileged,
    })


def recovery_proprioceptive_signals(base_ang_vel, projected_gravity, dof_pos, dof_vel,
                                    default_dof_pos, safe_target):
    """Use FL, FR, RL, RR throughout. Continuous wheel angles are never observed."""
    reference = default_dof_pos[..., LEG_INDICES]
    return {
        "base_ang_vel": base_ang_vel,
        "projected_gravity": projected_gravity,
        "leg_pos_rel": dof_pos[..., LEG_INDICES] - reference,
        "leg_vel": dof_vel[..., LEG_INDICES],
        "wheel_vel": dof_vel[..., WHEEL_INDICES],
        "applied_target": safe_target - reference,
    }


def recovery_target(actions, measured, previous, default, limits, age, dt,
                    settle_steps=15, target_speed=2.5):
    """Map ±1 onto each leg's asymmetric soft range, then slew once per policy step."""
    request = actions.clamp(-1., 1.)
    travel = torch.where(request >= 0., limits[:, 1] - default, default - limits[:, 0])
    goal = (default + request * travel).clamp(min=limits[:, 0], max=limits[:, 1])
    goal = torch.where(age[:, None] < settle_steps, measured, goal)
    origin = torch.where(age[:, None] == 0, measured, previous)
    change = (goal - origin).clamp(-target_speed * dt, target_speed * dt)
    return origin + change, change / dt
