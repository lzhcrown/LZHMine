"""Thunder Method 1 observation terms mapped onto Nezha's native joint order."""

from copy import deepcopy

from rsl_rl.utils.cts_observations import validate_observation_config


# Nezha actions are FL, FR, RL, RR with a wheel after each set of three leg
# joints. Thunder's action manager concatenates FR, FL, RR, RL legs, then wheels.
METHOD1_ACTION_INDICES = (4, 5, 6, 0, 1, 2, 12, 13, 14, 8, 9, 10, 7, 3, 15, 11)
METHOD1_PROFILE = "recovery_method1"


def recovery_method1_observation_config(wheel_indices=None, height_map_dim=187):
    def term(name, dim, noise=0.0, clip=(-100.0, 100.0), scale=1.0):
        return {"name": name, "dim": dim, "scale": scale, "noise": noise, "clip": list(clip)}

    wheels = [3, 7, 11, 15]
    if wheel_indices is not None and list(wheel_indices) != wheels:
        raise ValueError("Method 1 expects the Nezha FL, FR, RL, RR interleaved wheel order")
    proprio = [
        term("actions", 16),
        term("projected_gravity", 3, noise=0.05),
        term("base_ang_vel", 3, noise=0.2),
        term("leg_pos", 12, noise=0.01),
        term("leg_vel", 12, noise=1.5),
        term("wheel_vel", 4, noise=1.5),
        term("previous_leg_pos", 12),
        term("previous_leg_vel", 12),
        term("previous_wheel_vel", 4),
    ]
    privileged = deepcopy(proprio)
    for item in privileged:
        item["noise"] = 0.0
    privileged.extend((
        term("base_lin_vel", 3),
        term("priv_base_ang_vel", 3),
        term("base_height", 1, clip=(-5.0, 5.0)),
        term("wheel_contact", 4, clip=(0.0, 1.0)),
        term("body_contact_force", 9, clip=(0.0, 500.0), scale=0.01),
        term("height_scan", height_map_dim, clip=(-1.0, 1.0)),
    ))
    return validate_observation_config({
        "schema_version": 1,
        "observation_profile": METHOD1_PROFILE,
        "history_length": 1,
        "history_order": "oldest_first",
        "history_layout": "term_major",
        "wheel_indices": wheels,
        "height_offset": 0.5,
        "height_grid_order": "xy",
        "contact_history_length": 3,
        "proprioceptive_terms": proprio,
        "privileged_terms": privileged,
    })


def recovery_proprioceptive_signals(actions, projected_gravity, base_ang_vel,
                                    dof_pos, dof_vel, previous_dof_pos, previous_dof_vel,
                                    leg_indices, wheel_indices):
    """Build the nine raw terms from absolute joint angles in simulator order."""
    return {
        "actions": actions[..., METHOD1_ACTION_INDICES],
        "projected_gravity": projected_gravity,
        "base_ang_vel": base_ang_vel,
        "leg_pos": dof_pos[..., leg_indices],
        "leg_vel": dof_vel[..., leg_indices],
        "wheel_vel": dof_vel[..., wheel_indices],
        "previous_leg_pos": previous_dof_pos[..., leg_indices],
        "previous_leg_vel": previous_dof_vel[..., leg_indices],
        "previous_wheel_vel": previous_dof_vel[..., wheel_indices],
    }
