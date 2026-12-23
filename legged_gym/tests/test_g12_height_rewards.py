"""Verify the G12 v1/v9 and v2/v12 clearance ablations on CPU."""

import pytest
import torch

from test_g12_v11_dog27 import (
    actual_config_module, counterpart, env, make_dog27_course, mixed, robot, tick,
)


@pytest.mark.parametrize("mixed,parent", [("g12_v1", "g12_v9"), ("g12_v2", "g12_v12")], indirect=["mixed"])
@pytest.mark.parametrize("error", [0., .10, -.10])
def test_platform_clearance_cost_once_on_ground_stairs_and_platform(mixed, actual_config_module, parent, error):
    baseline = make_dog27_course(counterpart(mixed, actual_config_module, parent))
    current = make_dog27_course(mixed)
    for e in (baseline, current):
        # Vary terrain height across the scan and between tiles. Leave the
        # separate 63-point under-body estimate fixed at the target.
        e.measured_heights[:, ::2] = .2
        e.measured_heights += torch.tensor([.5, -.2, 1.])[:, None]
        e.root_states[:, 2] = e.measured_heights.mean(1) + .53 + error
        e.stair_course.progress_reward[1] = 12.5
        tick(e, resample=True)

    assert current.get_reward_task_ids().tolist() == [0, 0, 1]
    assert "dog27_base_height" not in baseline.episode_sums
    penalty = -10. * current.dt * error**2
    delta = torch.tensor([penalty, penalty, 0.])
    torch.testing.assert_close(current.episode_sums["dog27_base_height"], delta, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(current.episode_sums["base_height"], torch.tensor([0., 0., penalty]),
                               rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(current.rew_buf - baseline.rew_buf, delta, rtol=1e-5, atol=1e-7)
    for name, value in baseline.episode_sums.items():
        torch.testing.assert_close(current.episode_sums[name], value, rtol=0., atol=0.)
    torch.testing.assert_close(current.dog27_rewards.tracking_sum, baseline.dog27_rewards.tracking_sum)
