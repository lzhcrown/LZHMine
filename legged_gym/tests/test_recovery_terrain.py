"""CPU checks of the recovery collision mesh, scans and URDF-aware reset."""
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import torch

from legged_gym.terrains.recovery_terrain import RecoverySpawn, RecoveryTerrain


@pytest.fixture
def course():
    cfg = SimpleNamespace(mesh_type="trimesh", terrain_length=8., terrain_width=8.,
                          num_rows=3, num_cols=3, horizontal_scale=.05, vertical_scale=.001,
                          border_size=1.)
    return RecoveryTerrain(cfg, 4096)


def _raycast(course, x, y):
    # Independently intersect a vertical ray with upward-facing triangles.
    a, b, c = course.vertices[course.triangles].astype(float).transpose(1, 0, 2)
    edges = np.stack((b - a, c - a), axis=2)
    up = np.linalg.det(edges[:, :2]) > 1.e-8
    uv = np.linalg.solve(edges[up, :2], (np.array([x, y]) + course.cfg.border_size - a[up, :2])[..., None])
    inside = (uv.min(axis=(1, 2)) >= -1.e-6) & (uv.sum(axis=(1, 2)) <= 1 + 1.e-6)
    return (a[up, 2] + (edges[up] @ uv)[:, 2, 0])[inside].max()


def test_mesh_and_height_samples_agree(course):
    assert course.column_types == ("flat", "stairs", "slope")
    assert course.heightsamples.shape == (course.tot_rows, course.tot_cols)
    assert course.vertices.dtype == np.float32 and course.triangles.dtype == np.uint32
    assert course.triangles.max() < len(course.vertices)

    def check(x, y, z):
        assert _raycast(course, x, y) == pytest.approx(z, abs=2.e-6)
        ix, iy = np.rint((np.array([x, y]) + 1.) / .05).astype(int)
        assert course.heightsamples[ix, iy] * .001 == pytest.approx(z, abs=.00051)

    for row, angle in enumerate(np.deg2rad([8., 14., 20.])):
        x = 4. + row * 8.
        h = .1 + 3 * np.sin(angle)
        np.testing.assert_allclose(course.env_origins[row], [[x, 4, 0], [x, 12, .2], [x, 20, h]])
        check(x, 4., 0.)
        for dx, z in zip([-1.05, -.75, -.25, .25, .75, 1.05], [0., .1, .2, .3, .4, 0.]):
            check(x + dx, 12., z)
        for dx in (-2.5, 0., 2.5):
            check(x + dx, 20., h + dx * np.tan(angle))
        for y in (0., 8., 16., 24.):
            check(x, y, 0.)


def test_fixed_flat_releases_include_lidar_and_wheels():
    settings = SimpleNamespace(spawn_xy_range=0., spawn_clearance_range=[0., 0.])
    release = RecoverySpawn(SimpleNamespace(recovery=settings))
    assert release.centers.shape == (22, 3)
    assert (release.radius > 0.).sum() == 12
    flat = torch.zeros(1, dtype=torch.long)
    for pose, height in (("prone", .555956), ("left", .2969), ("right", .3211), ("back", .14801)):
        state = release.sample(torch.zeros(1, 3), flat, flat, pose)
        assert float(state[0, 2]) == pytest.approx(height, abs=5.e-5)
    with pytest.raises(ValueError, match="posture"):
        release.sample(torch.zeros(1, 3), flat, flat, "unknown")


def test_dog27_release_distribution():
    n = 16384
    flat = torch.zeros(n, dtype=torch.long)
    state = RecoverySpawn().sample(torch.zeros(n, 3), flat, flat, generator=torch.Generator().manual_seed(123))
    assert .159 < state[:, :2].abs().max() <= .16
    torch.testing.assert_close(state[:, 3:].norm(dim=1), torch.ones(n))
    cosine = 1. - 2. * state[:, 3:5].square().sum(1)
    upright = cosine >= np.cos(np.deg2rad(10.))
    inverted = cosine <= np.cos(np.deg2rad(165.))
    assert upright.float().mean().item() == pytest.approx(.07, abs=.01)
    assert inverted.float().mean().item() == pytest.approx(.15, abs=.01)
    middle = cosine[~(upright | inverted)]
    assert middle.max() <= .5 and middle.mean().item() == pytest.approx(-.233, abs=.015)


def test_random_releases_clear_all_shapes_on_every_tile(course):
    # Build an independent surface sample at box corners and both cylinder rims.
    release = RecoverySpawn()
    origins = torch.tensor(course.env_origins, dtype=torch.float32).reshape(-1, 3).repeat(128, 1)
    levels, types = torch.arange(9).repeat(128) // 3, torch.arange(9).repeat(128) % 3
    states = release.sample(origins, levels, types, generator=torch.Generator().manual_seed(321))
    delta = (states[:, :3] - origins).numpy()
    rotations = Rotation.from_quat(states[:, 3:].numpy()).as_matrix()
    angles = np.arange(64) * np.pi / 32.
    rim = np.stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)), axis=1)
    grades = np.tan(np.deg2rad([8., 14., 20.]))[levels.numpy(), None]
    clearances = np.full(len(origins), np.inf)
    for center, axes, half, radius in zip(release.centers.numpy(), release.axes.numpy(),
                                          release.half.numpy(), release.radius.numpy()):
        if radius:
            local = np.concatenate([rim * radius + half, rim * radius - half])
        else:
            local = np.array(list(product([-1., 1.], repeat=3))) * half
        points = local @ axes.T + center
        x = rotations[:, 0] @ points.T + delta[:, :1]
        z = rotations[:, 2] @ points.T + delta[:, 2:3]
        stair_height = (np.floor(x / .5) + 1) * .1
        ground = np.where(types[:, None].numpy() == 1, stair_height,
                          np.where(types[:, None].numpy() == 2, grades * x, 0.))
        clearances = np.minimum(clearances, (z - ground).min(1))
    assert clearances.min() >= .03 - 2.e-6
    # The stair bounds are conservative. Plane and slope are exact up to rim sampling.
    assert clearances[types.numpy() != 1].max() <= .0802
