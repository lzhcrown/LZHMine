"""Check MuJoCo collision surfaces against the Isaac Gym fixed evaluation course."""

from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np

from legged_gym.evaluation.patch_terrain import PatchEvaluationTerrain


SIDES = (("east", 1, 0), ("west", -1, 0), ("north", 0, 1), ("south", 0, -1))


class TerrainCourseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scene = Path(__file__).resolve().parents[1] / "nezha/mjcf/scene.xml"
        cls.model = mujoco.MjModel.from_xml_path(str(scene))
        cls.data = mujoco.MjData(cls.model)
        mujoco.mj_forward(cls.model, cls.data)

        names = ("stairs_convex_25cm", "stairs_convex_30cm", "platform_90cm", "platform_100cm")
        reference = PatchEvaluationTerrain(SimpleNamespace(mesh_type="heightfield", type_names=names), len(names))
        spawns = reference.sample_spawns(np.arange(len(names)), np.random.default_rng(0))["ground_positions"]
        # Translate all four Isaac lanes together, anchoring the 30 cm lane to its MuJoCo start.
        translation = cls.model.site("spawn_stairs_30cm").pos[:2] - spawns[1, :2]
        cls.tiles = reference.metadata["tiles"]
        cls.centers = reference.env_origins[0, :, :2] + translation
        cls.spawn_xy = spawns[:, :2] + translation

    def assert_surface(self, x, y, height, *geom_names):
        hit = np.array([-1], dtype=np.int32)
        terrain_groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        distance = mujoco.mj_ray(
            self.model, self.data, [x, y, 4.0], [0, 0, -1],
            terrain_groups, True, -1, hit,
        )
        self.assertIn(hit[0], [self.model.geom(name).id for name in geom_names])
        self.assertAlmostEqual(4.0 - distance, height)
        self.assertTrue(self.model.geom_contype[hit[0]] & 2)
        self.assertTrue(self.model.geom_conaffinity[hit[0]] & 1)

    def test_lane_markers_match_relative_isaac_start_positions(self):
        for i, tile in enumerate(self.tiles):
            lane = tile["type"].replace("stairs_convex_", "stairs_")
            marker = self.model.site("spawn_" + lane).pos
            np.testing.assert_allclose(marker[:2], self.spawn_xy[i], atol=1e-9)
            self.assertAlmostEqual(marker[2], 0.)

    def test_stair_boundaries_match_all_four_sides_of_isaac_terraces(self):
        for i, tile in enumerate(self.tiles[:2]):
            lane = tile["type"].replace("stairs_convex_", "stairs_")
            rise = tile["step_height_m"]
            levels = tile["steps_per_side"]
            cx, cy = self.centers[i]
            self.assert_surface(*self.spawn_xy[i], 0, "floor")
            for side, dx, dy in SIDES:
                outside = "floor"
                for level, inset in enumerate(tile["terrace_inset_edges_m"], start=1):
                    radius = tile["patch_width_m"] / 2 - inset
                    inside = f"{lane}_step_{level}"
                    if level < levels:
                        inside += "_" + side
                    with self.subTest(lane=lane, side=side, level=level):
                        self.assert_surface(cx + dx * (radius + .01), cy + dy * (radius + .01),
                                            (level - 1) * rise, outside)
                        self.assert_surface(cx + dx * (radius - .01), cy + dy * (radius - .01),
                                            level * rise, inside)
                    outside = inside
            self.assert_surface(cx, cy, tile["central_platform_height_m"], f"{lane}_step_{levels}")

    def test_stair_treads_extend_to_ground_without_overlapping(self):
        for tile in self.tiles[:2]:
            lane = tile["type"].replace("stairs_convex_", "stairs_")
            blocks = [self.model.geom(i) for i in range(self.model.ngeom)
                      if self.model.geom(i).name.startswith(lane + "_step_")]
            self.assertEqual(len(blocks), 4 * (tile["steps_per_side"] - 1) + 1)
            self.assert_grounded_disjoint_blocks(blocks)

    def assert_grounded_disjoint_blocks(self, blocks):
        for block in blocks:
            with self.subTest(block=block.name):
                self.assertAlmostEqual(block.pos[2] - block.size[2], 0)
        for a, b in combinations(blocks, 2):
            overlap = np.minimum(a.pos[:2] + a.size[:2], b.pos[:2] + b.size[:2]) - np.maximum(
                a.pos[:2] - a.size[:2], b.pos[:2] - b.size[:2])
            self.assertFalse(np.all(overlap > 1e-9), f"{a.name} overlaps {b.name}")

    def test_platforms_match_isaac_tops_and_landings(self):
        for i, tile in enumerate(self.tiles[2:], start=2):
            lane = tile["type"]
            cx, cy = self.centers[i]
            height = tile["platform_height_m"]
            blocks = [self.model.geom(j) for j in range(self.model.ngeom)
                      if self.model.geom(j).name == lane or self.model.geom(j).name.startswith(lane + "_")]
            self.assertEqual(len(blocks), 5, lane)
            self.assert_grounded_disjoint_blocks(blocks)
            names = [block.name for block in blocks]
            self.assertAlmostEqual(sum(4 * block.size[0] * block.size[1] for block in blocks),
                                   np.prod(tile["platform_size_xy_m"]))
            self.assert_surface(*self.spawn_xy[i], 0, "floor")

            # Raycast the center of every rectangular region, the shared seams and
            # their intersections. Sample both sides of all four exterior edges.
            axes = []
            for axis, center in enumerate((cx, cy)):
                half = tile["platform_size_xy_m"][axis] / 2
                edges = np.unique(np.round([block.pos[axis] + sign * block.size[axis]
                                            for block in blocks for sign in (-1, 1)], 9))
                np.testing.assert_allclose(edges[[0, -1]], [center - half, center + half], atol=1e-6, rtol=0)
                axes.append([*edges[1:-1], *((edges[:-1] + edges[1:]) / 2),
                             edges[0] - .001, edges[0] + .001, edges[-1] - .001, edges[-1] + .001])
            for x, y in product(*axes):
                with self.subTest(lane=lane, x=x, y=y):
                    if (abs(x - cx) < tile["platform_size_xy_m"][0] / 2
                            and abs(y - cy) < tile["platform_size_xy_m"][1] / 2):
                        self.assert_surface(x, y, height, *names)
                    else:
                        self.assert_surface(x, y, 0, "floor")
