"""Check the collision surfaces on both sides of each manual driving lane."""

from pathlib import Path
import unittest

import mujoco
import numpy as np


class TerrainCourseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scene = Path(__file__).resolve().parents[1] / "nezha/mjcf/scene.xml"
        cls.model = mujoco.MjModel.from_xml_path(str(scene))
        cls.data = mujoco.MjData(cls.model)
        mujoco.mj_forward(cls.model, cls.data)

    def assert_surface(self, x, y, height, geom_name):
        hit = np.array([-1], dtype=np.int32)
        terrain_groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        distance = mujoco.mj_ray(
            self.model, self.data, [x, y, 4.0], [0, 0, -1],
            terrain_groups, True, -1, hit,
        )
        self.assertEqual(hit[0], self.model.geom(geom_name).id)
        self.assertAlmostEqual(4.0 - distance, height)
        self.assertTrue(self.model.geom_contype[hit[0]] & 2)
        self.assertTrue(self.model.geom_conaffinity[hit[0]] & 1)

    def test_stairs_have_eight_square_risers_and_flat_landings(self):
        for lane, rise in (("stairs_25cm", .25), ("stairs_30cm", .30)):
            x, y, _ = self.model.site("spawn_" + lane).pos
            self.assert_surface(x, y, 0, "floor")
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                for level in range(1, 9):
                    # Sample both faces of every boundary, including the edge of the summit.
                    radius = 3.60 - (level - 1) * .30
                    outside = f"{lane}_step_{level - 1}" if level > 1 else "floor"
                    self.assert_surface(4.65 + dx * (radius + .01), y + dy * (radius + .01),
                                        (level - 1) * rise, outside)
                    self.assert_surface(4.65 + dx * (radius - .01), y + dy * (radius - .01),
                                        level * rise, f"{lane}_step_{level}")
            self.assert_surface(4.65, y, 8 * rise, f"{lane}_step_8")

    def test_platforms_have_five_metre_square_tops_and_flat_landings(self):
        for lane, height in (("platform_90cm", .9), ("platform_100cm", 1.)):
            x, y, _ = self.model.site("spawn_" + lane).pos
            self.assert_surface(x, y, 0, "floor")
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                self.assert_surface(4.65 + dx * 2.49, y + dy * 2.49, height, lane)
                self.assert_surface(4.65 + dx * 2.51, y + dy * 2.51, 0, "floor")
