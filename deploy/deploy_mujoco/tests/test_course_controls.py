"""Manual drive controls and lane resets in the four-obstacle scene."""
from pathlib import Path
import unittest

import mujoco
import numpy as np

from deploy.deploy_mujoco.deploy_mujoco import KeyboardCommandController, TERRAIN_NAMES, _terrain_spawns


class CourseControlsTest(unittest.TestCase):
    def test_lane_switch_stops_commands_and_is_consumed_once(self):
        for index in range(4):
            controller = KeyboardCommandController([0.5, 0.2, 0.3])
            controller.on_key(ord(str(index + 1)))
            np.testing.assert_array_equal(controller.get(), [0.0, 0.0, 0.0])
            self.assertEqual(controller.consume_reset_request(), (True, index))
            self.assertEqual(controller.consume_reset_request(), (False, None))

    def test_reset_keeps_current_lane_and_cancels_pending_selection(self):
        controller = KeyboardCommandController([0.5, 0.0, 0.0])
        controller.on_key(ord("2"))
        controller.on_key(ord("R"))
        self.assertEqual(controller.consume_reset_request(), (True, None))
        np.testing.assert_array_equal(controller.get(), [0.0, 0.0, 0.0])

    def test_unavailable_lane_and_non_character_keys_are_ignored(self):
        controller = KeyboardCommandController([0.5, 0.0, 0.0])
        for key in (ord("5"), ord("9"), 300, -1):
            controller.on_key(key)
        self.assertEqual(controller.consume_reset_request(), (False, None))
        np.testing.assert_allclose(controller.get(), [0.5, 0.0, 0.0])

    def test_keyboard_driving_and_exit(self):
        controller = KeyboardCommandController([0., 0., 0.])
        for key in "WAQ":
            controller.on_key(ord(key))
        np.testing.assert_allclose(controller.get(), [.1, .1, .1])
        for key in "SDE":
            controller.on_key(ord(key))
        np.testing.assert_allclose(controller.get(), [0, 0, 0], atol=1e-7)
        controller.on_key(ord("W"))
        controller.on_key(ord(" "))
        np.testing.assert_array_equal(controller.get(), [0., 0., 0.])
        self.assertFalse(controller.quit_requested.is_set())
        controller.on_key(256)
        self.assertTrue(controller.quit_requested.is_set())

    def test_four_spawns_come_from_the_scene_markers(self):
        scene = Path(__file__).resolve().parents[1] / "nezha/mjcf/scene.xml"
        model = mujoco.MjModel.from_xml_path(str(scene))
        spawns = _terrain_spawns(model, 0.6)
        self.assertEqual(tuple(spawns), TERRAIN_NAMES)
        for lane, spawn in spawns.items():
            marker = model.site("spawn_" + lane).pos
            np.testing.assert_allclose(spawn, marker + [0., 0., .6])
        np.testing.assert_allclose(spawns["stairs_30cm"], [0., -4., .6])


if __name__ == "__main__":
    unittest.main()
