"""Cross-check the deployed student's scan against physical terrain and Isaac's sampling convention."""

from pathlib import Path
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np
import torch

from deploy.deploy_mujoco.runtime.terrain_scan import TerrainHeightScanner
from legged_gym.evaluation.patch_terrain import PatchEvaluationTerrain


class TerrainScanTest(unittest.TestCase):
    def test_heightfield_matches_the_isaac_three_vertex_minimum_on_a_tilted_robot(self):
        model = mujoco.MjModel.from_xml_string("""
            <mujoco>
              <asset><hfield name="land" nrow="31" ncol="41" size="2 1.5 1.8 0.1"/></asset>
              <worldbody><geom type="hfield" hfield="land" pos="1 2 -.7"/></worldbody>
            </mujoco>""")
        samples = np.random.default_rng(3).uniform(size=(31, 41)).astype(np.float32)
        model.hfield_data[:] = samples.flatten()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        sensor = TerrainHeightScanner(mujoco, model, .5)
        position = np.array([.971, 2.023, .83])
        quat = np.array([.6, -.3, .4, np.sqrt(.39)])
        yaw = 2 * np.arctan2(quat[3], quat[0])
        expected = []
        for y_body in np.arange(-5, 6) / 10:
            for x_body in np.arange(-8, 9) / 10:
                x = position[0] + np.cos(yaw) * x_body - np.sin(yaw) * y_body
                y = position[1] + np.sin(yaw) * x_body + np.cos(yaw) * y_body
                ix, iy = int((x + 1.) / .1), int((y - .5) / .1)
                height = -.7 + 1.8 * min(samples[iy, ix], samples[iy + 1, ix], samples[iy, ix + 1])
                expected.append(position[2] - .5 - height)
        np.testing.assert_allclose(sensor.scan(data, position, quat), expected, atol=1e-6)

    def test_scan_reads_the_actual_course_boxes_and_changes_when_robot_moves(self):
        path = Path(__file__).resolve().parents[1] / "nezha/mjcf/scene.xml"
        model = mujoco.MjModel.from_xml_path(str(path))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        sensor = TerrainHeightScanner(mujoco, model, .5)
        samples = {
            "stairs_25cm": ((1.17, .25), (1.47, .50), (4.65, 2.0)),
            "stairs_30cm": ((1.17, .30), (1.47, .60), (4.65, 2.4)),
            "platform_90cm": ((2.47, .90),),
            "platform_100cm": ((2.47, 1.),),
        }
        for lane, points in samples.items():
            y = model.site("spawn_" + lane).pos[1]
            for x, expected_surface in ((0., 0.), *points, (9., 0.)):
                base_z = expected_surface + .6
                scan = sensor.scan(data, [x, y, base_z], [1., 0., 0., 0.])
                self.assertEqual(scan.shape, (187,))
                self.assertAlmostEqual(float(scan[5 * 17 + 8]), base_z - .5 - expected_surface, places=6)

    def test_course_scans_match_isaac_raw_vertices_at_stair_and_platform_edges(self):
        scene = Path(__file__).resolve().parents[1] / "nezha/mjcf/scene.xml"
        model = mujoco.MjModel.from_xml_path(str(scene))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        sensor = TerrainHeightScanner(mujoco, model, .5)
        names = ["stairs_convex_25cm", "stairs_convex_30cm", "platform_90cm", "platform_100cm"]
        terrain = PatchEvaluationTerrain(SimpleNamespace(mesh_type="heightfield", type_names=names), 1)
        raw = torch.from_numpy(terrain.heightsamples)
        offsets = torch.tensor([[i / 10, j / 10] for j in range(-5, 6) for i in range(-8, 9)])
        spawns = terrain.sample_spawns(np.arange(4), np.random.default_rng(0))["ground_positions"]
        for i, name in enumerate(names):
            mj_name = name.replace("stairs_convex", "stairs")
            mj_spawn = model.site("spawn_" + mj_name).pos
            for distance in (1.05, 1.069, 2.15, 4.65, 7.15, 8.25):
                # Include points on both the approach axis and the side/corner of each obstacle.
                for lateral in (0., 2.5, 3.6):
                    delta = np.array([distance, lateral])
                    isaac_xy = torch.tensor(spawns[i, :2] + delta, dtype=torch.float32)
                    px, py = ((offsets + isaac_xy + terrain.cfg.border_size)
                              / terrain.horizontal_scale).long().T
                    ground = torch.minimum(raw[px, py], torch.minimum(raw[px + 1, py], raw[px, py + 1]))
                    expected = .125 - terrain.vertical_scale * ground
                    position = [*(mj_spawn[:2] + delta), .625]
                    with self.subTest(terrain=name, distance=distance, lateral=lateral):
                        np.testing.assert_allclose(sensor.scan(data, position, [1., 0., 0., 0.]),
                                                   expected, atol=1e-6)
