"""Dog27 recovery courses and collision-aware Nezha releases, independent of Gym."""
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.evaluation.geometry import _axis_rotation, _origin, _vector


# Three static difficulty rows, sampled without promotion/demotion.
SLOPES = np.deg2rad([8., 14., 20.])
RISE, TREAD = .10, .50


class RecoveryTerrain:
    """Exact vertical risers and inclined slabs, with a separate scan raster."""

    def __init__(self, cfg, num_robots):
        self.cfg, self.num_robots, self.type = cfg, num_robots, cfg.mesh_type
        self.env_length, self.env_width = cfg.terrain_length, cfg.terrain_width
        self.column_types = ("flat", "stairs", "slope")
        if (self.type, cfg.num_rows, cfg.num_cols, self.env_length, self.env_width) != (
                "trimesh", 3, 3, 8., 8.):
            raise ValueError("Recovery requires a 3 x 3 trimesh of 8 m square tiles")

        cfg.num_sub_terrains = cfg.num_rows * cfg.num_cols
        self.env_origins = np.zeros((3, 3, 3))
        self.env_origins[:, :, 0] = np.array([4., 12., 20.])[:, None]
        self.env_origins[:, :, 1] = [4., 12., 20.]
        # Middle stair edge uses the lower tread as the episode's z reference.
        self.env_origins[:, 1, 2] = 2 * RISE
        self.env_origins[:, 2, 2] = 3 * np.sin(SLOPES) + .10

        border = cfg.border_size
        side = 24. + 2 * border
        self.tot_rows = self.tot_cols = round(side / cfg.horizontal_scale) + 1
        grid = np.arange(self.tot_rows) * cfg.horizontal_scale - border
        height = np.zeros((self.tot_rows, self.tot_cols))
        # One continuous ground plane under all nine tiles, including the border.
        vertices = [(0., 0., 0.), (side, 0., 0.), (side, side, 0.), (0., side, 0.)]
        triangles = [(0, 1, 2), (0, 2, 3)]

        def slab(origin, half_length, half_height, angle=0.):
            """Extrude a pitched rectangle along Y and rasterize its upper faces."""
            cx, cy, cz = origin
            cosine, sine = math.cos(angle), math.sin(angle)
            profile = np.array([[-half_length, half_height], [half_length, half_height],
                                [half_length, -half_height], [-half_length, -half_height]])
            profile = profile @ np.array([[cosine, sine], [-sine, cosine]]) + [cx, cz]
            start = len(vertices)
            for y in (cy - 3., cy + 3.):
                vertices.extend((x + border, y + border, z) for x, z in profile)
            faces = [(3, 2, 1, 0), (4, 5, 6, 7)]
            for i in range(4):
                j = (i + 1) % 4
                faces.append((i, j, j + 4, i + 4))
                x0, z0 = profile[i]
                x1, z1 = profile[j]
                if x1 > x0:
                    xs = (grid >= x0) & (grid < x1)
                    patch = np.ix_(xs, np.abs(grid - cy) <= 3.)
                    z = z0 + (grid[xs] - x0) * (z1 - z0) / (x1 - x0)
                    height[patch] = np.maximum(height[patch], z[:, None])
            for a, b, c, d in faces:
                triangles.extend(((start + a, start + b, start + c), (start + a, start + c, start + d)))

        for row, angle in enumerate(SLOPES):
            x, y, _ = self.env_origins[row, 1]
            for step in range(4):
                half_h = (step + 1) * RISE / 2
                slab((x + (step - 1.5) * TREAD, y, half_h), TREAD / 2, half_h)
            x, y, z = self.env_origins[row, 2]
            slab((x, y, z - .10 / math.cos(angle)), 3., .10, angle)

        self.vertices = np.asarray(vertices, dtype=np.float32)
        self.triangles = np.asarray(triangles, dtype=np.uint32)
        self.height_field_raw = self.heightsamples = np.rint(height / cfg.vertical_scale).astype(np.int16)


def _collision_shapes(asset, angles):
    """Forward kinematics once at the configured reset pose, including fixed links."""
    robot = ET.parse(str(asset)).getroot()
    incoming = {joint.find("child").get("link"): joint for joint in robot.findall("joint")}
    poses = {}

    def pose(name):
        if name not in incoming:
            return np.eye(4)
        if name not in poses:
            joint = incoming[name]
            transform = pose(joint.find("parent").get("link")) @ _origin(joint.find("origin"))
            if joint.get("type") != "fixed":
                if joint.get("type") not in ("continuous", "revolute"):
                    raise ValueError("Unsupported recovery joint: " + joint.get("name"))
                axis = _vector(joint.find("axis"), "xyz", "1 0 0")
                transform[:3, :3] = transform[:3, :3] @ _axis_rotation(axis, angles[joint.get("name")])
            poses[name] = transform
        return poses[name]

    for link in robot.findall("link"):
        for collision in link.findall("collision"):
            transform = pose(link.get("name")) @ _origin(collision.find("origin"))
            box = collision.find("geometry/box")
            cylinder = collision.find("geometry/cylinder")
            if box is not None:
                half, radius = _vector(box, "size") / 2, 0.
            elif cylinder is not None:
                half = [0., 0., float(cylinder.get("length")) / 2]
                radius = float(cylinder.get("radius"))
            else:
                raise ValueError("Unsupported recovery collision: " + link.get("name"))
            yield transform[:3, 3], transform[:3, :3], half, radius


class RecoverySpawn:
    """Batched Gym (xyz, xyzw) releases for the Nezha standing joint pose."""

    def __init__(self, cfg=None, device="cpu"):
        settings = getattr(cfg, "recovery", None)
        self.xy = getattr(settings, "spawn_xy_range", .16)
        self.clearance = getattr(settings, "spawn_clearance_range", (.03, .08))
        if not (0 <= self.xy <= 1. and 0 <= self.clearance[0] <= self.clearance[1]):
            raise ValueError("Invalid recovery release range")
        # Standalone MuJoCo playback has no training environment configuration.
        default_asset = "{LEGGED_GYM_ROOT_DIR}/resources/robots/urdf2.1/urdf/nezha3_description.urdf"
        asset = getattr(getattr(cfg, "asset", None), "file", default_asset)
        path = Path(str(asset).format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR))
        default_angles = {f"{leg}_{joint}_joint": value for leg in ("FL", "FR", "RL", "RR")
                          for joint, value in zip(("hip", "thigh", "calf", "foot"), (0., .8, -1.6, 0.))}
        angles = getattr(getattr(cfg, "init_state", None), "default_joint_angles", default_angles)
        self.centers, self.axes, self.half, self.radius = (
            torch.as_tensor(np.asarray(values), device=device, dtype=torch.float32)
            for values in zip(*_collision_shapes(path, angles))
        )
        self.grades = torch.as_tensor(np.tan(SLOPES), device=device, dtype=torch.float32)

    @staticmethod
    def _attitude(samples, pose):
        if pose != "random":
            rolls = {"left": -math.pi / 2, "right": math.pi / 2, "back": math.pi, "prone": 0.}
            if pose not in rolls:
                raise ValueError(f"Unknown recovery release posture: {pose}")
            half = rolls[pose] / 2
            return samples.new_tensor([math.sin(half), 0., 0., math.cos(half)]).expand(len(samples), -1)
        direction, heading, u, mixture = samples.unbind(1)
        # 7% nearly upright, 15% inverted, 78% uniform in cos(tilt) from 60 to 165 degrees.
        tilt = (.5 + u * (math.cos(math.radians(165)) - .5)).acos()
        tilt = torch.where(mixture < .22, (165. + 15. * u) * math.pi / 180., tilt)
        tilt = torch.where(mixture < .07, u * math.radians(10.), tilt)
        # xyzw for yaw * rotation about a uniformly sampled horizontal axis.
        half_yaw = (heading - .5) * math.pi
        axis = direction * (2 * math.pi) + half_yaw
        s, c = (tilt * .5).sin(), (tilt * .5).cos()
        return torch.stack((s * axis.cos(), s * axis.sin(), c * half_yaw.sin(), c * half_yaw.cos()), 1)

    def _support(self, directions):
        """Maximum dot product per collision shape in the root frame."""
        local = torch.einsum("...i,kij->...kj", directions, self.axes)
        # Box half-extents, or cylinder axial half-length plus the disk projection.
        extents = (local.abs() * self.half).sum(-1) + self.radius * local[..., :2].norm(dim=-1)
        return directions @ self.centers.T + extents

    def sample(self, origins, levels, types, pose="random", generator=None):
        samples = origins.new_empty((len(origins), 7)).uniform_(generator=generator)
        xy = (samples[:, :2] * 2 - 1) * self.xy
        quat = self._attitude(samples[:, 2:6], pose)
        x, y, z, w = quat.unbind(1)
        # World +X and -Z expressed in the root frame.
        ahead = torch.stack((1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)), 1)
        down = torch.stack((2*(y*w - x*z), -2*(y*z + x*w), 2*(x*x + y*y) - 1), 1)
        grade = self.grades[levels].masked_fill(types != 2, 0.)
        directions = torch.stack((down + grade[:, None] * ahead, ahead, down + .25 * ahead, down + ahead))
        height, x_bound, shallow, diagonal = self._support(directions).unbind()
        height = height + (grade * xy[:, 0])[:, None]
        # Stairs ascend along +X. Bound each primitive by its highest overlapping
        # tread and its lowest point.
        max_x = x_bound + xy[:, :1]
        tread = (max_x / TREAD).floor().add(1).clamp(-2, 2)
        # A tilted part can reach over an edge while its lowest point is still
        # above the previous tread. Tighten the bound with two support planes.
        # For x >= edge and k >= 0, -z <= max_shape(k*x - z) - k*edge.
        edge = (tread - 1) * TREAD - xy[:, :1]
        upper = torch.minimum(height, torch.minimum(shallow - .25 * edge, diagonal - edge))
        lower = height + (tread - 1).clamp_min(-2) * RISE
        height = torch.where((types == 1)[:, None], torch.maximum(lower, upper + tread * RISE), height)
        low, high = self.clearance
        dz = height.amax(1) + low + samples[:, 6] * (high - low)
        return torch.cat((origins[:, :2] + xy, origins[:, 2:3] + dz[:, None], quat), 1)
