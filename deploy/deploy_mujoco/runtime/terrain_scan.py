"""Sample the current MuJoCo collision terrain in the CTS height-scan convention."""

import numpy as np

from rsl_rl.modules.teacher_map_attention import height_grid_xy


class TerrainHeightScanner:
    def __init__(self, mujoco, model, height_offset):
        self.mujoco = mujoco
        self.model = model
        self.offset = height_offset
        self.grid = height_grid_xy()[0].numpy()
        world = (model.geom_bodyid == 0) & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
        ground_ids = np.flatnonzero(world)
        if not ground_ids.size:
            raise ValueError("A terrain student requires collision ground in the MuJoCo scene")
        self.groups = np.zeros(6, dtype=np.uint8)
        self.groups[model.geom_group[world]] = 1
        if self.groups[model.geom_group[~world]].any():
            raise ValueError("Ground collision geoms must have ray groups separate from robot and visual geoms")
        # Cast from above every static obstacle, including elevated platforms.
        self.ray_z = np.max(model.geom_pos[world, 2] + model.geom_rbound[world]) + 1.0
        self.lower = np.zeros(2)
        self.spacing = np.full(2, 0.1)
        self.samples = None
        self.grid_only = False
        self.isaac_translation = None
        fields = ground_ids[model.geom_type[world] == mujoco.mjtGeom.mjGEOM_HFIELD]
        grid_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, "terrain_scan_grid")
        if grid_id >= 0:
            self._load_course_grid(model.numeric(grid_id).data, ground_ids)
        elif fields.size:
            if len(fields) != 1 or not np.allclose(model.geom_quat[fields[0]], [1, 0, 0, 0]):
                raise ValueError("CTS terrain sampling requires a single axis-aligned heightfield")
            geom = fields[0]
            field = model.geom_dataid[geom]
            rows, cols = model.hfield_nrow[field], model.hfield_ncol[field]
            start = model.hfield_adr[field]
            self.samples = model.hfield_data[start:start + rows * cols].reshape(rows, cols)
            half_size = model.hfield_size[field, :2]
            self.lower = model.geom_pos[geom, :2] - half_size
            self.spacing = 2 * half_size / np.array([cols - 1, rows - 1])
            self.base_z = model.geom_pos[geom, 2]
            self.scale_z = model.hfield_size[field, 2]
            self.ray_z = max(self.ray_z, self.base_z + self.scale_z + 1.0)
            self.grid_only = len(ground_ids) == 1
        self.plane_z = None
        if (len(ground_ids) == 1 and model.geom_type[ground_ids[0]] == mujoco.mjtGeom.mjGEOM_PLANE
                and np.allclose(model.geom_quat[ground_ids[0]], [1, 0, 0, 0])):
            self.plane_z = model.geom_pos[ground_ids[0], 2]

    def _load_course_grid(self, spec, ground_ids):
        """Rasterize the fixed Isaac evaluation course's flat, grid-aligned terraces."""
        model, kinds = self.model, self.mujoco.mjtGeom
        if len(spec) != 4 or not np.isfinite(spec).all() or spec[2] <= 0 or spec[3] < 0:
            raise ValueError("terrain_scan_grid requires origin x, origin y, spacing and Isaac border size")
        origin = spec[:2]
        self.spacing = np.full(2, spec[2])
        border = spec[3]
        self.isaac_translation = origin + border
        # Scan in the original Isaac world frame before adding the border in float32.
        self.lower = np.full(2, -border)
        boxes = ground_ids[model.geom_type[ground_ids] == kinds.mjGEOM_BOX]
        floors = ground_ids[model.geom_type[ground_ids] == kinds.mjGEOM_PLANE]
        if (not len(boxes) or len(floors) != 1 or len(boxes) + 1 != len(ground_ids)
                or not np.allclose(model.geom_quat[ground_ids], [1., 0., 0., 0.])):
            raise ValueError("terrain_scan_grid requires axis-aligned course boxes on a horizontal plane")
        centers, sizes = model.geom_pos[boxes], model.geom_size[boxes]
        corners = np.stack((centers[:, :2] - sizes[:, :2], centers[:, :2] + sizes[:, :2]))
        indices = (corners - origin) / self.spacing
        low, high = np.rint(indices).astype(int)
        if np.any(low <= 0) or not np.allclose(indices, np.rint(indices), atol=1e-6, rtol=0):
            raise ValueError("Course boxes must align with terrain_scan_grid inside the bordered terrain")
        # Both endpoints of a top are high vertices in Isaac's raw height field.
        # Take the higher top at shared edges and retain flat ground outside the course.
        cols, rows = high.max(axis=0) + 3
        self.samples = np.full((rows, cols), model.geom_pos[floors[0], 2], dtype=np.float32)
        for (x0, y0), (x1, y1), top in zip(low, high, centers[:, 2] + sizes[:, 2]):
            patch = self.samples[y0:y1 + 1, x0:x1 + 1]
            np.maximum(patch, top, out=patch)
        self.grid_only = True
        self.base_z, self.scale_z = 0., 1.

    def scan(self, data, position, quat_wxyz):
        """Return x-fastest raw base-relative heights using Isaac's yaw-only quaternion and vertex minimum."""
        if self.plane_z is not None:
            return np.full(len(self.grid), position[2] - self.offset - self.plane_z, dtype=np.float32)
        w, z = np.asarray(quat_wxyz, dtype=np.float32)[[0, 3]]
        norm = max(np.sqrt(w * w + z * z), 1e-9)
        w, z = w / norm, z / norm
        # Follow Isaac's float32 quat_apply operation order even at cell boundaries.
        # t = 2 * cross(q.xyz, point), rotated = point + w * t + cross(q.xyz, t).
        t = np.stack((-z * self.grid[:, 1], z * self.grid[:, 0]), axis=1) * 2
        xy = self.grid + w * t + np.stack((-z * t[:, 1], z * t[:, 0]), axis=1)
        position_xy = np.asarray(position[:2])
        if self.isaac_translation is not None:
            position_xy = position_xy - self.isaac_translation
        xy += position_xy.astype(np.float32)
        index = np.floor((xy - self.lower.astype(np.float32)) / self.spacing.astype(np.float32)).astype(int)
        if self.samples is not None:
            index = np.clip(index, 0, np.array(self.samples.shape[::-1]) - 2)
        # Each Isaac scan point uses the lower of (x,y), (x+1,y) and (x,y+1).
        vertices = index[:, None] + np.array([[0, 0], [1, 0], [0, 1]])
        if self.grid_only:
            ground = self.base_z + self.scale_z * self.samples[vertices[..., 1], vertices[..., 0]]
        else:
            # Sample the collision geometry, including stair treads and platform tops.
            unique, inverse = np.unique(vertices.reshape(-1, 2), axis=0, return_inverse=True)
            heights = np.empty(len(unique))
            direction = np.array([0., 0., -1.])
            hit = np.empty(1, dtype=np.int32)
            for i, (x, y) in enumerate(unique * self.spacing + self.lower):
                distance = self.mujoco.mj_ray(self.model, data, np.array([x, y, self.ray_z]),
                                              direction, self.groups, True, -1, hit)
                if distance < 0:
                    if self.samples is None:
                        raise ValueError("Height scan extends beyond the MuJoCo collision ground")
                    col, row = unique[i]
                    heights[i] = self.base_z + self.scale_z * self.samples[row, col]
                else:
                    heights[i] = self.ray_z - distance
            ground = heights[inverse].reshape(len(self.grid), 3)
        return (position[2] - self.offset - ground.min(axis=1)).astype(np.float32)
