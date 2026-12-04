from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains import BoxRandomSpreadTerrainCfg
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput


def _quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


@dataclass(kw_only=True)
class RoughBoxRandomSpreadTerrainCfg(BoxRandomSpreadTerrainCfg):
    """Random boxes with mildly tilted top contact surfaces."""

    surface_pitch_range: tuple[float, float] = (-0.01, 0.01)
    ground_pitch_range: tuple[float, float] = (-0.002, 0.002)

    def function(
        self,
        difficulty: float,
        spec: mujoco.MjSpec,
        rng: np.random.Generator,
    ) -> TerrainOutput:
        output = super().function(difficulty, spec, rng)
        for terrain_geometry in output.geometries:
            geom = terrain_geometry.geom
            if geom is None:
                continue
            top_height = float(geom.pos[2] + geom.size[2])
            is_floor = np.isclose(geom.pos[2], -0.05) and np.isclose(geom.size[2], 0.05)
            if is_floor:
                pitch = rng.uniform(*sorted(self.ground_pitch_range))
            elif top_height > 1.0e-6:
                pitch = rng.uniform(*sorted(self.surface_pitch_range))
            else:
                continue
            pitch_quat = np.array([np.cos(0.5 * pitch), 0.0, np.sin(0.5 * pitch), 0.0])
            geom.quat = _quat_multiply(np.asarray(geom.quat, dtype=np.float64), pitch_quat)
        return output


@dataclass(kw_only=True)
class BoxPlatformStepTerrainCfg(SubTerrainCfg):
    """A raised platform ahead of the spawn that requires one step up and down."""

    step_height_range: tuple[float, float] = (0.05, 0.45)
    platform_length_range: tuple[float, float] = (0.4, 0.8)
    platform_start_offset_range: tuple[float, float] = (0.5, 1.2)
    surface_pitch_range: tuple[float, float] = (-0.01, 0.01)
    ground_pitch_range: tuple[float, float] = (-0.002, 0.002)
    border_width: float = 1.0
    terrain_thickness: float = 1.0

    def function(
        self,
        difficulty: float,
        spec: mujoco.MjSpec,
        rng: np.random.Generator,
    ) -> TerrainOutput:
        body = spec.body("terrain")
        step_height = self.step_height_range[0] + difficulty * (
            self.step_height_range[1] - self.step_height_range[0]
        )
        platform_length = rng.uniform(*sorted(self.platform_length_range))
        platform_start_offset = rng.uniform(*sorted(self.platform_start_offset_range))
        platform_pitch = rng.uniform(*sorted(self.surface_pitch_range))
        ground_pitch = rng.uniform(*sorted(self.ground_pitch_range))
        terrain_center = np.array([0.5 * self.size[0], 0.5 * self.size[1]], dtype=np.float64)
        platform_center_x = terrain_center[0] + platform_start_offset + 0.5 * platform_length

        ground = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.5 * self.size[0], 0.5 * self.size[1], 0.5 * self.terrain_thickness),
            pos=(terrain_center[0], terrain_center[1], -0.5 * self.terrain_thickness),
        )
        ground.quat = np.array([np.cos(0.5 * ground_pitch), 0.0, np.sin(0.5 * ground_pitch), 0.0])
        platform_width = self.size[1] - 2.0 * self.border_width
        platform = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.5 * platform_length, 0.5 * platform_width, 0.5 * step_height),
            pos=(platform_center_x, terrain_center[1], 0.5 * step_height),
        )
        platform.quat = np.array(
            [np.cos(0.5 * platform_pitch), 0.0, np.sin(0.5 * platform_pitch), 0.0]
        )
        geometries = [
            TerrainGeometry(geom=ground, color=(0.45, 0.45, 0.45, 1.0)),
            TerrainGeometry(geom=platform, color=(0.20, 0.45, 0.95, 1.0)),
        ]
        origin = np.array([terrain_center[0], terrain_center[1], 0.0], dtype=np.float64)
        return TerrainOutput(origin=origin, geometries=geometries)


@dataclass(kw_only=True)
class BoxSquareGapTerrainCfg(SubTerrainCfg):
    """Square gap terrain built from primitive MuJoCo boxes."""

    gap_distance_range: tuple[float, float] = (0.1, 0.5)
    gap_depth: tuple[float, float] = (0.2, 0.5)
    platform_width: float = 1.5
    border_width: float = 0.0
    terrain_thickness: float = 1.0
    gap_floor_thickness: float = 0.1

    def function(
        self,
        difficulty: float,
        spec: mujoco.MjSpec,
        rng: np.random.Generator,
    ) -> TerrainOutput:
        body = spec.body("terrain")
        geometries: list[TerrainGeometry] = []

        gap_distance = self.gap_distance_range[0] + difficulty * (
            self.gap_distance_range[1] - self.gap_distance_range[0]
        )
        gap_depth = rng.uniform(self.gap_depth[0], self.gap_depth[1])

        terrain_center = np.array([0.5 * self.size[0], 0.5 * self.size[1]], dtype=np.float64)
        half_platform = 0.5 * self.platform_width
        inner_min = terrain_center - half_platform
        inner_max = terrain_center + half_platform
        outer_min = np.maximum(self.border_width, inner_min - gap_distance)
        outer_max = np.minimum(np.array(self.size, dtype=np.float64) - self.border_width, inner_max + gap_distance)

        def add_box(
            x_min: float,
            x_max: float,
            y_min: float,
            y_max: float,
            top_z: float,
            thickness: float,
            color: tuple[float, float, float, float],
        ) -> None:
            if x_max <= x_min or y_max <= y_min or thickness <= 0.0:
                return
            geom = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(0.5 * (x_max - x_min), 0.5 * (y_max - y_min), 0.5 * thickness),
                pos=(0.5 * (x_min + x_max), 0.5 * (y_min + y_max), top_z - 0.5 * thickness),
            )
            geometries.append(TerrainGeometry(geom=geom, color=color))

        ground_color = (0.45, 0.45, 0.45, 1.0)
        gap_color = (0.20, 0.20, 0.22, 1.0)

        x0, y0 = 0.0, 0.0
        x1, y1 = float(self.size[0]), float(self.size[1])
        ox0, oy0 = float(outer_min[0]), float(outer_min[1])
        ox1, oy1 = float(outer_max[0]), float(outer_max[1])
        ix0, iy0 = float(inner_min[0]), float(inner_min[1])
        ix1, iy1 = float(inner_max[0]), float(inner_max[1])

        # Ground outside the square trench.
        add_box(x0, x1, oy1, y1, 0.0, self.terrain_thickness, ground_color)
        add_box(x0, x1, y0, oy0, 0.0, self.terrain_thickness, ground_color)
        add_box(x0, ox0, oy0, oy1, 0.0, self.terrain_thickness, ground_color)
        add_box(ox1, x1, oy0, oy1, 0.0, self.terrain_thickness, ground_color)

        # Central platform.
        add_box(ix0, ix1, iy0, iy1, 0.0, self.terrain_thickness, ground_color)

        # Lowered trench bottom.
        add_box(ox0, ox1, iy1, oy1, -gap_depth, self.gap_floor_thickness, gap_color)
        add_box(ox0, ox1, oy0, iy0, -gap_depth, self.gap_floor_thickness, gap_color)
        add_box(ox0, ix0, iy0, iy1, -gap_depth, self.gap_floor_thickness, gap_color)
        add_box(ix1, ox1, iy0, iy1, -gap_depth, self.gap_floor_thickness, gap_color)

        origin = np.array([terrain_center[0], terrain_center[1], 0.0], dtype=np.float64)
        return TerrainOutput(origin=origin, geometries=geometries)
