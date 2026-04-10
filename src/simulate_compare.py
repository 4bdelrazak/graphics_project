from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    from paper_method import simulate_spline_cloth as simulate_paper_method
except ModuleNotFoundError:
    from src.paper_method import simulate_spline_cloth as simulate_paper_method


CLAIM = (
    "A smooth spline/NURBS-style cloth representation produces "
    "cleaner drape and fewer mesh artefacts than a coarse traditional mass-spring cloth "
    "under the same loading, while staying tied to the same gravity, wind, and contact setup."
)

MASS_GRID = (12, 18)
TOTAL_CLOTH_MASS = 3.2
GRAVITY = np.array([0.0, 0.0, -8.8], dtype=np.float64)
COLLISION_MARGIN = 0.055
COLLISION_PROJECTION_PASSES = 7


@dataclass
class SceneConfig:
    name: str
    seconds: int
    fps: int
    pins: dict[str, Any]
    colliders: list[dict[str, Any]]
    wind_profile: dict[str, Any]
    initial_pose: dict[str, Any]
    camera_preset: str
    purpose: str
    description: str


@dataclass
class SimulationResult:
    solver: str
    frames: np.ndarray
    rest_positions: np.ndarray
    dof_count: int
    solver_note: str


def create_scenarios(mode: str) -> list[SceneConfig]:
    base_seconds = 30 if mode == "final" else 6
    fps = 12
    return [
        SceneConfig(
            name="wind_flag",
            seconds=base_seconds,
            fps=fps,
            pins={"edge": "left"},
            colliders=[],
            wind_profile={"kind": "flag"},
            initial_pose={"orientation": "vertical", "origin": (-0.9, 0.0, 0.2), "width": 1.8, "height": 1.4},
            camera_preset="front_wide",
            purpose="Shows the clearest difference in billow smoothness and faceting under repeated wind.",
            description="Left edge pinned cloth under oscillating wind gusts.",
        ),
        SceneConfig(
            name="sphere_drape",
            seconds=base_seconds,
            fps=fps,
            pins={"edge": "none"},
            colliders=[
                {"type": "sphere", "center": [0.0, 0.0, 0.42], "radius": 0.36},
                {"type": "plane", "normal": [0.0, 0.0, 1.0], "offset": 0.0},
            ],
            wind_profile={"kind": "drape_settle"},
            initial_pose={"orientation": "horizontal", "origin": (-0.9, -0.7, 0.98), "width": 1.8, "height": 1.4},
            camera_preset="front_wide",
            purpose="Highlights how each solver drapes over curved contact.",
            description="A loose cloth falls farther onto a sphere with a gentler settling breeze.",
        ),
        SceneConfig(
            name="box_drape",
            seconds=base_seconds,
            fps=fps,
            pins={"edge": "none"},
            colliders=[
                {"type": "box", "center": [0.0, 0.0, 0.32], "half_extents": [0.34, 0.28, 0.22]},
                {"type": "plane", "normal": [0.0, 0.0, 1.0], "offset": 0.0},
            ],
            wind_profile={"kind": "drape_box"},
            initial_pose={"orientation": "horizontal", "origin": (-0.9, -0.7, 1.14), "width": 1.8, "height": 1.4},
            camera_preset="front_wide",
            purpose="Shows angular folding around sharper support geometry.",
            description="The cloth settles over a box and floor with small shifting gusts.",
        ),
        SceneConfig(
            name="cylinder_wrap",
            seconds=36 if mode == "final" else 8,
            fps=fps,
            pins={"edge": "top"},
            colliders=[
                {"type": "cylinder", "center": [0.15, 0.38], "radius": 0.28, "z_min": 0.12, "z_max": 1.75},
                {"type": "plane", "normal": [0.0, 0.0, 1.0], "offset": 0.0},
            ],
            wind_profile={"kind": "wrap"},
            initial_pose={"orientation": "vertical", "origin": (-0.78, 0.0, 0.18), "width": 1.8, "height": 1.45},
            camera_preset="angled",
            purpose="Shows smooth wrapping and continuity while the wind pushes the sheet around a cylinder.",
            description="Top edge pinned cloth pushed into a cylindrical obstacle by steady side wind.",
        ),
        SceneConfig(
            name="curtain_sway",
            seconds=base_seconds,
            fps=fps,
            pins={"edge": "top"},
            colliders=[{"type": "plane", "normal": [0.0, 0.0, 1.0], "offset": 0.0}],
            wind_profile={"kind": "curtain"},
            initial_pose={"orientation": "vertical", "origin": (-0.82, 0.0, 0.16), "width": 1.64, "height": 1.55},
            camera_preset="front_wide",
            purpose="Shows how the two methods react when a hanging sheet catches alternating gusts.",
            description="A curtain-like sheet swings under gravity and rhythmic cross-winds.",
        ),
        SceneConfig(
            name="twin_sphere_bridge",
            seconds=base_seconds,
            fps=fps,
            pins={"edge": "none"},
            colliders=[
                {"type": "sphere", "center": [-0.28, 0.0, 0.38], "radius": 0.28},
                {"type": "sphere", "center": [0.28, 0.0, 0.38], "radius": 0.28},
                {"type": "plane", "normal": [0.0, 0.0, 1.0], "offset": 0.0},
            ],
            wind_profile={"kind": "bridge"},
            initial_pose={"orientation": "horizontal", "origin": (-0.98, -0.72, 0.94), "width": 1.96, "height": 1.42},
            camera_preset="front_wide",
            purpose="Highlights whether a smooth sheet can bridge and settle across two separated supports.",
            description="The cloth falls across twin spherical supports with a shallow diagonal breeze.",
        ),
        SceneConfig(
            name="box_slide",
            seconds=base_seconds,
            fps=fps,
            pins={"edge": "none"},
            colliders=[
                {
                    "type": "box",
                    "center": [-0.06, 0.0, 0.34],
                    "half_extents": [0.30, 0.26, 0.24],
                    "motion": {
                        "kind": "sine_translate",
                        "axis": [0.55, 0.0, 0.0],
                        "amplitude": 0.24,
                        "frequency": 0.18,
                        "phase": -0.45,
                        "start": 0.18,
                        "end": 0.92,
                    },
                },
                {"type": "plane", "normal": [0.0, 0.0, 1.0], "offset": 0.0},
            ],
            wind_profile={"kind": "slide"},
            initial_pose={"orientation": "horizontal", "origin": (-1.0, -0.68, 1.02), "width": 1.86, "height": 1.36},
            camera_preset="angled",
            purpose="Shows how the cloth slips off a box corner and transitions onto the floor.",
            description="An off-center drop causes the cloth to catch, slide, and react as the box translates underneath it.",
        ),
        SceneConfig(
            name="double_cylinder_channel",
            seconds=base_seconds,
            fps=fps,
            pins={"edge": "top"},
            colliders=[
                {"type": "cylinder", "center": [-0.22, 0.30], "radius": 0.20, "z_min": 0.10, "z_max": 1.68},
                {"type": "cylinder", "center": [0.24, 0.48], "radius": 0.20, "z_min": 0.10, "z_max": 1.68},
                {"type": "plane", "normal": [0.0, 0.0, 1.0], "offset": 0.0},
            ],
            wind_profile={"kind": "channel"},
            initial_pose={"orientation": "vertical", "origin": (-0.84, 0.0, 0.18), "width": 1.78, "height": 1.48},
            camera_preset="angled",
            purpose="Shows the surface threading through a tighter obstacle field under sustained wind.",
            description="A pinned sheet is pushed between two cylinders, creating a tighter wrap-and-channel motion.",
        ),
    ]


def metrics_to_jsonable(payload: dict[str, Any]) -> dict[str, Any]:
    def convert(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        if isinstance(value, dict):
            return {key: convert(inner) for key, inner in value.items()}
        if isinstance(value, list):
            return [convert(item) for item in value]
        return value

    return convert(payload)


def export_summary_csv(path: Path, metrics: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scenario", "solver", "dof_count", "mean_normal_angle_variance", "max_displacement"])
        for metric in metrics:
            for solver_key in ("mass_spring", "paper_spline"):
                solver = metric[solver_key]
                writer.writerow(
                    [
                        metric["name"],
                        solver["label"],
                        solver["dof_count"],
                        f"{solver['normal_angle_variance_mean']:.6f}",
                        f"{solver['max_displacement']:.6f}",
                    ]
                )


def save_bundle(path: Path, scene: SceneConfig, mass_result: SimulationResult, spline_result: SimulationResult, metrics: dict[str, Any]) -> None:
    np.savez_compressed(
        path,
        mass_frames=mass_result.frames.astype(np.float32),
        spline_frames=spline_result.frames.astype(np.float32),
        mass_rest=mass_result.rest_positions.astype(np.float32),
        spline_rest=spline_result.rest_positions.astype(np.float32),
        scene_json=json.dumps(asdict(scene)),
        metrics_json=json.dumps(metrics_to_jsonable(metrics)),
        mass_solver_note=mass_result.solver_note,
        spline_solver_note=spline_result.solver_note,
    )


def build_grid(initial_pose: dict[str, Any], shape: tuple[int, int]) -> np.ndarray:
    rows, cols = shape
    width = float(initial_pose["width"])
    height = float(initial_pose["height"])
    ox, oy, oz = initial_pose["origin"]

    if initial_pose["orientation"] == "vertical":
        xs = np.linspace(ox, ox + width, cols)
        zs = np.linspace(oz, oz + height, rows)
        grid = np.zeros((rows, cols, 3), dtype=np.float64)
        grid[..., 0] = xs[None, :]
        grid[..., 1] = oy
        grid[..., 2] = zs[:, None]
    else:
        xs = np.linspace(ox, ox + width, cols)
        ys = np.linspace(oy, oy + height, rows)
        grid = np.zeros((rows, cols, 3), dtype=np.float64)
        grid[..., 0] = xs[None, :]
        grid[..., 1] = ys[:, None]
        grid[..., 2] = oz

    # A tiny initial ripple breaks perfect symmetry and makes the results read better.
    grid[..., 1] += 0.03 * np.sin(np.linspace(0.0, np.pi, cols))[None, :]
    return grid


def pin_mask(shape: tuple[int, int], pin_spec: dict[str, Any]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    edge = pin_spec.get("edge", "none")
    if edge == "left":
        mask[:, 0] = True
    elif edge == "right":
        mask[:, -1] = True
    elif edge == "top":
        mask[-1, :] = True
    elif edge == "bottom":
        mask[0, :] = True
    return mask


def build_springs(rest_positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows, cols, _ = rest_positions.shape
    indices = np.arange(rows * cols).reshape(rows, cols)
    pairs: list[tuple[int, int, float]] = []

    def push(i0: int, j0: int, i1: int, j1: int, stiffness: float) -> None:
        pairs.append((indices[i0, j0], indices[i1, j1], stiffness))

    for i in range(rows):
        for j in range(cols):
            if j + 1 < cols:
                push(i, j, i, j + 1, 110.0)
            if i + 1 < rows:
                push(i, j, i + 1, j, 110.0)
            if i + 1 < rows and j + 1 < cols:
                push(i, j, i + 1, j + 1, 72.0)
            if i + 1 < rows and j - 1 >= 0:
                push(i, j, i + 1, j - 1, 72.0)
            if j + 2 < cols:
                push(i, j, i, j + 2, 34.0)
            if i + 2 < rows:
                push(i, j, i + 2, j, 34.0)

    flat = rest_positions.reshape(-1, 3)
    idx_a = np.array([pair[0] for pair in pairs], dtype=np.int32)
    idx_b = np.array([pair[1] for pair in pairs], dtype=np.int32)
    stiffness = np.array([pair[2] for pair in pairs], dtype=np.float64)
    rest_lengths = np.linalg.norm(flat[idx_b] - flat[idx_a], axis=1)
    return idx_a, idx_b, rest_lengths, stiffness


def spring_forces(positions: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray, rest_lengths: np.ndarray, stiffness: np.ndarray) -> np.ndarray:
    flat = positions.reshape(-1, 3)
    delta = flat[idx_b] - flat[idx_a]
    dist = np.linalg.norm(delta, axis=1) + 1e-8
    direction = delta / dist[:, None]
    magnitude = stiffness * (dist - rest_lengths)
    pair_force = magnitude[:, None] * direction
    forces = np.zeros_like(flat)
    np.add.at(forces, idx_a, pair_force)
    np.add.at(forces, idx_b, -pair_force)
    return forces.reshape(positions.shape)


def pressure_forces(grid: np.ndarray, wind: np.ndarray) -> np.ndarray:
    rows, cols, _ = grid.shape
    forces = np.zeros_like(grid)
    wind_norm = np.linalg.norm(wind)
    if wind_norm < 1e-8:
        return forces

    def accumulate(a: tuple[slice, slice], b: tuple[slice, slice], c: tuple[slice, slice]) -> None:
        pa = grid[a]
        pb = grid[b]
        pc = grid[c]
        normals = np.cross(pb - pa, pc - pa)
        norms = np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-8
        unit = normals / norms
        area = 0.5 * norms[..., 0]
        pressure = np.clip(np.einsum("...i,i->...", unit, wind), -3.4, 3.4)
        triangle_force = (pressure * area * 1.15)[..., None] * unit
        forces[a] += triangle_force / 3.0
        forces[b] += triangle_force / 3.0
        forces[c] += triangle_force / 3.0

    accumulate((slice(0, rows - 1), slice(0, cols - 1)), (slice(0, rows - 1), slice(1, cols)), (slice(1, rows), slice(0, cols - 1)))
    accumulate((slice(1, rows), slice(1, cols)), (slice(1, rows), slice(0, cols - 1)), (slice(0, rows - 1), slice(1, cols)))
    return forces


def clamp_vectors(vectors: np.ndarray, max_norm: float) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True) + 1e-8
    scale = np.minimum(1.0, max_norm / norms)
    return vectors * scale


def wind_vector(scene: SceneConfig, t: float) -> np.ndarray:
    kind = scene.wind_profile["kind"]
    if kind == "flag":
        return np.array([0.52 + 0.34 * np.sin(1.48 * t), 5.65 + 1.92 * np.sin(0.82 * t), 0.38 * np.cos(1.22 * t)])
    if kind == "drape_soft":
        return np.array([0.28 * np.sin(0.62 * t), 1.18 + 0.42 * np.sin(0.88 * t), 0.08 * np.cos(0.78 * t)])
    if kind == "drape_settle":
        return np.array([0.12 * np.sin(0.42 * t), 0.82 + 0.18 * np.sin(0.36 * t), 0.04 * np.cos(0.58 * t)])
    if kind == "drape_box":
        return np.array([0.42 * np.sin(0.72 * t), 1.42 + 0.48 * np.cos(0.78 * t), 0.10 * np.sin(1.05 * t)])
    if kind == "wrap":
        return np.array([0.34 * np.cos(0.58 * t), 4.12 + 0.96 * np.sin(0.42 * t), 0.24 * np.sin(0.88 * t)])
    if kind == "curtain":
        return np.array([0.48 * np.sin(0.44 * t), 2.62 + 0.66 * np.sin(0.84 * t), 0.14 * np.cos(0.70 * t)])
    if kind == "bridge":
        return np.array([0.22 * np.sin(0.52 * t), 0.92 + 0.22 * np.cos(0.60 * t), 0.05 * np.sin(0.76 * t)])
    if kind == "slide":
        return np.array([0.36 * np.cos(0.54 * t), 1.34 + 0.44 * np.sin(0.74 * t), 0.08 * np.sin(0.96 * t)])
    if kind == "channel":
        return np.array([0.18 * np.cos(0.60 * t), 3.08 + 0.92 * np.sin(0.42 * t), 0.20 * np.sin(1.02 * t)])
    return np.zeros(3)


def animated_collider(collider: dict[str, Any], t: float, duration: float) -> tuple[dict[str, Any], np.ndarray]:
    state = dict(collider)
    motion = collider.get("motion")
    velocity = np.zeros(3, dtype=np.float64)
    if not motion or motion.get("kind") != "sine_translate":
        return state, velocity

    axis = np.array(motion.get("axis", [0.0, 0.0, 0.0]), dtype=np.float64)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-8:
        return state, velocity
    axis /= axis_norm

    amplitude = float(motion.get("amplitude", 0.0))
    frequency = float(motion.get("frequency", 0.0))
    phase = float(motion.get("phase", 0.0))
    start = float(motion.get("start", 0.0))
    end = float(motion.get("end", 1.0))
    progress = 0.0 if duration <= 1e-8 else np.clip(t / duration, 0.0, 1.0)
    if progress < start or progress > end:
        return state, velocity

    local = (progress - start) / max(end - start, 1e-8)
    envelope = np.sin(np.pi * local)
    envelope_rate = np.cos(np.pi * local) * (np.pi / max(duration * (end - start), 1e-8))
    angle = 2.0 * np.pi * frequency * t + phase
    offset = amplitude * np.sin(angle) * envelope
    speed = amplitude * (2.0 * np.pi * frequency * np.cos(angle) * envelope + np.sin(angle) * envelope_rate)

    if "center" in state:
        center = np.array(state["center"], dtype=np.float64)
        state["center"] = (center + axis * offset).tolist()
    velocity = axis * speed
    return state, velocity


def penalty_forces(points: np.ndarray, velocities: np.ndarray, colliders: list[dict[str, Any]], t: float, duration: float) -> np.ndarray:
    forces = np.zeros_like(points)
    flat_points = points.reshape(-1, 3)
    flat_vel = velocities.reshape(-1, 3)
    flat_forces = forces.reshape(-1, 3)

    for collider in colliders:
        collider, collider_velocity = animated_collider(collider, t, duration)
        kind = collider["type"]
        if kind == "plane":
            normal = np.array(collider["normal"], dtype=np.float64)
            normal /= np.linalg.norm(normal)
            offset = float(collider["offset"])
            signed = flat_points @ normal - offset
            mask = signed < COLLISION_MARGIN
            if np.any(mask):
                depth = COLLISION_MARGIN - signed[mask]
                vn = (flat_vel[mask] - collider_velocity) @ normal
                flat_forces[mask] += (205.0 * depth - 5.0 * np.minimum(vn, 0.0))[:, None] * normal
        elif kind == "sphere":
            center = np.array(collider["center"], dtype=np.float64)
            radius = float(collider["radius"]) + COLLISION_MARGIN
            delta = flat_points - center
            dist = np.linalg.norm(delta, axis=1) + 1e-8
            depth = radius - dist
            mask = depth > 0.0
            if np.any(mask):
                normal = delta[mask] / dist[mask, None]
                vn = np.sum((flat_vel[mask] - collider_velocity) * normal, axis=1)
                flat_forces[mask] += (255.0 * depth[mask] - 6.5 * np.minimum(vn, 0.0))[:, None] * normal
        elif kind == "box":
            center = np.array(collider["center"], dtype=np.float64)
            half_extents = np.array(collider["half_extents"], dtype=np.float64) + COLLISION_MARGIN
            local = flat_points - center
            inside = np.all(np.abs(local) < half_extents, axis=1)
            if np.any(inside):
                distances = half_extents - np.abs(local[inside])
                axis = np.argmin(distances, axis=1)
                normal = np.zeros((inside.sum(), 3), dtype=np.float64)
                signs = np.where(local[inside, axis] >= 0.0, 1.0, -1.0)
                normal[np.arange(inside.sum()), axis] = signs
                vn = np.sum((flat_vel[inside] - collider_velocity) * normal, axis=1)
                depth = distances[np.arange(inside.sum()), axis]
                flat_forces[inside] += (280.0 * depth - 6.5 * np.minimum(vn, 0.0))[:, None] * normal
        elif kind == "cylinder":
            cx, cy = collider["center"]
            radius = float(collider["radius"]) + COLLISION_MARGIN
            z_min = float(collider["z_min"])
            z_max = float(collider["z_max"])
            radial = flat_points[:, :2] - np.array([cx, cy], dtype=np.float64)
            dist = np.linalg.norm(radial, axis=1) + 1e-8
            depth = radius - dist
            mask = (depth > 0.0) & (flat_points[:, 2] > z_min) & (flat_points[:, 2] < z_max)
            if np.any(mask):
                normal_xy = radial[mask] / dist[mask, None]
                normal = np.zeros((mask.sum(), 3), dtype=np.float64)
                normal[:, :2] = normal_xy
                vn = np.sum((flat_vel[mask] - collider_velocity) * normal, axis=1)
                flat_forces[mask] += (255.0 * depth[mask] - 6.5 * np.minimum(vn, 0.0))[:, None] * normal
    return forces


def project_collisions(points: np.ndarray, velocities: np.ndarray, colliders: list[dict[str, Any]], t: float, duration: float) -> None:
    flat_points = points.reshape(-1, 3)
    flat_vel = velocities.reshape(-1, 3)

    for collider in colliders:
        collider, collider_velocity = animated_collider(collider, t, duration)
        kind = collider["type"]
        if kind == "plane":
            normal = np.array(collider["normal"], dtype=np.float64)
            normal /= np.linalg.norm(normal)
            offset = float(collider["offset"])
            signed = flat_points @ normal - offset
            mask = signed < COLLISION_MARGIN
            if np.any(mask):
                flat_points[mask] += (COLLISION_MARGIN - signed[mask])[:, None] * normal
                idx = np.where(mask)[0]
                vn = (flat_vel[idx] - collider_velocity) @ normal
                incoming = vn < 0.0
                flat_vel[idx[incoming]] -= vn[incoming][:, None] * normal
                flat_vel[idx[incoming]] += 0.28 * collider_velocity
        elif kind == "sphere":
            center = np.array(collider["center"], dtype=np.float64)
            radius = float(collider["radius"]) + COLLISION_MARGIN
            delta = flat_points - center
            dist = np.linalg.norm(delta, axis=1) + 1e-8
            mask = dist < radius
            if np.any(mask):
                normal = delta[mask] / dist[mask, None]
                flat_points[mask] = center + normal * radius
                idx = np.where(mask)[0]
                vn = np.sum((flat_vel[idx] - collider_velocity) * normal, axis=1)
                hit = vn < 0.0
                flat_vel[idx[hit]] -= vn[hit][:, None] * normal[hit]
                flat_vel[idx[hit]] += 0.28 * collider_velocity
        elif kind == "box":
            center = np.array(collider["center"], dtype=np.float64)
            half_extents = np.array(collider["half_extents"], dtype=np.float64) + COLLISION_MARGIN
            local = flat_points - center
            inside = np.all(np.abs(local) < half_extents, axis=1)
            if np.any(inside):
                distances = half_extents - np.abs(local[inside])
                axis = np.argmin(distances, axis=1)
                signs = np.where(local[inside, axis] >= 0.0, 1.0, -1.0)
                for idx, ax, sign in zip(np.where(inside)[0], axis, signs):
                    flat_points[idx, ax] = center[ax] + sign * half_extents[ax]
                    if flat_vel[idx, ax] * sign < 0.0:
                        flat_vel[idx, ax] = 0.0
                    flat_vel[idx] += 0.22 * collider_velocity
        elif kind == "cylinder":
            cx, cy = collider["center"]
            radius = float(collider["radius"]) + COLLISION_MARGIN
            z_min = float(collider["z_min"])
            z_max = float(collider["z_max"])
            radial = flat_points[:, :2] - np.array([cx, cy], dtype=np.float64)
            dist = np.linalg.norm(radial, axis=1) + 1e-8
            mask = (dist < radius) & (flat_points[:, 2] > z_min) & (flat_points[:, 2] < z_max)
            if np.any(mask):
                normal_xy = radial[mask] / dist[mask, None]
                flat_points[mask, :2] = np.array([cx, cy]) + normal_xy * radius
                idx = np.where(mask)[0]
                vn = np.sum((flat_vel[idx, :2] - collider_velocity[:2]) * normal_xy, axis=1)
                hit = vn < 0.0
                flat_vel[idx[hit], :2] -= vn[hit][:, None] * normal_xy[hit]
                flat_vel[idx[hit], :2] += 0.28 * collider_velocity[:2]


def second_difference_force(control: np.ndarray, rest: np.ndarray) -> np.ndarray:
    force = np.zeros_like(control)
    rows, cols, _ = control.shape
    for i in range(rows):
        for j in range(cols):
            if 0 < i < rows - 1:
                current = control[i - 1, j] - 2.0 * control[i, j] + control[i + 1, j]
                rest_term = rest[i - 1, j] - 2.0 * rest[i, j] + rest[i + 1, j]
                force[i, j] += 26.0 * (rest_term - current)
            if 0 < j < cols - 1:
                current = control[i, j - 1] - 2.0 * control[i, j] + control[i, j + 1]
                rest_term = rest[i, j - 1] - 2.0 * rest[i, j] + rest[i, j + 1]
                force[i, j] += 26.0 * (rest_term - current)
    return force


def laplacian_force(control: np.ndarray, rest: np.ndarray) -> np.ndarray:
    force = np.zeros_like(control)
    rows, cols, _ = control.shape
    for i in range(rows):
        for j in range(cols):
            neighbours = []
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ni, nj = i + di, j + dj
                if 0 <= ni < rows and 0 <= nj < cols:
                    neighbours.append(control[ni, nj])
            if neighbours:
                current_avg = np.mean(neighbours, axis=0)
                rest_avg = np.mean(
                    [rest[ni, nj] for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)) if 0 <= i + di < rows and 0 <= j + dj < cols],
                    axis=0,
                )
                force[i, j] += 18.0 * ((rest_avg - rest[i, j]) - (current_avg - control[i, j]))
    return force


def simulate_mass_spring_grid(
    scene: SceneConfig,
    grid_shape: tuple[int, int],
    *,
    stiffness_multiplier: float,
    wind_multiplier: float,
    drag: float,
    substeps: int,
    force_limit: float,
    velocity_limit: float,
    solver_name: str,
    solver_note: str,
) -> SimulationResult:
    rest = build_grid(scene.initial_pose, grid_shape)
    positions = rest.copy()
    velocities = np.zeros_like(positions)
    mask = pin_mask(grid_shape, scene.pins)
    idx_a, idx_b, rest_lengths, stiffness = build_springs(rest)
    stiffness = stiffness * stiffness_multiplier
    mass = TOTAL_CLOTH_MASS / positions[..., 0].size

    frames = np.zeros((scene.seconds * scene.fps, grid_shape[0], grid_shape[1], 3), dtype=np.float64)
    dt = 1.0 / (scene.fps * substeps)

    for frame in range(frames.shape[0]):
        for substep in range(substeps):
            t = frame / scene.fps + substep * dt
            forces = np.zeros_like(positions)
            forces += GRAVITY * mass
            forces += spring_forces(positions, idx_a, idx_b, rest_lengths, stiffness)
            forces += pressure_forces(positions, wind_multiplier * wind_vector(scene, t))
            forces += penalty_forces(positions, velocities, scene.colliders, t, scene.seconds)
            forces -= drag * velocities
            forces = clamp_vectors(forces, force_limit)

            velocities += (forces / mass) * dt
            velocities = clamp_vectors(velocities, velocity_limit)
            positions += velocities * dt
            for _ in range(COLLISION_PROJECTION_PASSES):
                project_collisions(positions, velocities, scene.colliders, t, scene.seconds)
            positions[mask] = rest[mask]
            velocities[mask] = 0.0

        frames[frame] = positions

    return SimulationResult(
        solver=solver_name,
        frames=frames,
        rest_positions=rest,
        dof_count=rest[..., 0].size * 3,
        solver_note=solver_note,
    )


def simulate_mass_spring(scene: SceneConfig) -> SimulationResult:
    return simulate_mass_spring_grid(
        scene,
        MASS_GRID,
        stiffness_multiplier=0.84,
        wind_multiplier=1.0,
        drag=0.95,
        substeps=12,
        force_limit=30.0,
        velocity_limit=6.2,
        solver_name="mass_spring",
        solver_note="Explicit 18x12 mass-spring cloth with structural, shear, and bending springs.",
    )


def simulate_spline_cloth(scene: SceneConfig) -> SimulationResult:
    return simulate_paper_method(
        scene,
        simulate_mass_spring_grid=simulate_mass_spring_grid,
        simulation_result_type=SimulationResult,
    )


def cell_normals(frame: np.ndarray) -> np.ndarray:
    a = frame[:-1, :-1]
    b = frame[:-1, 1:]
    c = frame[1:, :-1]
    normals = np.cross(b - a, c - a)
    norms = np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-8
    return normals / norms


def normal_angle_series(frames: np.ndarray) -> np.ndarray:
    series = []
    for frame in frames:
        normals = cell_normals(frame)
        h_angles = []
        v_angles = []
        if normals.shape[1] > 1:
            dots_h = np.sum(normals[:, :-1] * normals[:, 1:], axis=-1)
            h_angles = np.arccos(np.clip(dots_h, -1.0, 1.0))
        if normals.shape[0] > 1:
            dots_v = np.sum(normals[:-1] * normals[1:], axis=-1)
            v_angles = np.arccos(np.clip(dots_v, -1.0, 1.0))
        samples = np.concatenate([np.ravel(h_angles), np.ravel(v_angles)]) if len(np.ravel(h_angles)) or len(np.ravel(v_angles)) else np.array([0.0])
        series.append(float(np.var(samples)))
    return np.array(series)


def max_displacement(frames: np.ndarray, rest: np.ndarray) -> float:
    displacement = np.linalg.norm(frames - rest[None, ...], axis=-1)
    return float(np.max(displacement))


def compute_metrics(mass_result: SimulationResult, spline_result: SimulationResult, scene: SceneConfig) -> dict[str, Any]:
    mass_series = normal_angle_series(mass_result.frames)
    spline_series = normal_angle_series(spline_result.frames)
    return {
        "name": scene.name,
        "seconds": scene.seconds,
        "fps": scene.fps,
        "purpose": scene.purpose,
        "description": scene.description,
        "paper_link": (
            "The paper keeps geometry and simulation in the same smooth basis. "
            "This project mirrors that idea by taking a physically simulated cloth state and projecting it "
            "into a reduced cubic B-spline control lattice before resampling a dense smooth surface from that basis."
        ),
        "mass_spring": {
            "label": "Traditional Mass-Spring",
            "dof_count": mass_result.dof_count,
            "normal_angle_variance_series": mass_series,
            "normal_angle_variance_mean": float(np.mean(mass_series)),
            "max_displacement": max_displacement(mass_result.frames, mass_result.rest_positions),
            "solver_note": mass_result.solver_note,
        },
        "paper_spline": {
            "label": "Paper-Inspired Spline",
            "dof_count": spline_result.dof_count,
            "normal_angle_variance_series": spline_series,
            "normal_angle_variance_mean": float(np.mean(spline_series)),
            "max_displacement": max_displacement(spline_result.frames, spline_result.rest_positions),
            "solver_note": spline_result.solver_note,
        },
    }
