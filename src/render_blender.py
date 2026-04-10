from __future__ import annotations

import argparse
import json
from pathlib import Path

import bpy
import numpy as np

SIDE_OFFSET = 1.55


def parse_args() -> argparse.Namespace:
    argv = []
    if "--" in __import__("sys").argv:
        argv = __import__("sys").argv[__import__("sys").argv.index("--") + 1 :]
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--output-still", required=True)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--scenario-name", required=True)
    return parser.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_material(
    name: str,
    rgba: tuple[float, float, float, float],
    *,
    roughness: float = 0.34,
    specular: float = 0.72,
    sheen_weight: float = 0.16,
) -> bpy.types.Material:
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    bsdf = material.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = sheen_weight
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular
    return material


def mesh_from_grid(name: str, frame: np.ndarray) -> bpy.types.Object:
    rows, cols, _ = frame.shape
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)

    verts = frame.reshape(-1, 3).tolist()
    faces = []
    for r in range(rows - 1):
        for c in range(cols - 1):
            idx = r * cols + c
            faces.append((idx, idx + 1, idx + cols + 1, idx + cols))
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    return obj


def set_mesh_frame(obj: bpy.types.Object, frame: np.ndarray, offset: np.ndarray) -> None:
    coords = (frame + offset).reshape(-1, 3)
    obj.data.vertices.foreach_set("co", coords.ravel())
    obj.data.update()


def add_camera(width: int, height: int, preset: str) -> bpy.types.Object:
    camera_data = bpy.data.cameras.new("Camera_Main")
    camera_data.type = "PERSP"
    camera_data.lens = 32
    camera_data.clip_start = 0.02
    camera_data.clip_end = 200.0
    camera = bpy.data.objects.new("Camera_Main", camera_data)
    bpy.context.scene.collection.objects.link(camera)

    target = bpy.data.objects.new("Camera_Target", None)
    bpy.context.scene.collection.objects.link(target)

    if preset == "angled":
        camera.location = (1.35, -7.75, 2.6)
        target.location = (0.2, 0.34, 0.86)
    else:
        camera.location = (0.0, -7.8, 2.35)
        target.location = (0.0, 0.1, 0.86)

    constraint = camera.constraints.new(type="TRACK_TO")
    constraint.target = target
    constraint.track_axis = "TRACK_NEGATIVE_Z"
    constraint.up_axis = "UP_Y"
    bpy.context.scene.camera = camera
    bpy.context.scene.render.resolution_x = width
    bpy.context.scene.render.resolution_y = height
    bpy.context.scene.render.film_transparent = False
    return camera


def add_text(text: str, location: tuple[float, float, float], size: float) -> bpy.types.Object:
    curve = bpy.data.curves.new(type="FONT", name=f"Text_{text[:12]}")
    curve.body = text
    curve.align_x = "CENTER"
    curve.size = size
    obj = bpy.data.objects.new(curve.name, curve)
    obj.location = location
    obj.rotation_euler = (1.57, 0.0, 0.0)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def add_light() -> None:
    sun_data = bpy.data.lights.new(name="Sun", type="SUN")
    sun_data.energy = 0.22
    sun_data.angle = 0.10
    sun = bpy.data.objects.new(name="Sun", object_data=sun_data)
    sun.rotation_euler = (0.88, -0.22, -0.42)
    bpy.context.scene.collection.objects.link(sun)

    key_data = bpy.data.lights.new(name="Key", type="AREA")
    key_data.energy = 6800.0
    key_data.shape = "RECTANGLE"
    key_data.size = 6.0
    key_data.size_y = 4.2
    key = bpy.data.objects.new(name="Key", object_data=key_data)
    key.location = (-3.2, -4.0, 5.2)
    key.rotation_euler = (1.08, 0.10, 0.42)
    key.data.color = (1.0, 0.88, 0.78)
    bpy.context.scene.collection.objects.link(key)

    fill_data = bpy.data.lights.new(name="Fill", type="AREA")
    fill_data.energy = 950.0
    fill_data.shape = "RECTANGLE"
    fill_data.size = 5.2
    fill_data.size_y = 3.4
    fill = bpy.data.objects.new(name="Fill", object_data=fill_data)
    fill.location = (4.4, -2.8, 2.8)
    fill.rotation_euler = (1.10, -0.04, -1.02)
    fill.data.color = (0.68, 0.79, 1.0)
    bpy.context.scene.collection.objects.link(fill)

    rim_data = bpy.data.lights.new(name="Rim", type="AREA")
    rim_data.energy = 3400.0
    rim_data.shape = "RECTANGLE"
    rim_data.size = 4.5
    rim_data.size_y = 4.2
    rim = bpy.data.objects.new(name="Rim", object_data=rim_data)
    rim.location = (0.0, 2.6, 4.8)
    rim.rotation_euler = (1.34, 0.0, 3.14)
    rim.data.color = (0.56, 0.74, 1.0)
    bpy.context.scene.collection.objects.link(rim)

    top_data = bpy.data.lights.new(name="Top", type="AREA")
    top_data.energy = 1100.0
    top_data.shape = "RECTANGLE"
    top_data.size = 7.5
    top_data.size_y = 5.4
    top = bpy.data.objects.new(name="Top", object_data=top_data)
    top.location = (0.0, -0.4, 6.2)
    top.rotation_euler = (0.0, 0.0, 0.0)
    top.data.color = (0.90, 0.95, 1.0)
    bpy.context.scene.collection.objects.link(top)

    left_accent_data = bpy.data.lights.new(name="LeftAccent", type="SPOT")
    left_accent_data.energy = 1500.0
    left_accent_data.spot_size = 0.92
    left_accent_data.spot_blend = 0.36
    left_accent = bpy.data.objects.new(name="LeftAccent", object_data=left_accent_data)
    left_accent.location = (-2.5, -2.2, 2.2)
    left_accent.rotation_euler = (1.03, 0.04, 0.55)
    left_accent.data.color = (1.0, 0.74, 0.62)
    bpy.context.scene.collection.objects.link(left_accent)

    right_accent_data = bpy.data.lights.new(name="RightAccent", type="SPOT")
    right_accent_data.energy = 1500.0
    right_accent_data.spot_size = 0.92
    right_accent_data.spot_blend = 0.36
    right_accent = bpy.data.objects.new(name="RightAccent", object_data=right_accent_data)
    right_accent.location = (2.5, -2.2, 2.2)
    right_accent.rotation_euler = (1.03, -0.04, -0.55)
    right_accent.data.color = (0.52, 0.78, 1.0)
    bpy.context.scene.collection.objects.link(right_accent)


def add_floor() -> None:
    bpy.ops.mesh.primitive_plane_add(size=24.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    mat = make_material("FloorMat", (0.01, 0.01, 0.01, 1.0), roughness=0.98, specular=0.01, sheen_weight=0.0)
    floor.data.materials.append(mat)

    bpy.ops.mesh.primitive_plane_add(size=24.0, location=(0.0, 5.4, 5.4), rotation=(1.57, 0.0, 0.0))
    backdrop = bpy.context.active_object
    backdrop.data.materials.append(make_material("BackdropMat", (0.10, 0.13, 0.19, 1.0), roughness=0.98, specular=0.01, sheen_weight=0.0))


def collider_center_at(collider: dict, t: float, duration: float) -> np.ndarray:
    center = np.array(collider.get("center", [0.0, 0.0, 0.0]), dtype=np.float64)
    motion = collider.get("motion")
    if not motion or motion.get("kind") != "sine_translate":
        return center

    axis = np.array(motion.get("axis", [0.0, 0.0, 0.0]), dtype=np.float64)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-8:
        return center
    axis /= axis_norm

    progress = 0.0 if duration <= 1e-8 else np.clip(t / duration, 0.0, 1.0)
    start = float(motion.get("start", 0.0))
    end = float(motion.get("end", 1.0))
    if progress < start or progress > end:
        return center

    local = (progress - start) / max(end - start, 1e-8)
    amplitude = float(motion.get("amplitude", 0.0))
    frequency = float(motion.get("frequency", 0.0))
    phase = float(motion.get("phase", 0.0))
    offset = amplitude * np.sin(2.0 * np.pi * frequency * t + phase) * np.sin(np.pi * local)
    return center + axis * offset


def add_colliders(colliders: list[dict], x_offset: float, material: bpy.types.Material) -> list[tuple[bpy.types.Object, dict, float]]:
    objects: list[tuple[bpy.types.Object, dict, float]] = []
    duration = float(bpy.context.scene.frame_end / max(bpy.context.scene.render.fps, 1))
    for collider in colliders:
        kind = collider["type"]
        if kind == "sphere":
            center = collider_center_at(collider, 0.0, duration)
            bpy.ops.mesh.primitive_uv_sphere_add(radius=collider["radius"], location=(center[0] + x_offset, center[1], center[2]))
        elif kind == "box":
            half = collider["half_extents"]
            center = collider_center_at(collider, 0.0, duration)
            bpy.ops.mesh.primitive_cube_add(location=(center[0] + x_offset, center[1], center[2]))
            obj = bpy.context.active_object
            obj.scale = half
        elif kind == "cylinder":
            center = collider_center_at(collider, 0.0, duration)
            bpy.ops.mesh.primitive_cylinder_add(
                radius=collider["radius"],
                depth=collider["z_max"] - collider["z_min"],
                location=(center[0] + x_offset, center[1], 0.5 * (collider["z_min"] + collider["z_max"])),
            )
        elif kind == "plane":
            continue
        obj = bpy.context.active_object
        for polygon in obj.data.polygons:
            polygon.use_smooth = True
        obj.data.materials.append(material)
        objects.append((obj, collider, x_offset))
    return objects


def configure_scene(samples: int, fps: int, frame_count: int, output_dir: Path) -> None:
    scene = bpy.context.scene
    engine_options = {item.identifier for item in scene.render.bl_rna.properties["engine"].enum_items}
    if "BLENDER_EEVEE_NEXT" in engine_options:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    elif "BLENDER_EEVEE" in engine_options:
        scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = samples
    if hasattr(scene.eevee, "use_gtao"):
        scene.eevee.use_gtao = True
        scene.eevee.gtao_factor = 2.35
    if hasattr(scene.eevee, "use_bloom"):
        scene.eevee.use_bloom = False
    if hasattr(scene.eevee, "use_ssr"):
        scene.eevee.use_ssr = True
    scene.frame_start = 1
    scene.frame_end = frame_count
    scene.render.fps = fps
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(output_dir / "frame_")
    scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.5
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.012, 0.016, 0.026, 1.0)
        bg.inputs["Strength"].default_value = 0.015


def install_handler(
    mass_obj: bpy.types.Object,
    spline_obj: bpy.types.Object,
    mass_frames: np.ndarray,
    spline_frames: np.ndarray,
    collider_objects: list[tuple[bpy.types.Object, dict, float]],
) -> None:
    left_offset = np.array([-SIDE_OFFSET, 0.0, 0.0], dtype=np.float32)
    right_offset = np.array([SIDE_OFFSET, 0.0, 0.0], dtype=np.float32)
    duration = float(len(mass_frames) / max(bpy.context.scene.render.fps, 1))

    def on_frame_change(scene: bpy.types.Scene) -> None:
        frame_index = max(0, min(scene.frame_current - 1, len(mass_frames) - 1))
        t = frame_index / max(scene.render.fps, 1)
        set_mesh_frame(mass_obj, mass_frames[frame_index], left_offset)
        set_mesh_frame(spline_obj, spline_frames[frame_index], right_offset)
        for obj, collider, x_offset in collider_objects:
            if collider["type"] == "plane":
                continue
            center = collider_center_at(collider, t, duration)
            if collider["type"] in {"sphere", "box"}:
                obj.location = (center[0] + x_offset, center[1], center[2])
            elif collider["type"] == "cylinder":
                obj.location = (center[0] + x_offset, center[1], 0.5 * (collider["z_min"] + collider["z_max"]))

    bpy.app.handlers.frame_change_pre.clear()
    bpy.app.handlers.frame_change_pre.append(on_frame_change)
    on_frame_change(bpy.context.scene)


def main() -> None:
    args = parse_args()
    bundle = np.load(args.input, allow_pickle=True)
    scene_meta = json.loads(str(bundle["scene_json"]))
    metrics = json.loads(str(bundle["metrics_json"]))
    mass_frames = bundle["mass_frames"]
    spline_frames = bundle["spline_frames"]

    clear_scene()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_scene(args.samples, scene_meta["fps"], len(mass_frames), output_dir)
    add_camera(args.width, args.height, scene_meta["camera_preset"])
    add_light()
    add_floor()

    cloth_red = make_material("ClothRed", (0.90, 0.31, 0.20, 1.0), roughness=0.32, specular=0.72, sheen_weight=0.18)
    cloth_blue = make_material("ClothBlue", (0.16, 0.50, 0.96, 1.0), roughness=0.30, specular=0.72, sheen_weight=0.18)
    collider_mat = make_material("ColliderMat", (0.84, 0.87, 0.92, 1.0), roughness=0.58, specular=0.35, sheen_weight=0.0)

    mass_obj = mesh_from_grid("Traditional_Mass_Spring", mass_frames[0] + np.array([-SIDE_OFFSET, 0.0, 0.0]))
    spline_obj = mesh_from_grid("Paper_Inspired_Spline", spline_frames[0] + np.array([SIDE_OFFSET, 0.0, 0.0]))
    mass_obj.data.materials.append(cloth_red)
    spline_obj.data.materials.append(cloth_blue)

    collider_objects = []
    collider_objects.extend(add_colliders(scene_meta["colliders"], -SIDE_OFFSET, collider_mat))
    collider_objects.extend(add_colliders(scene_meta["colliders"], SIDE_OFFSET, collider_mat))

    install_handler(mass_obj, spline_obj, mass_frames, spline_frames, collider_objects)
    bpy.ops.render.render(animation=True)

    still_path = Path(args.output_still)
    bpy.context.scene.render.image_settings.file_format = "PNG"
    still_factor = 0.78
    if args.scenario_name in {"sphere_drape", "box_drape"}:
        still_factor = 0.9
    elif args.scenario_name == "cylinder_wrap":
        still_factor = 0.82
    bpy.context.scene.frame_set(max(1, int(len(mass_frames) * still_factor)))
    bpy.context.scene.render.filepath = str(still_path)
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
