#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
DIST = ROOT / "dist"
BUILD = ROOT / "build"
VENDOR = ROOT / ".vendor"
BLENDER = Path("/Applications/Blender.app/Contents/MacOS/blender")


def ensure_dirs() -> None:
    for path in (DIST, BUILD, VENDOR, BUILD / "simulations", BUILD / "videos"):
        path.mkdir(parents=True, exist_ok=True)


def ensure_vendor_dependency(import_name: str, package_name: str) -> None:
    sys.path.insert(0, str(VENDOR))
    try:
        __import__(import_name)
        return
    except ModuleNotFoundError:
        pass

    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "--target",
            str(VENDOR),
            package_name,
        ],
        cwd=ROOT,
    )


def ensure_dependencies() -> None:
    ensure_vendor_dependency("PIL", "pillow>=12.0.0")


def pythonpath_env() -> dict[str, str]:
    pythonpath = os.pathsep.join([str(VENDOR), str(SRC), os.environ.get("PYTHONPATH", "")]).strip(os.pathsep)
    env = os.environ.copy()
    env["PYTHONPATH"] = pythonpath
    return env


def annotate_outputs(frame_dir: Path, still_path: Path, scenario_name: str, metrics: dict) -> None:
    from PIL import Image, ImageDraw, ImageFont

    font_candidates = [
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/System/Library/Fonts/Supplemental/Helvetica.ttc"),
        Path("/Library/Fonts/Arial.ttf"),
    ]

    def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        for candidate in font_candidates:
            if candidate.exists():
                return ImageFont.truetype(str(candidate), size)
        return ImageFont.load_default()

    title_font = load_font(26)
    label_font = load_font(18)
    small_font = load_font(15)

    def paint(image_path: Path) -> None:
        image = Image.open(image_path).convert("RGBA")
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        width, height = image.size

        draw.rounded_rectangle((24, 18, 250, 62), radius=16, fill=(8, 12, 20, 170))
        draw.rounded_rectangle((26, height - 82, 324, height - 26), radius=15, fill=(8, 12, 20, 196))
        draw.rounded_rectangle((width - 324, height - 82, width - 26, height - 26), radius=15, fill=(8, 12, 20, 196))

        title = scenario_name.replace("_", " ").title()
        text_kwargs = {"fill": (247, 249, 252, 255), "stroke_width": 2, "stroke_fill": (8, 12, 20, 180)}
        draw.text((42, 40), title, font=title_font, anchor="lm", **text_kwargs)

        draw.text((44, height - 65), "Mass-Spring Model", font=label_font, anchor="lm", **text_kwargs)
        draw.text(
            (44, height - 42),
            f"{metrics['mass_spring']['dof_count']} DOFs",
            font=small_font,
            fill=(226, 231, 238, 255),
            stroke_width=2,
            stroke_fill=(8, 12, 20, 180),
            anchor="lm",
        )
        draw.text((width - 304, height - 65), "NURBS-Based IGA", font=label_font, anchor="lm", **text_kwargs)
        draw.text(
            (width - 304, height - 42),
            f"{metrics['paper_spline']['dof_count']} DOFs",
            font=small_font,
            fill=(226, 231, 238, 255),
            stroke_width=2,
            stroke_fill=(8, 12, 20, 180),
            anchor="lm",
        )

        annotated = Image.alpha_composite(image, overlay).convert("RGB")
        annotated.save(image_path)

    for frame_path in sorted(frame_dir.glob("frame_*.png")):
        paint(frame_path)
    paint(still_path)


def render_scenario(bundle_path: Path, scenario_name: str, settings: dict[str, int], still_path: Path, frame_dir: Path) -> None:
    for old_frame in frame_dir.glob("frame_*.png"):
        old_frame.unlink()
    subprocess.check_call(
        [
            str(BLENDER),
            "--background",
            "--python",
            str(SRC / "render_blender.py"),
            "--",
            "--input",
            str(bundle_path),
            "--output-dir",
            str(frame_dir),
            "--output-still",
            str(still_path),
            "--width",
            str(settings["width"]),
            "--height",
            str(settings["height"]),
            "--samples",
            str(settings["samples"]),
            "--scenario-name",
            scenario_name,
        ],
        cwd=ROOT,
        env=pythonpath_env(),
    )


def encode_video_from_frames(frame_dir: Path, fps: int, video_path: Path) -> None:
    subprocess.check_call(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(frame_dir / "frame_%04d.png"),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            str(video_path),
        ],
        cwd=ROOT,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the cloth comparison project end-to-end.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--quick", action="store_true", help="Render a short preview build.")
    mode_group.add_argument("--final", action="store_true", help="Render the full 120 second build.")
    args = parser.parse_args()

    mode = "final" if args.final else "quick"
    ensure_dirs()
    ensure_dependencies()

    sys.path.insert(0, str(VENDOR))
    sys.path.insert(0, str(SRC))

    from assemble_video import concat_videos
    from simulate_compare import (
        CLAIM,
        create_scenarios,
        export_summary_csv,
        metrics_to_jsonable,
        save_bundle,
        simulate_mass_spring,
        simulate_spline_cloth,
        compute_metrics,
    )

    scenarios = create_scenarios(mode)
    render_settings = {
        "width": 960,
        "height": 540,
        "samples": 12 if mode == "final" else 10,
    }

    all_metrics: list[dict] = []
    scenario_stills: list[Path] = []
    scenario_videos: list[Path] = []

    for index, scene in enumerate(scenarios, start=1):
        mass_result = simulate_mass_spring(scene)
        spline_result = simulate_spline_cloth(scene)
        metrics = compute_metrics(mass_result, spline_result, scene)
        all_metrics.append(metrics)

        bundle_path = BUILD / "simulations" / f"{index:02d}_{scene.name}.npz"
        save_bundle(bundle_path, scene, mass_result, spline_result, metrics)

        still_path = DIST / f"scenario_{index:02d}.png"
        video_path = BUILD / "videos" / f"{index:02d}_{scene.name}.mp4"
        frame_dir = BUILD / "videos" / f"{index:02d}_{scene.name}_frames"
        frame_dir.mkdir(parents=True, exist_ok=True)
        render_scenario(bundle_path, scene.name, render_settings, still_path, frame_dir)
        annotate_outputs(frame_dir, still_path, scene.name, metrics)
        encode_video_from_frames(frame_dir, scene.fps, video_path)
        scenario_stills.append(still_path)
        scenario_videos.append(video_path)

    metrics_payload = {
        "claim": CLAIM,
        "mode": mode,
        "scenarios": [metrics_to_jsonable(metric) for metric in all_metrics],
    }
    metrics_path = DIST / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    summary_path = DIST / "simulation_summary.csv"
    export_summary_csv(summary_path, all_metrics)

    final_video = DIST / "cloth_compare.mp4"
    concat_videos(scenario_videos, final_video, BUILD / "videos")

    print(f"Build complete in {DIST}")


if __name__ == "__main__":
    main()
