from __future__ import annotations

import subprocess
from pathlib import Path


def concat_videos(video_paths: list[Path], output_path: Path, temp_dir: Path) -> None:
    temp_dir.mkdir(parents=True, exist_ok=True)
    manifest = temp_dir / "concat_manifest.txt"
    manifest.write_text("".join(f"file '{video.resolve()}'\n" for video in video_paths), encoding="utf-8")

    subprocess.check_call(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(manifest),
            "-c",
            "copy",
            str(output_path),
        ]
    )


if __name__ == "__main__":
    raise SystemExit("Use concat_videos from build_all.py")
