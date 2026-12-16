"""Prepare a video for analysis: speech-ready audio, preview sheets, full-size keyframes.

Perception decodes the source video directly and does not use these files. They
exist so a person or a vision model can look through a whole video quickly, and
so the speech recogniser has a clean input.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from . import library
from .schema.video import VideoMeta


def _ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def extract_audio(src: Path, out: Path) -> None:
    """16 kHz mono WAV, the input every speech recogniser accepts."""
    _ffmpeg(["-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(out)])


def contact_sheets(src: Path, out_dir: Path, every_s: float, cols: int, rows: int, tile_w: int) -> int:
    """Grids of small frames. Tile k of sheet n shows time (n * cols * rows + k) * every_s."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("sheet_*.jpg"):
        old.unlink()
    # round=up: tile k is the frame at k * every_s (ffmpeg's default would give the one half a period later)
    vf = f"fps=1/{every_s}:round=up,scale={tile_w}:-2,tile={cols}x{rows}"
    _ffmpeg(["-i", str(src), "-vf", vf, "-q:v", "4", "-start_number", "0", str(out_dir / "sheet_%03d.jpg")])
    return len(list(out_dir.glob("sheet_*.jpg")))


def keyframes(src: Path, out_dir: Path, every_s: float) -> int:
    """Full-resolution frames. Frame n shows time n * every_s."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("kf_*.jpg"):
        old.unlink()
    _ffmpeg(["-i", str(src), "-vf", f"fps=1/{every_s}:round=up", "-q:v", "2", "-start_number", "0", str(out_dir / "kf_%04d.jpg")])
    return len(list(out_dir.glob("kf_*.jpg")))


def prep(
    meta: VideoMeta,
    *,
    sheet_every_s: float = 15,
    cols: int = 4,
    rows: int = 3,
    tile_w: int = 480,
    keyframe_every_s: float = 60,
) -> dict:
    vdir = library.video_dir(meta.id)
    src = library.source_path(meta.id)
    outputs: dict = {}
    if meta.probe.acodec:
        extract_audio(src, vdir / "audio.wav")
        outputs["audio"] = "audio.wav"
    outputs["sheets"] = contact_sheets(src, vdir / "preview", sheet_every_s, cols, rows, tile_w)
    outputs["keyframes"] = keyframes(src, vdir / "keyframes", keyframe_every_s)
    params = {
        "sheet_every_s": sheet_every_s,
        "sheet_grid": [cols, rows],
        "tile_w": tile_w,
        "keyframe_every_s": keyframe_every_s,
    }
    (vdir / "preview" / "index.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    library.mark_stage(meta, "prep", params, outputs)
    return outputs
