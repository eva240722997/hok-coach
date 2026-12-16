"""Find where the minimap sits in a video.

The clean map backgrounds serve as a template. For frames spread over the video
the template is slid over the frame at many sizes; where it correlates best is
the minimap. The box that most frames agree on is the answer. Works on any
layout in which the minimap is shown whole and upright; returns nothing when
too few frames agree.

    uv run python -m hok.minimap.locate <video_id or file>
"""

from __future__ import annotations

import argparse
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .. import library
from .background import BG_DIR
from ..frames import Box

COARSE_H = 360  # frames are searched at this height first
MIN_SCORE = 0.45  # correlation above which a frame counts as showing the minimap


@dataclass
class Found:
    box: Box  # x, y, w, h in source pixels
    frames_agreeing: int
    frames_checked: int
    score: float  # median correlation of the agreeing frames


def template() -> np.ndarray:
    """Greyscale clean minimap: the median of all stored backgrounds."""
    paths = sorted(BG_DIR.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"no backgrounds in {BG_DIR}")
    stack = [cv2.resize(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), (300, 300)) for p in paths]
    return np.median(np.stack(stack), axis=0).astype(np.uint8)


def grey_frames(src: Path, n: int) -> list[np.ndarray]:
    """About `n` full-size greyscale frames spread evenly over the video."""
    info = library.probe(src)
    step = max(info.duration_s / (n + 1), 0.5)
    cmd = ["ffmpeg", "-v", "error", "-ss", str(step / 2), "-i", str(src), "-vf", f"fps=1/{step:.3f}",
           "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "gray", "-"]  # fmt: skip
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    size = info.width * info.height
    return [np.frombuffer(raw[i : i + size], np.uint8).reshape(info.height, info.width) for i in range(0, len(raw) - size + 1, size)]


def _best(frame: np.ndarray, tmpl: np.ndarray, sides: list[int]) -> tuple[float, int, int, int]:
    """Best (score, x, y, side) of the template in `frame` over the given sizes."""
    best = (-1.0, 0, 0, 0)
    for side in sides:
        if side < 24 or side > min(frame.shape):
            continue
        t = cv2.resize(tmpl, (side, side), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(frame, t, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(res)
        if score > best[0]:
            best = (float(score), x, y, side)
    return best


def locate_in_frame(frame: np.ndarray, tmpl: np.ndarray) -> tuple[float, Box]:
    """Score and box of the minimap in one full-size greyscale frame."""
    h, w = frame.shape
    k = COARSE_H / h
    small = cv2.resize(frame, (round(w * k), COARSE_H), interpolation=cv2.INTER_AREA)
    sides = sorted({round(COARSE_H * f) for f in np.arange(0.12, 0.46, 0.01)})
    _, x, y, side = _best(small, tmpl, sides)

    # refine at full size around the coarse answer
    x, y, side = round(x / k), round(y / k), round(side / k)
    pad = round(side * 0.08) + 6
    x0, y0 = max(0, x - pad), max(0, y - pad)
    region = frame[y0 : min(h, y + side + pad), x0 : min(w, x + side + pad)]
    fine = sorted({round(side * f) for f in np.arange(0.94, 1.061, 0.01)})
    score, fx, fy, fside = _best(region, tmpl, fine)
    return score, (x0 + fx, y0 + fy, fside, fside)


def locate(src: Path, n_frames: int = 24) -> Found | None:
    tmpl = template()
    hits = [locate_in_frame(f, tmpl) for f in grey_frames(src, n_frames)]
    good = [(s, b) for s, b in hits if s >= MIN_SCORE]
    if len(good) < 3:
        return None
    boxes = np.array([b for _, b in good])
    mid = np.median(boxes, axis=0)
    agree = [(s, b) for s, b in good if np.abs(np.array(b) - mid).max() <= max(4, 0.03 * mid[2])]
    if len(agree) < 3:
        return None
    box = np.round(np.median(np.array([b for _, b in agree]), axis=0)).astype(int)
    return Found(tuple(int(v) for v in box), len(agree), len(hits), float(np.median([s for s, _ in agree])))


def box_for(video_id: str, n_frames: int = 24) -> Box:
    """The minimap box of a library video: the stored one, or found now and stored in its meta.json."""
    meta = library.load(video_id)
    done = meta.stages.get("minimap_locate")
    if done:
        return tuple(done.outputs["box"])
    found = locate(library.source_path(video_id), n_frames)
    if found is None:
        raise RuntimeError(f"minimap not found in {video_id}; pass --box X Y W H")
    outputs = {"box": list(found.box), "frames_agreeing": found.frames_agreeing, "score": round(found.score, 3)}
    library.mark_stage(meta, "minimap_locate", {"frames": n_frames}, outputs)
    return found.box


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="a video id from the library, or a file path")
    ap.add_argument("--frames", type=int, default=24)
    args = ap.parse_args()
    if Path(args.video).exists():
        found = locate(Path(args.video), args.frames)
        if found is None:
            print("minimap not found")
        else:
            x, y, w, h = found.box
            print(f"box {x} {y} {w} {h}  ({found.frames_agreeing}/{found.frames_checked} frames agree, score {found.score:.2f})")
    else:
        print("box", *box_for(args.video, args.frames), "(stored in the video's meta.json)")


if __name__ == "__main__":
    main()
