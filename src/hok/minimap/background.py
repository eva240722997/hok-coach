"""Clean minimap backgrounds from real footage.

Heroes and minions move, the map drawing does not. The per-pixel median over a
few minutes of minimap crops therefore keeps the terrain, towers and camp
markers and drops everything that moved. Several windows per video give
backgrounds with different towers standing and different camps alive.

    uv run python -m hok.minimap.background <video_id> --box 6 1 302 302
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .. import library
from ..paths import ASSETS
from ..frames import Box, read_crops

BG_DIR = ASSETS / "minimap" / "backgrounds"


def build(video_id: str, box: Box, *, fps: float = 0.5, window_s: float = 180, stride_s: float = 90) -> list[Path]:
    src = library.source_path(video_id)
    times, crops = [], []
    for t, crop in read_crops(src, box, fps):
        times.append(t)
        crops.append(crop)
    stack = np.stack(crops)
    times_arr = np.array(times)

    # Frames that are not the game (loading screen, cuts to other footage) differ
    # strongly from the overall median; leave them out of every window.
    overall = np.median(stack, axis=0)
    diff = np.abs(stack.astype(np.int16) - overall).mean(axis=(1, 2, 3))
    in_game = diff < np.median(diff) * 1.8

    BG_DIR.mkdir(parents=True, exist_ok=True)
    for old in BG_DIR.glob(f"{video_id}_*.png"):
        old.unlink()
    out: list[Path] = []
    start = 0.0
    while start < times_arr[-1]:
        sel = in_game & (times_arr >= start) & (times_arr < start + window_s)
        if sel.sum() >= 0.6 * window_s * fps:
            path = BG_DIR / f"{video_id}_{int(start):05d}.png"
            cv2.imwrite(str(path), np.median(stack[sel], axis=0).astype(np.uint8))
            out.append(path)
        start += stride_s
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_id")
    ap.add_argument("--box", type=int, nargs=4, metavar=("X", "Y", "W", "H"), help="default: find it")
    ap.add_argument("--window", type=float, default=180)
    ap.add_argument("--stride", type=float, default=90)
    args = ap.parse_args()
    if args.box:
        box = tuple(args.box)
    else:
        from .locate import box_for  # needs backgrounds from an earlier video, so the first one takes --box

        box = box_for(args.video_id)
    paths = build(args.video_id, box, window_s=args.window, stride_s=args.stride)
    print(f"{len(paths)} backgrounds in {BG_DIR}")


if __name__ == "__main__":
    main()
