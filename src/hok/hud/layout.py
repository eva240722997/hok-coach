"""Find where a video draws the HUD numbers.

Players move and resize their HUD, uploaders crop and letterbox, so nothing here is a
fixed pixel. A sample of frames goes through on-device text recognition and the fields
are found by what they say and how they behave over the video:

- clock: text shaped MM:SS near the top, at the same place in many frames
- score: the "N vs N" under the clock
- K/D/A: the row to the right of the score (its place relative to the clock is the
  same in every layout seen so far)
- gold: a bare number that is always there, at one fixed place, and that goes down
  as well as up over the game (the level badge and the Smite damage only go up)

    uv run python -m hok.hud.layout <video_id> [--show]

The result is stored in the video's meta.json (stage `hud_layout`).
"""

from __future__ import annotations

import argparse
import re
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .. import library, ocr
from ..frames import Box, read_frames

CLOCK = re.compile(r"^\d{1,2}[:.;]\d{2}$")
NUMBER = re.compile(r"^\d{1,5}$")


@dataclass
class Layout:
    clock: Box
    score: Box
    kda: Box
    gold: Box | None
    frames_checked: int
    frames_in_game: int

    def boxes(self) -> dict[str, Box]:
        return {k: v for k, v in (("clock", self.clock), ("score", self.score), ("kda", self.kda), ("gold", self.gold)) if v}


def _cluster(items: list[tuple[float, float, object]], tol: float) -> list[list[object]]:
    """Group (x, y, payload) by place: same group when within `tol` of the group's first member."""
    groups: list[tuple[float, float, list[object]]] = []
    for x, y, payload in items:
        for gx, gy, members in groups:
            if abs(x - gx) <= tol and abs(y - gy) <= tol:
                members.append(payload)
                break
        else:
            groups.append((x, y, [payload]))
    return [members for _, _, members in groups]


def _pad(x0: float, y0: float, x1: float, y1: float, shape: tuple[int, ...]) -> Box:
    h, w = shape[:2]
    x0, y0, x1, y1 = max(0, round(x0)), max(0, round(y0)), min(w, round(x1)), min(h, round(y1))
    return (x0, y0, x1 - x0, y1 - y0)


def find(frames: list[tuple[float, np.ndarray]]) -> Layout | None:
    """The HUD fields, from frames spread over a video. None when no game clock shows up."""
    shape = frames[0][1].shape
    texts = [(t, ocr.read(img)) for t, img in frames]

    # Clock: the MM:SS text that sits at one place in the most frames.
    cands = [(tx.cx, tx.cy, (i, tx)) for i, (_, found) in enumerate(texts) for tx in found if CLOCK.match(tx.s.replace(" ", "")) and tx.cy < shape[0] * 0.3]
    groups = sorted(_cluster(cands, tol=shape[0] * 0.015), key=len, reverse=True)
    if not groups or len(groups[0]) < max(3, len(frames) * 0.15):
        return None
    clock_hits = dict(groups[0])  # frame index -> its clock text
    cx = float(np.median([tx.cx for tx in clock_hits.values()]))
    cy = float(np.median([tx.cy for tx in clock_hits.values()]))
    cw = float(np.median([tx.w for tx in clock_hits.values()]))
    ch = float(np.median([tx.h for tx in clock_hits.values()]))
    clock = _pad(cx - cw * 0.62, cy - ch * 0.75, cx + cw * 0.62, cy + ch * 0.75, shape)

    # Score: the line with "vs" just under the clock. Its height comes from what was read;
    # its width has to leave room for two digits on each side.
    vs = [tx for i in clock_hits for tx in texts[i][1] if "vs" in tx.s.lower() and abs(tx.cx - cx) < cw * 1.2 and 0 < tx.cy - cy < ch * 3]
    if vs:
        sy0 = float(np.median([tx.y for tx in vs]))
        sy1 = float(np.median([tx.y + tx.h for tx in vs]))
    else:
        sy0, sy1 = cy + ch * 0.6, cy + ch * 2.2
    sh = sy1 - sy0
    score = _pad(cx - cw * 1.45, sy0 - sh * 0.2, cx + cw * 1.45, sy1 + sh * 0.2, shape)
    kda = _pad(cx + cw * 1.45, sy0 - sh * 0.2, cx + cw * 5.3, sy1 + sh * 0.2, shape)

    # Gold: bare numbers that keep one place, are nearly always there and go down as well as up.
    in_game = sorted(clock_hits)
    nums = [(tx.cx, tx.cy, (i, tx)) for i in in_game for tx in texts[i][1] if NUMBER.match(tx.s)]
    best: tuple[float, list[tuple[int, ocr.Text]]] | None = None
    for members in _cluster(nums, tol=ch * 0.9):
        by_frame = dict(members)  # one reading per frame
        values = [int(by_frame[i].s) for i in sorted(by_frame)]
        if len(values) < len(in_game) * 0.6:
            continue
        drops = sum(b < a for a, b in zip(values, values[1:]))
        if drops < 2 or np.mean([v > 15 for v in values]) < 0.5:
            continue
        key = len(values) + len(set(values))
        if best is None or key > best[0]:
            best = (key, list(by_frame.items()))
    gold = None
    if best:
        g = [tx for _, tx in best[1]]
        gx, gy, gh = float(np.median([t.cx for t in g])), float(np.median([t.cy for t in g])), float(np.median([t.h for t in g]))
        gold = _pad(gx - gh * 2.0, gy - gh * 0.75, gx + gh * 2.0, gy + gh * 0.75, shape)
    return Layout(clock, score, kda, gold, len(frames), len(in_game))


def sample(video_id: str, n: int) -> list[tuple[float, np.ndarray]]:
    meta = library.load(video_id)
    return list(read_frames(library.source_path(video_id), n / meta.probe.duration_s))[:n]


def layout_for(video_id: str, n_frames: int = 36, redo: bool = False) -> Layout:
    """The HUD layout of a library video: the stored one, or found now and stored in its meta.json."""
    meta = library.load(video_id)
    done = meta.stages.get("hud_layout")
    if done and not redo:
        o = done.outputs
        return Layout(tuple(o["clock"]), tuple(o["score"]), tuple(o["kda"]), tuple(o["gold"]) if o.get("gold") else None, o["frames_checked"], o["frames_in_game"])
    found = find(sample(video_id, n_frames))
    if found is None:
        raise RuntimeError(f"no game clock found in {video_id}")
    library.mark_stage(meta, "hud_layout", {"frames": n_frames}, asdict(found))
    return found


def draw(img: np.ndarray, layout: Layout) -> np.ndarray:
    out = img.copy()
    for name, (x, y, w, h) in layout.boxes().items():
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.putText(out, name, (x, y + h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_id")
    ap.add_argument("--frames", type=int, default=36)
    ap.add_argument("--redo", action="store_true", help="find it again even if stored")
    ap.add_argument("--show", metavar="PNG", help="write a frame with the boxes drawn on it")
    args = ap.parse_args()
    lay = layout_for(args.video_id, args.frames, args.redo)
    print(f"{args.video_id}: clock in {lay.frames_in_game}/{lay.frames_checked} frames")
    for name, box in lay.boxes().items():
        print(f"  {name:6} {box}")
    if lay.gold is None:
        print("  gold   not found")
    if args.show:
        from ..frames import frame_at

        meta = library.load(args.video_id)
        cv2.imwrite(args.show, draw(frame_at(library.source_path(args.video_id), meta.probe.duration_s * 0.5), lay))


if __name__ == "__main__":
    main()
