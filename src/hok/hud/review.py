"""Start a hand-checked set of HUD readings for one video.

    uv run python -m hok.hud.review <video_id> --n 30

Takes frames spread over the video, reads them with the digit reader, and writes into
`data/golden/hud/<video_id>/`:

    frames/<t>.png   the whole frames, lossless, so later HUD readers can be scored on them too
    pred.json        what the reader said for each frame
    sheets/*.png     each frame's HUD fields enlarged, with the reading printed beside them

A person then looks at the sheets and writes `labels.json`: pred.json with every mistake
corrected, and "checked" set to who checked it and when. `hok.hud.score` compares the
reader with labels.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .. import library
from ..frames import frame_at
from ..paths import DATA
from .digits import WEIGHTS, DigitReader
from .layout import Layout, layout_for
from .read import parse

GOLDEN = DATA / "golden" / "hud"


def show(v: object | None, field: str) -> str:
    if v is None:
        return "-"
    if field == "clock":
        return f"{int(v) // 60:02d}:{int(v) % 60:02d}"
    if field == "score":
        return f"{v[0]} vs {v[1]}"
    if field == "kda":
        return "/".join(str(x) for x in v)
    return str(v)


def read_frame(reader: DigitReader, frame: np.ndarray, layout: Layout) -> dict[str, object | None]:
    names = list(layout.boxes())
    per_field = reader.read([frame], [layout.boxes()[n] for n in names])[0]
    return {k: r.v for k, r in parse(dict(zip(names, per_field)), layout).items()}


def tile(frame: np.ndarray, layout: Layout, lines: list[str], k: float = 1.6) -> np.ndarray:
    """The top cluster and the gold field of one frame, enlarged, with text lines under them."""
    b = layout.boxes()
    xs = [b[n][0] for n in ("clock", "score", "kda")] + [b[n][0] + b[n][2] for n in ("clock", "score", "kda")]
    ys = [b[n][1] for n in ("clock", "score", "kda")] + [b[n][1] + b[n][3] for n in ("clock", "score", "kda")]
    top = frame[max(min(ys) - 4, 0) : max(ys) + 4, max(min(xs) - 4, 0) : max(xs) + 4]
    parts = [cv2.resize(top, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)]
    if "gold" in b:
        x, y, w, h = b["gold"]
        parts.append(cv2.resize(frame[max(y - 6, 0) : y + h + 6, max(x - 6, 0) : x + w + 6], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC))
    H = max(p.shape[0] for p in parts)
    row = np.hstack([cv2.copyMakeBorder(p, 0, H - p.shape[0], 0, 8, cv2.BORDER_CONSTANT, value=(30, 30, 30)) for p in parts])
    text = np.full((22 * len(lines) + 6, row.shape[1], 3), 30, np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(text, line, (4, 18 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([row, text])


def sheets(tiles: list[np.ndarray], out_dir: Path, cols: int = 2, rows: int = 8) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()
    W, H = max(t.shape[1] for t in tiles), max(t.shape[0] for t in tiles)
    per = cols * rows
    for s in range(0, len(tiles), per):
        page = np.full((rows * (H + 6), cols * (W + 6), 3), 80, np.uint8)
        for i, t in enumerate(tiles[s : s + per]):
            y, x = (i // cols) * (H + 6), (i % cols) * (W + 6)
            page[y : y + t.shape[0], x : x + t.shape[1]] = t
        cv2.imwrite(str(out_dir / f"sheet_{s // per:02d}.png"), page)
    return (len(tiles) + per - 1) // per


def prelabel(video_id: str, n: int, weights: Path = WEIGHTS) -> Path:
    meta = library.load(video_id)
    layout = layout_for(video_id)
    reader = DigitReader(weights)
    out = GOLDEN / video_id
    (out / "frames").mkdir(parents=True, exist_ok=True)
    for old in (out / "frames").glob("*.png"):
        old.unlink()
    src = library.source_path(video_id)
    step = meta.probe.duration_s / (n + 1)
    record = {"video_id": video_id, "boxes": {k: list(v) for k, v in layout.boxes().items()}, "frames": []}
    tiles = []
    for i in range(n):
        t = round(step * (i + 0.5) + 0.37, 2)  # off the whole second, where the sampled passes do not look
        frame = frame_at(src, t)
        got = read_frame(reader, frame, layout)
        name = f"{t:08.2f}.png"
        cv2.imwrite(str(out / "frames" / name), frame)
        record["frames"].append({"t": t, "image": name} | got)
        tiles.append(tile(frame, layout, [f"#{i} t={t:.0f}  {show(got['clock'], 'clock')}   {show(got['score'], 'score')}", f"kda {show(got['kda'], 'kda')}   gold {show(got.get('gold'), 'gold')}"]))
    (out / "pred.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    pages = sheets(tiles, out / "sheets")
    print(f"{n} frames, {pages} sheets -> {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_id")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--weights", type=Path, default=WEIGHTS, help="digit model used for the first guess")
    args = ap.parse_args()
    prelabel(args.video_id, args.n, args.weights)


if __name__ == "__main__":
    main()
