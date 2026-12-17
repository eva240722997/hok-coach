"""Real HUD rows for the digit reader, labelled by the game's own rules instead of by hand.

The synthetic sheets (`digits_synth`) teach the reader what digits look like in general.
These teach it the game's own typeface and rendering. A field of a real frame becomes a
training row only when what the reader saw there agrees with a value known another way:

  clock   the timeline (video time minus match start) says which second is on screen
  score   kills never go down: the cleaned series over the whole match
  K/D/A   the same
  gold    a reading that sits between its neighbours in a stretch of steady income

Nothing else is trusted. A row that cannot be vouched for is blurred, and so is everything
outside the field in a row that can, so a sheet holds no readable digit without a label.
Frames within a second of a hand-checked frame are left out, so the golden set stays unseen.

    uv run python -m hok.hud.digits_real build                     # every video that has a hud.json
    uv run python -m hok.hud.digits_real train --name hud_digits_v2 [--without VIDEO_ID ...]

`--without` leaves videos out of training: the honest test of a model is a video it never saw.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .. import library
from ..frames import read_frames
from ..paths import DATA
from .digits import MODELS, SYNTH_WEIGHTS, WEIGHTS, Digit, DigitReader, Row, sheet
from .digits_synth import OUT as SYNTH
from .digits_synth import ROW_H, SHEET
from .layout import layout_for
from .read import FIELDS, parse_clock, parse_gold, parse_kda, parse_score
from .review import GOLDEN

OUT = DATA / "datasets" / "hud_digits_real"
THRESHOLDS = (0.25, 0.1, 0.05)  # a weak detection counts once a rule confirms what it says


def steady_gold(records: list[dict]) -> dict[float, int]:
    """Gold readings that lie between the readings before and after them while income is steady."""
    seen = [(r["t"], r["gold"]["v"]) for r in records if r["gold"]["v"] is not None and r["clean"]["gold"] is not None]
    out = {}
    for (t0, a), (t, v), (t1, b) in zip(seen, seen[1:], seen[2:]):
        if t - t0 <= 1.5 and t1 - t <= 1.5 and a <= v <= b and b - a <= 30:
            out[t] = v
    return out


def truths(video_id: str) -> dict[float, dict]:
    """For each sampled time of a video, the value each field must show, where a rule settles it."""
    vdir = library.video_dir(video_id)
    records = json.loads((vdir / "hud.json").read_text(encoding="utf-8"))["frames"]
    timeline = json.loads((vdir / "timeline.json").read_text(encoding="utf-8"))
    gold = steady_gold(records)
    out = {}
    for r in records:
        c = r["clean"]
        if c["match"] is None:
            continue
        seg = next((s for m in timeline["matches"] for s in m["segments"] if s["video_start"] <= r["t"] <= s["video_end"]), None)
        if seg is None:
            continue
        if seg.get("frozen"):
            clock = {seg["clock_s"]}
        elif "knots" in seg:
            continue  # played at another speed: game time is known to about a second there, too loosely to vouch for a clock reading
        else:
            slack = seg["offset_err_s"] + 0.05  # the start is known this closely, so near a tick two seconds are possible
            clock = {int(np.floor(c["game_s"] - slack)), int(np.floor(c["game_s"] + slack))}
        out[r["t"]] = {"clock": clock, "score": c["score"], "kda": c["kda"], "gold": gold.get(r["t"])}
    return out


def vouched(digits: list[Digit], field: str, want, box) -> tuple[list[Digit], float] | None:
    """The digits of a field, if at some threshold they spell the value the rules give."""
    if want is None:
        return None
    for thr in THRESHOLDS:
        ds = [d for d in digits if d.conf >= thr]
        got = {"clock": parse_clock, "kda": parse_kda, "gold": parse_gold}[field](ds).v if field != "score" else parse_score(ds, box).v
        if got is not None and (got in want if field == "clock" else got == want):
            return ds, thr
    return None


def hide(img: np.ndarray, i: int, row: Row | None) -> None:
    """Blur row `i` of a sheet: all of it, or with `row` everything outside its field."""
    y = i * ROW_H
    strip = img[y : y + ROW_H]
    soft = cv2.GaussianBlur(strip, (0, 0), 9)
    if row is not None:
        bx, by, bw, bh = row.box
        m = 0.15 * bh
        x0, x1 = int(max((bx - m - row.x0) * row.k, 0)), int(min((bx + bw + m - row.x0) * row.k, SHEET))
        y0, y1 = int(max((by - m - row.y0) * row.k, 0)), int(min((by + bh + m - row.y0) * row.k, ROW_H))
        soft[y0:y1, x0:x1] = strip[y0:y1, x0:x1]
    img[y : y + ROW_H] = soft


def build_video(video_id: str, reader: DigitReader, fps: float = 1.0) -> Counter:
    layout = layout_for(video_id)
    names = [n for n in FIELDS if n in layout.boxes()]
    boxes = [layout.boxes()[n] for n in names]
    truth = truths(video_id)
    golden = GOLDEN / video_id / "labels.json"
    held = [f["t"] for f in json.loads(golden.read_text(encoding="utf-8"))["frames"]] if golden.exists() else []
    img_dir, lab_dir = OUT / "images" / video_id, OUT / "labels" / video_id
    for d in (img_dir, lab_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    stats: Counter = Counter()
    batch: list[tuple[float, np.ndarray]] = []

    def flush() -> None:
        for (t, frame), fields in zip(batch, reader.read([f for _, f in batch], boxes)):
            img, rows = sheet(frame, boxes)
            lines = []
            for i, (name, row) in enumerate(zip(names, rows)):
                ok = vouched(fields[i], name, truth[t][name], row.box)
                stats[f"{name} rows seen"] += truth[t][name] is not None
                if ok is None:
                    hide(img, i, None)
                    continue
                ds, thr = ok
                hide(img, i, row)
                stats[f"{name} rows kept"] += 1
                stats[f"{name} kept only below 0.25"] += thr < 0.25
                for d in ds:
                    cx, cy = (d.x - row.x0) * row.k, i * ROW_H + (d.y - row.y0) * row.k
                    lines.append(f"{d.d} {cx / SHEET:.5f} {cy / SHEET:.5f} {d.w * row.k / SHEET:.5f} {d.h * row.k / SHEET:.5f}")
            if lines:
                cv2.imwrite(str(img_dir / f"{t:08.2f}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                (lab_dir / f"{t:08.2f}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                stats["sheets"] += 1
        batch.clear()

    for t, frame in read_frames(library.source_path(video_id), fps):
        t = round(t * 2) / 2
        if t not in truth or any(abs(t - g) < 1.0 for g in held):
            continue
        batch.append((t, frame))
        if len(batch) == 32:
            flush()
    flush()
    return stats


def build(video_ids: list[str] | None, weights: Path) -> None:
    ids = video_ids or [m.id for m in library.all_videos() if (library.video_dir(m.id) / "hud.json").exists()]
    reader = DigitReader(weights, conf=min(THRESHOLDS))
    for vid in ids:
        s = build_video(vid, reader)
        print(f"{vid}: {s['sheets']} sheets")
        for n in FIELDS:
            print(f"  {n:6} {s[f'{n} rows kept']}/{s[f'{n} rows seen']} rows kept, {s[f'{n} kept only below 0.25']} of them from weak detections")


def train(name: str, without: list[str], epochs: int, base: Path, n_synth: int, seed: int = 5) -> Path:
    """Fine-tune the synthetic-only reader on a mix of synthetic sheets and the vouched-for real ones."""
    from ultralytics import YOLO

    real = [p for d in sorted((OUT / "images").iterdir()) if d.name not in without for p in sorted(d.glob("*.jpg"))]
    synth = sorted((SYNTH / "images" / "train").glob("*.jpg")) + sorted((SYNTH / "images" / "train").glob("*.png"))
    random.Random(seed).shuffle(synth)
    listing = OUT / f"{name}.txt"
    listing.write_text("\n".join(str(p) for p in real + synth[:n_synth]) + "\n", encoding="utf-8")
    spec = OUT / f"{name}.yaml"
    spec.write_text(f"train: {listing}\nval: {SYNTH / 'images' / 'val'}\nnames:\n" + "".join(f"  {i}: '{i}'\n" for i in range(10)), encoding="utf-8")
    print(f"{name}: {len(real)} real sheets (without {without or 'nothing'}) + {min(n_synth, len(synth))} synthetic")
    YOLO(str(base)).train(
        data=str(spec),
        imgsz=SHEET,
        epochs=epochs,
        batch=64,
        device="mps",
        project=str(MODELS),
        name=name,
        exist_ok=True,
        fliplr=0.0,
        flipud=0.0,
        degrees=0.0,
        hsv_h=0.02,
        hsv_s=0.4,
        hsv_v=0.3,
        scale=0.25,
        translate=0.05,
        mosaic=0.0,  # a real sheet's rows belong together; the synthetic ones were already mixed in v1
        erasing=0.0,
        warmup_epochs=1,
        workers=4,
        plots=False,
        verbose=False,
    )
    return MODELS / name / "weights" / "last.pt"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("video_ids", nargs="*")
    b.add_argument("--weights", type=Path, default=WEIGHTS, help="the reader whose detections are checked against the rules")
    t = sub.add_parser("train")
    t.add_argument("--name", required=True)
    t.add_argument("--without", nargs="*", default=[], help="videos to leave out of training")
    t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--base", type=Path, default=SYNTH_WEIGHTS, help="weights to start from (the synthetic-only reader)")
    t.add_argument("--synth", type=int, default=4000, help="how many synthetic sheets to mix in")
    args = ap.parse_args()
    if args.cmd == "build":
        build(args.video_ids, args.weights)
    else:
        print(train(args.name, args.without, args.epochs, args.base, args.synth))


if __name__ == "__main__":
    main()
