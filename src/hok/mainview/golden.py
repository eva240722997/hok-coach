"""Hand-checked pictures for scoring the main-view hero detector.

    uv run python -m hok.mainview.golden draw --n 80 --seed 7     # pictures at random moments of the held-out sources
    uv run python -m hok.mainview.golden sheets                   # the pictures with their boxes, to look at
    uv run python -m hok.mainview.golden fix <id> --drop 2 --add enemy 800 300 1010 520 --side 1 friendly
    uv run python -m hok.mainview.golden done <id> [<id> ...]     # looked at, the boxes are right
    uv run python -m hok.mainview.golden remove <id> ...          # not a picture of the game being played

The pictures are drawn at random moments, not from the pictures the labelling rule kept: a sheet drawn from
what the rule was sure of would leave out exactly the pictures it gets wrong. The rule's answer is drawn on
each as a first guess and every picture is then looked at; `frames.json` holds only what was checked
(`checked: true`). They are for scoring: `dataset export` leaves out any training picture within a second of
one, and they come from sources that are held out whole anyway.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from .. import frames as F
from ..paths import DATA
from . import bars as B
from . import dataset as D

GOLDEN = DATA / "golden" / "mainview"
FILE = GOLDEN / "frames.json"
PENDING = GOLDEN / "pending.json"  # drawn, not yet looked at


def _load(p: Path) -> list[dict]:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def _save(p: Path, recs: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(recs, ensure_ascii=False, indent=1), encoding="utf-8")


def draw(n: int, seed: int, device: str) -> None:
    from ultralytics import FastSAM

    from .. import library

    rng = random.Random(seed)
    held = [(sid, p) for sid, p in D.sources() if sid in D.HOLDOUT or sid == D.OWN]
    widths = {}
    for sid, _ in held:
        f = D.FRAMES / sid / "found.jsonl"
        if f.exists() and f.read_text().strip():
            widths[sid] = json.loads(f.read_text().splitlines()[0])["W"]
    held = [(sid, p) for sid, p in held if sid in widths]
    model = FastSAM("FastSAM-x.pt")
    (GOLDEN / "images").mkdir(parents=True, exist_ok=True)
    recs = _load(PENDING)
    have = {r["id"] for r in recs} | {r["id"] for r in _load(FILE)}
    for i in range(n):
        sid, path = held[i % len(held)]
        dur = library.probe(path).duration_s
        lo = D.OWN_FROM * dur + 2 if sid == D.OWN else 20.0
        t = round(rng.uniform(lo, dur - 5), 1)
        name = f"{sid}_{int(round(t * 1000)):08d}"
        if name in have:
            continue
        frame = F.frame_at(path, t)
        W = widths[sid]
        found = B.find(frame, W)
        res = model(frame, device=device, imgsz=1280, conf=0.2, iou=0.7, verbose=False)[0]
        props = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
        heroes = []
        for b in found.bars:
            bd = asdict(b)
            body = D.body_under(bd, props, W)
            heroes.append({"side": b.side, "box": [round(v, 1) for v in D.unit_box(bd, body, W, [frame.shape[1], frame.shape[0]])], "by": "rule"})
        cv2.imwrite(str(GOLDEN / "images" / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 93])
        recs.append({"id": name, "source": sid, "t": t, "W": W, "size": [frame.shape[1], frame.shape[0]], "unsure": found.unsure, "heroes": heroes, "checked": False})
        have.add(name)
    _save(PENDING, recs)
    print(f"{len(recs)} pictures wait to be looked at -> {PENDING}")


def _tile(rec: dict, w: int = 960) -> np.ndarray:
    img = cv2.imread(str(GOLDEN / "images" / f"{rec['id']}.jpg"))
    for k, h in enumerate(rec["heroes"]):
        c = {"enemy": (0, 0, 255), "friendly": (0, 220, 0)}.get(h["side"], (0, 255, 255))  # yellow: unclear
        x0, y0, x1, y1 = (int(v) for v in h["box"])
        cv2.rectangle(img, (x0, y0), (x1, y1), c, 3)
        cv2.putText(img, f"{k}:{h['side'][0].upper()}", (x0 + 4, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
    H, Wd = img.shape[:2]
    for x in range(0, Wd, 200):  # a ruler in the picture's own pixels, for adding a box by eye
        cv2.line(img, (x, 0), (x, 14), (255, 255, 255), 2)
        cv2.putText(img, str(x), (x + 3, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    for y in range(200, H, 200):
        cv2.line(img, (0, y), (14, y), (255, 255, 255), 2)
        cv2.putText(img, str(y), (18, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    img = cv2.resize(img, (w, int(w * H / Wd)))
    bar = np.zeros((30, w, 3), np.uint8)
    cv2.putText(bar, f"{rec['id']}  unsure={rec.get('unsure', 0)}" + ("  CHECKED" if rec.get("checked") else ""), (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return np.vstack([bar, img])


def sheets(which: str, per: int) -> None:
    recs = _load(PENDING) if which == "pending" else _load(FILE)
    out = GOLDEN / "review"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob(f"{which}_*.jpg"):
        old.unlink()
    for k in range(0, len(recs), per):
        tiles = [_tile(r) for r in recs[k : k + per]]
        hmax = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
        while len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(out / f"{which}_{k // per:02d}.jpg"), np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles), 2)]), [cv2.IMWRITE_JPEG_QUALITY, 86])
    print(f"{len(recs)} pictures on {(len(recs) + per - 1) // per} sheets -> {out}")


def _find(recs: list[dict], pid: str) -> dict:
    hits = [r for r in recs if r["id"] == pid or r["id"].endswith(pid)]
    if len(hits) != 1:
        raise SystemExit(f"{pid}: {len(hits)} pictures match")
    return hits[0]


def fix(pid: str, drop: list[int], add: list[list[str]], side: list[list[str]], move: list[list[str]], checked: bool = False) -> None:
    path = FILE if checked else PENDING  # `checked`: correct a picture that was already passed
    recs = _load(path)
    r = _find(recs, pid)
    for k, s in side:
        r["heroes"][int(k)]["side"] = s
        r["heroes"][int(k)]["by"] = "hand"
    for k, x0, y0, x1, y1 in move:
        r["heroes"][int(k)]["box"] = [float(x0), float(y0), float(x1), float(y1)]
        r["heroes"][int(k)]["by"] = "hand"
    r["heroes"] = [h for k, h in enumerate(r["heroes"]) if k not in drop]
    for s, x0, y0, x1, y1 in add:
        r["heroes"].append({"side": s, "box": [float(x0), float(y0), float(x1), float(y1)], "by": "hand"})
    _save(path, recs)
    print(pid, "->", [(h["side"], h["box"]) for h in r["heroes"]])


def done(ids: list[str], everything: bool) -> None:
    pending, final = _load(PENDING), _load(FILE)
    take = pending if everything else [_find(pending, i) for i in ids]
    for r in list(take):
        r["checked"] = True
        final.append(r)
        pending.remove(r)
    _save(PENDING, pending)
    _save(FILE, final)
    print(f"{len(final)} checked pictures ({sum(len(r['heroes']) for r in final)} heroes); {len(pending)} still wait")


def remove(ids: list[str]) -> None:
    pending = _load(PENDING)
    for i in ids:
        r = _find(pending, i)
        pending.remove(r)
        (GOLDEN / "images" / f"{r['id']}.jpg").unlink(missing_ok=True)
    _save(PENDING, pending)
    print(f"{len(pending)} pictures wait")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--n", type=int, default=80)
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--device", default="mps")
    s = sub.add_parser("sheets")
    s.add_argument("--which", default="pending", choices=["pending", "checked"])
    s.add_argument("--per", type=int, default=4)
    f = sub.add_parser("fix")
    f.add_argument("id")
    f.add_argument("--drop", type=int, nargs="*", default=[])
    f.add_argument("--add", nargs=5, action="append", default=[], metavar=("SIDE", "X0", "Y0", "X1", "Y1"))
    f.add_argument("--side", nargs=2, action="append", default=[], metavar=("K", "SIDE"))
    f.add_argument("--move", nargs=5, action="append", default=[], metavar=("K", "X0", "Y0", "X1", "Y1"))
    f.add_argument("--checked", action="store_true", help="correct a picture that was already passed")
    o = sub.add_parser("done")
    o.add_argument("ids", nargs="*")
    o.add_argument("--all", action="store_true")
    r = sub.add_parser("remove")
    r.add_argument("ids", nargs="+")
    a = ap.parse_args()
    if a.cmd == "draw":
        draw(a.n, a.seed, a.device)
    elif a.cmd == "sheets":
        sheets(a.which, a.per)
    elif a.cmd == "fix":
        fix(a.id, a.drop, a.add, a.side, a.move, a.checked)
    elif a.cmd == "done":
        done(a.ids, a.all)
    else:
        remove(a.ids)


if __name__ == "__main__":
    main()
