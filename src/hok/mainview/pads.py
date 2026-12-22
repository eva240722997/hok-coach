"""The tablet app's floating buttons, painted onto pictures: for scoring and for training the hero detector.

The aim app (Kill, 清兵, 反打) paints its buttons on the very screen the detector reads, and the player may
park one anywhere -- over an enemy's bar too. These paint the same discs (the app's colours, edge and label)
over heroes' bars in a picture, so that the detector can be scored on heroes half under a button and taught
to find them.

    uv run python -m hok.mainview.pads score [--weights models/<name>/weights/best.pt]
    uv run python -m hok.mainview.pads build      # the training set with buttons over some bars
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

from .detector import DATASET, DEFAULT, GOLDEN, SIDES, HeroDetector, _assign

FONT = Path("/System/Library/Fonts/STHeiti Medium.ttc")
# the app's four looks: body (b, g, r, alpha), edge (b, g, r), edge width in device px (a 2800 px wide screen)
LOOKS = {
    "gold": ((0, 150, 205, 185), (90, 225, 255), 12),
    "green": ((60, 140, 25, 150), (130, 255, 90), 8),
    "red": ((30, 30, 150, 150), (90, 90, 255), 8),
    "plain": ((20, 20, 20, 120), (255, 230, 120), 5),
}
LABELS = ("Kill", "清兵", "反打")
NOTES = ("", "", "技3 双剑", "技2 单剑", "冷却中", "没认出敌人", "位移中", "拖动")
PAD_OF_BAR = 0.27  # a button's radius beside a hero's bar on the tablet: 82 device px, the bar 300


def _text(img: np.ndarray, text: str, x: float, y: float, size: float, colour: tuple[int, int, int]) -> None:
    """Centred text; Chinese needs a real font, which OpenCV has none of."""
    from PIL import Image, ImageDraw, ImageFont

    size = max(6, int(round(size)))
    font = ImageFont.truetype(str(FONT), size) if FONT.exists() else ImageFont.load_default()
    w = int(size * (len(text) + 1)) + 4
    x0, y0 = int(round(x - w / 2)), int(round(y - size))
    x1, y1 = x0 + w, y0 + int(size * 1.6)
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(img.shape[1], x1), min(img.shape[0], y1)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    patch = Image.fromarray(img[cy0:cy1, cx0:cx1][..., ::-1].copy())
    ImageDraw.Draw(patch).text((x - cx0, y - cy0), text, font=font, fill=colour[::-1], anchor="ms")
    img[cy0:cy1, cx0:cx1] = np.asarray(patch)[..., ::-1]


def paint(img: np.ndarray, x: float, y: float, r: float, look: str = "red", label: str = "Kill", note: str = "") -> None:
    """One button on the picture, in place: a see-through disc, its bright edge, the label and a note under it."""
    (b, g, rr, alpha), edge, width = LOOKS[look]
    k = r / 82.0  # device px to this picture's
    x0, y0, x1, y1 = (int(v) for v in (x - r - 8, y - r - 8, x + r + 9, y + r + 9))
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(img.shape[1], x1), min(img.shape[0], y1)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    cut = img[cy0:cy1, cx0:cx1]
    disc = np.zeros(cut.shape[:2], np.uint8)
    cv2.circle(disc, (int(round(x - cx0)), int(round(y - cy0))), int(round(r)), 255, -1, cv2.LINE_AA)
    a = (disc.astype(np.float32) / 255.0 * (alpha / 255.0))[..., None]
    cut[:] = (cut * (1 - a) + np.array([b, g, rr], np.float32) * a).astype(np.uint8)
    cv2.circle(img, (int(round(x)), int(round(y))), int(round(r)), edge, max(1, int(round(width * k))), cv2.LINE_AA)
    _text(img, label, x, y + (2 if note else 16) * k, 44 * k, (255, 255, 255))
    if note:
        _text(img, note, x, y + 40 * k, 24 * k, (90, 190, 255))


def over_bar(box: tuple[float, float, float, float], rng: random.Random) -> tuple[float, float, float]:
    """Where a button would lie to cover a part of this hero's bar: (x, y, r) -- an end of it or its middle,
    from a quarter of the bar to over half of it, sometimes the head under it too."""
    w = box[2] - box[0]
    r = PAD_OF_BAR * w * rng.uniform(0.85, 1.25)
    x = box[0] + rng.uniform(-0.05, 1.05) * w
    y = box[1] + rng.uniform(-0.6, 0.9) * r
    return x, y, r


def cover(img: np.ndarray, boxes: list[tuple[float, float, float, float]], rng: random.Random, share: float = 1.0, stray: int = 0) -> list[tuple[float, float, float]]:
    """Paint a button over `share` of the bars in the picture and `stray` more anywhere; answers where."""
    out = []
    for box in boxes:
        if rng.random() < share:
            out.append(over_bar(box, rng))
    span = max((b[2] - b[0] for b in boxes), default=0.107 * img.shape[1])
    for _ in range(stray):
        r = PAD_OF_BAR * span * rng.uniform(0.85, 1.25)
        out.append((rng.uniform(0, img.shape[1]), rng.uniform(0, img.shape[0]), r))
    for x, y, r in out:
        paint(img, x, y, r, rng.choice(list(LOOKS)), rng.choice(LABELS), rng.choice(NOTES))
    return out


def score(weights: Path, device: str, seed: int, rounds: int) -> dict:
    """The detector on the hand-checked pictures with a button painted over every hero's bar, beside the same
    pictures clean: how many heroes are still found (top of a box of the right side on his bar), and how far
    the found box's middle is from the hand-checked one, in bar widths (the aim takes its place from there)."""
    frames = json.loads((GOLDEN / "frames.json").read_text(encoding="utf-8"))
    det = HeroDetector(weights, device)
    out: dict = {"weights": str(weights), "pictures": len(frames), "rounds": rounds}
    for name in ("clean", "covered"):
        tot = {s: [0, 0] for s in SIDES}
        off: list[float] = []
        extra = 0
        for k in range(rounds if name == "covered" else 1):
            rng = random.Random(seed + k)
            for g in frames:
                img = cv2.imread(str(GOLDEN / "images" / f"{g['id']}.jpg"))
                real = [t for t in g["heroes"] if t["side"] in SIDES]
                if name == "covered":
                    cover(img, [tuple(t["box"]) for t in real], rng)
                found = det.find(img)
                mine = _assign(real, found, 0.5, True)
                extra += len(found) - sum(j is not None for j in mine)
                for t, j in zip(real, mine, strict=True):
                    tot[t["side"]][1] += 1
                    if j is not None and found[j].side == t["side"]:
                        tot[t["side"]][0] += 1
                        w = t["box"][2] - t["box"][0]
                        off.append(abs((found[j].x0 + found[j].x1) / 2 - (t["box"][0] + t["box"][2]) / 2) / w)
        n, right = sum(v[1] for v in tot.values()), sum(v[0] for v in tot.values())
        out[name] = {
            "heroes": n, "found": right, "recall": round(right / max(n, 1), 4),
            "by_side": {s: {"found": v[0], "of": v[1]} for s, v in tot.items()},
            "boxes_left_over": extra,
            "middle_off": {"median": round(float(np.median(off)), 3), "p90": round(float(np.percentile(off, 90)), 3), "over_0.1": round(float(np.mean(np.array(off) > 0.1)), 3)} if off else {},
        }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def build(seed: int, share: float) -> Path:
    """A training set beside the first: every picture of it as it is, and a copy of `share` of those with
    heroes in them with a button over some of the bars (their labels unchanged: the hero is where he was)."""
    rng = random.Random(seed)
    out = DATASET.parent / "mainview_heroes_pads"
    for sub in ("images/train", "labels/train"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    plain = sorted((DATASET / "images" / "train").glob("*.jpg"))
    lines = [str(p) for p in plain]
    made = 0
    for p in plain:
        lab = DATASET / "labels" / "train" / (p.stem + ".txt")
        rows = [r.split() for r in lab.read_text().splitlines() if r.strip()] if lab.exists() else []
        if not rows or rng.random() > share:
            continue
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        boxes = [((float(r[1]) - float(r[3]) / 2) * w, (float(r[2]) - float(r[4]) / 2) * h, (float(r[1]) + float(r[3]) / 2) * w, (float(r[2]) + float(r[4]) / 2) * h) for r in rows]
        cover(img, boxes, rng, share=0.7, stray=rng.choice((0, 1, 1, 2)))
        name = p.stem + "_pad"
        cv2.imwrite(str(out / "images" / "train" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        shutil.copyfile(lab, out / "labels" / "train" / f"{name}.txt")
        lines.append(str(out / "images" / "train" / f"{name}.jpg"))
        made += 1
    (out / "train.txt").write_text("\n".join(lines) + "\n")
    (out / "data.yaml").write_text(f"path: {out}\ntrain: train.txt\nval: {DATASET / 'images' / 'val'}\nnames:\n  0: enemy\n  1: friendly\n")
    # the shorter set for a few epochs on top of a trained model: every picture with buttons and as many plain ones
    half = lines[len(plain):] + random.Random(seed + 1).sample(lines[: len(plain)], min(made, len(plain)))
    (out / "train_half.txt").write_text("\n".join(half) + "\n")
    (out / "data_half.yaml").write_text(f"path: {out}\ntrain: train_half.txt\nval: {DATASET / 'images' / 'val'}\nnames:\n  0: enemy\n  1: friendly\n")
    print(json.dumps({"dir": str(out), "plain": len(plain), "with_buttons": made, "half": len(half)}, ensure_ascii=False))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--weights", type=Path, default=DEFAULT)
    s.add_argument("--device", default="mps")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--rounds", type=int, default=4)
    b = sub.add_parser("build")
    b.add_argument("--seed", type=int, default=11)
    b.add_argument("--share", type=float, default=0.45)
    a = ap.parse_args()
    if a.cmd == "score":
        score(a.weights, a.device, a.seed, a.rounds)
    else:
        build(a.seed, a.share)


if __name__ == "__main__":
    main()
