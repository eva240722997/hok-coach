"""The main-view hero detector: where each hero on the field is, and whose side he is on.

    uv run python -m hok.mainview.detector train --name mainview_det_v4       # from data/datasets/mainview_heroes
    uv run python -m hok.mainview.detector train --name mainview_det_v4 --resume   # a run that was cut short
    uv run python -m hok.mainview.detector score --weights models/<name>/weights/best.pt
    uv run python -m hok.mainview.detector show <video id or file> --at 6:40   # a picture with the boxes drawn

    from hok.mainview.detector import HeroDetector
    heroes = HeroDetector().find(frame)       # [Hero(x0, y0, x1, y1, side, conf), ...]

A hero's box runs from the top of his health bar to his feet, so `Hero.feet` (the middle of the lower edge) is
where he stands on the glass and `Hero.bar` (the middle of the upper edge) is where his bar is. `side` is
"enemy" (red bar) or "friendly" (the player's green bar, a teammate's blue one).

This reads pictures and nothing else. Like every reader here it is made and scored on recorded video.

Training notes. The class is a colour, so the hue is not shifted in augmentation, and pictures are not mirrored
(the level badge is on the bar's left). The model is chosen by its score on the hand-checked pictures
(`data/golden/mainview/`), not by its score on the rule-labelled validation pictures.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..paths import DATA, ROOT, VIDEOS

MODELS = ROOT / "models"
DATASET = DATA / "datasets" / "mainview_heroes"
GOLDEN = DATA / "golden" / "mainview"
# v4 is v3 trained on with the tablet app's buttons painted over bars (`pads`). Its last round, not the one the
# trainer calls best, is the one that scores best on the hand-checked pictures: 172 of 180 heroes found clean
# (v3: 171) and 702 of 720 with a button over the bar (v3: 363), for 3 boxes on nothing (v3: 1).
DEFAULT = MODELS / "mainview_det_v4" / "weights" / "last.pt"
SIDES = ["enemy", "friendly"]


@dataclass
class Hero:
    x0: float
    y0: float
    x1: float
    y1: float
    side: str  # "enemy" or "friendly"
    conf: float

    @property
    def feet(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2, self.y1

    @property
    def bar(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2, self.y0


class HeroDetector:
    def __init__(self, weights: Path | str = DEFAULT, device: str = "mps", imgsz: int = 960, conf: float = 0.35) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.device, self.imgsz, self.conf = device, imgsz, conf

    def find(self, frame: np.ndarray) -> list[Hero]:
        """The heroes in one BGR picture, surest first. An empty list is an answer: nobody is in view."""
        r = self.model.predict(frame, device=self.device, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        out = [Hero(*(float(v) for v in box), side=SIDES[int(c)], conf=float(p)) for box, c, p in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())]
        return one_per_bar(sorted(out, key=lambda h: -h.conf))


def one_per_bar(heroes: list[Hero]) -> list[Hero]:
    """One bar is one hero. The detector may answer twice on one bar, with a short box and a long one, or once
    for each side; the usual clean-up compares whole boxes within a side and lets both through. Of boxes whose
    tops are on the same bar the surest stays. `heroes` come surest first."""
    kept: list[Hero] = []
    for h in heroes:
        depth = HEAD * (h.x1 - h.x0)
        top = _top((h.x0, h.y0, h.x1, h.y1), depth)
        if all(_iou(top, _top((k.x0, k.y0, k.x1, k.y1), depth)) < 0.5 for k in kept):
            kept.append(h)
    return kept


def draw(frame: np.ndarray, heroes: list[Hero]) -> np.ndarray:
    import cv2

    out = frame.copy()
    for h in heroes:
        c = (0, 0, 255) if h.side == "enemy" else (0, 220, 0)
        cv2.rectangle(out, (int(h.x0), int(h.y0)), (int(h.x1), int(h.y1)), c, 2)
        cv2.circle(out, (int(h.feet[0]), int(h.feet[1])), 5, c, -1)
        cv2.putText(out, f"{h.side} {h.conf:.2f}", (int(h.x0), int(h.y0) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
    return out


def train(name: str, base: str, imgsz: int, epochs: int, batch: int, device: str, resume: bool = False, data: Path | None = None, lr0: float | None = None) -> None:
    """Train a detector. `data` is another set's data.yaml (the one with the app's buttons painted over bars,
    `hok.mainview.pads build`); `lr0` a starting rate of one's own, for going on from a trained model with a
    few gentle epochs instead of the rate a fresh run picks."""
    from ultralytics import YOLO

    if resume:  # a run that was cut short goes on after its last whole epoch, with the settings it began with
        YOLO(str(MODELS / name / "weights" / "last.pt")).train(resume=True)
        return
    model = YOLO(base)
    # A named optimizer keeps the trainer's warm-up rate for biases at 0.1 (meant for SGD); the runs before
    # this one let the trainer choose and so had 0.0, and that is kept. (Tried both on v4's first epoch: the
    # same score on the plain pictures either way, 0.864 and 0.871 mAP50 against v3's 0.883.)
    more = {} if lr0 is None else {"optimizer": "AdamW", "lr0": lr0, "warmup_epochs": 1.0, "warmup_bias_lr": 0.0}
    model.train(
        data=str(data or DATASET / "data.yaml"), project=str(MODELS), name=name, exist_ok=True,
        imgsz=imgsz, epochs=epochs, batch=batch, device=device, workers=6, patience=15,
        hsv_h=0.0, hsv_s=0.3, hsv_v=0.3, fliplr=0.0, flipud=0.0, mosaic=1.0, close_mosaic=min(5, max(1, epochs // 3)), scale=0.4, translate=0.15,
        mixup=0.0, erasing=0.0, plots=True, **more,
    )


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


HEAD = 0.35  # the strip of a box that is its bar and the head under it: this share of the box's width, from the top


def _top(box, depth: float) -> tuple[float, float, float, float]:
    return box[0], box[1], box[2], box[1] + depth


def _assign(truth: list[dict], found: list[Hero], iou_min: float, bar: bool) -> list[int | None]:
    """For each hand-checked hero, the detector's box that is his (the best still free), or None.

    `bar`: compare only the tops of the two boxes, the bar and the head under it. A box's top and sides come
    from the bar, which is sharp; its foot is where the body ends, which a leap, a mount or an effect moves.
    """
    used: set[int] = set()
    out: list[int | None] = []
    for t in truth:
        tb = t["box"]
        depth = HEAD * (tb[2] - tb[0])
        best, best_i = None, 0.0
        for j, h in enumerate(found):
            if j in used:
                continue
            fb = (h.x0, h.y0, h.x1, h.y1)
            v = _iou(_top(tb, depth), _top(fb, depth)) if bar else _iou(tb, fb)
            if v > best_i:
                best, best_i = j, v
        if best is not None and best_i >= iou_min:
            used.add(best)
            out.append(best)
        else:
            out.append(None)
    return out


def match(truth: list[dict], found: list[Hero], iou_min: float = 0.5, unclear: list[list[float]] | None = None, bar: bool = False) -> tuple[list[str], int]:
    """Each hand-checked hero takes the best box still free: per hero "right", "wrong" (found, on the wrong
    side) or "missed"; and the number of boxes on nothing. A box left over on a place marked unclear (a hero
    half hidden by a button, a dying one) is not counted: nobody can say whether it is right. With `bar` a
    hero counts as found when the box's top is on his bar, whatever its foot (`_assign`)."""
    mine = _assign(truth, found, iou_min, bar)
    verdicts = ["missed" if j is None else "right" if found[j].side == t["side"] else "wrong" for t, j in zip(truth, mine, strict=True)]
    used = {j for j in mine if j is not None}
    extra = 0
    for j, h in enumerate(found):
        if j in used:
            continue
        box = (h.x0, h.y0, h.x1, h.y1)
        cx, cy = (h.x0 + h.x1) / 2, (h.y0 + h.y1) / 2
        if any((u[0] <= cx <= u[2] and u[1] <= cy <= u[3]) or _iou(u, box) >= 0.3 for u in unclear or []):
            continue
        extra += 1
    return verdicts, extra


def score(weights: Path, device: str, imgsz: int, conf: float) -> dict:
    """The detector against the hand-checked pictures, counted two ways: a hero is found when a box of the
    right side has its top on his bar (`by_bar`), and his whole box is right when it also covers him to the
    feet (`by_box`, IoU 0.5). `feet_off` is how far the foot of a found hero's box is from the hand-checked
    one, in box widths."""
    import cv2

    frames = json.loads((GOLDEN / "frames.json").read_text(encoding="utf-8"))
    det = HeroDetector(weights, device, imgsz, conf)
    out: dict = {
        "weights": str(weights),
        "pictures": len(frames),
        "pictures_without_heroes": sum(not any(t["side"] in SIDES for t in g["heroes"]) for g in frames),
        "heroes": sum(t["side"] in SIDES for g in frames for t in g["heroes"]),
    }
    answers = []
    for g in frames:
        img = cv2.imread(str(GOLDEN / "images" / f"{g['id']}.jpg"))
        answers.append(det.find(img))
    feet: list[float] = []
    for name, bar in (("by_bar", True), ("by_box", False)):
        tot = {s: {"right": 0, "wrong": 0, "missed": 0} for s in SIDES}
        by_source: dict[str, list[int]] = {}
        extra = 0
        for g, found in zip(frames, answers, strict=True):
            real = [t for t in g["heroes"] if t["side"] in SIDES]
            verdicts, e = match(real, found, unclear=[t["box"] for t in g["heroes"] if t["side"] == "unclear"], bar=bar)
            extra += e
            src = by_source.setdefault(g["source"], [0, 0, 0])  # right, heroes, boxes on nothing
            src[1] += len(real)
            src[2] += e
            for t, v in zip(real, verdicts, strict=True):
                tot[t["side"]][v] += 1
                src[0] += v == "right"
            if bar:
                for t, j in zip(real, _assign(real, found, 0.5, True), strict=True):
                    if j is not None:
                        feet.append(abs(found[j].y1 - t["box"][3]) / (t["box"][2] - t["box"][0]))
        n = sum(sum(v.values()) for v in tot.values())
        right = sum(v["right"] for v in tot.values())
        wrong = sum(v["wrong"] for v in tot.values())
        out[name] = {
            "found_right_side": right,
            "recall": round(right / max(n, 1), 4),
            "boxes_on_nothing": extra,
            "precision": round(right / max(right + extra + wrong, 1), 4),
            "by_side": {s: {"right": v["right"], "wrong_side": v["wrong"], "missed": v["missed"]} for s, v in tot.items()},
            "by_source": {k: {"right": v[0], "heroes": v[1], "boxes_on_nothing": v[2]} for k, v in sorted(by_source.items())},
        }
    if feet:
        out["feet_off"] = {"median": round(float(np.median(feet)), 3), "p90": round(float(np.percentile(feet, 90)), 3), "within_0.25": round(float(np.mean(np.array(feet) <= 0.25)), 3)}
    out |= {"conf": conf, "imgsz": imgsz}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--name", required=True, help="a new name: a run writes over the model of the same name")
    t.add_argument("--base", default="yolo11s.pt")
    t.add_argument("--imgsz", type=int, default=960)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--device", default="mps")
    t.add_argument("--resume", action="store_true", help="go on with a run of this name that was cut short")
    t.add_argument("--data", type=Path, default=None, help="another training set's data.yaml (default: the plain one)")
    t.add_argument("--lr0", type=float, default=None, help="a starting rate of one's own (going on from a trained model)")
    s = sub.add_parser("score")
    s.add_argument("--weights", type=Path, default=DEFAULT)
    s.add_argument("--device", default="mps")
    s.add_argument("--imgsz", type=int, default=960)
    s.add_argument("--conf", type=float, default=0.35)
    w = sub.add_parser("show")
    w.add_argument("video")
    w.add_argument("--at", required=True, help="m:ss or seconds of video time")
    w.add_argument("--weights", type=Path, default=DEFAULT)
    w.add_argument("--out", type=Path, default=Path("mainview_show.jpg"))
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.name, a.base, a.imgsz, a.epochs, a.batch, a.device, a.resume, a.data, a.lr0)
    elif a.cmd == "score":
        score(a.weights, a.device, a.imgsz, a.conf)
    else:
        import cv2

        from .. import frames as F

        src = Path(a.video) if Path(a.video).exists() else VIDEOS / a.video / "source.mp4"
        parts = [float(p) for p in a.at.split(":")]
        at = parts[0] * 60 + parts[1] if len(parts) == 2 else parts[0]
        frame = F.frame_at(src, at)
        heroes = HeroDetector(a.weights).find(frame)
        cv2.imwrite(str(a.out), draw(frame, heroes))
        for h in heroes:
            print(f"{h.side:8s} conf {h.conf:.2f}  box ({h.x0:.0f}, {h.y0:.0f})-({h.x1:.0f}, {h.y1:.0f})  feet ({h.feet[0]:.0f}, {h.feet[1]:.0f})")
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
