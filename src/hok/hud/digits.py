"""The HUD digit reader: finds and names every digit in a HUD field.

One small detector (ten classes, 0-9). It is given a 320 x 320 sheet of four rows, one
field per row, each row a strip of the real frame around the field enlarged so its digits
are 35-45 px tall. Icons, "vs", colons and separators are not classes, so they are simply
not reported.

Version 1 is trained on synthetic pictures only (`digits_synth`); on real frames it reads
just above its threshold and misses many K/D/A rows. Version 2, the one in use, is v1
trained on with real rows that the game's rules label (`digits_real`).

    uv run python -m hok.hud.digits train --epochs 40          # v1
    uv run python -m hok.hud.digits_real train --name hud_digits_v2

Reading a whole video is `hok.hud.read`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..frames import Box
from ..paths import ROOT
from .digits_synth import OUT as DATASET_DIR
from .digits_synth import ROW_H, ROWS, SHEET

MODELS = ROOT / "models"
SYNTH_WEIGHTS = MODELS / "hud_digits_v1" / "weights" / "best.pt"  # synthetic rows only
WEIGHTS = MODELS / "hud_digits_v2" / "weights" / "last.pt"  # v1 trained on with rule-labelled real rows (`digits_real`)
FIELD_H = 60  # a field's own height inside its 80 px row


@dataclass(frozen=True)
class Digit:
    d: int
    conf: float
    x: float  # centre, in source-frame pixels
    y: float
    w: float
    h: float


@dataclass(frozen=True)
class Row:
    """How one field was laid into its row: frame x = x0 + sheet x / k, frame y = y0 + (sheet y - row top) / k."""

    box: Box
    x0: float
    y0: float
    k: float


def sheet(frame: np.ndarray, boxes: list[Box]) -> tuple[np.ndarray, list[Row]]:
    """Lay up to four fields of a frame out as the sheet the detector reads.

    Each row is real picture all the way across: the strip around the field with the
    field's height scaled to FIELD_H, so nothing in a row is padding.
    """
    if len(boxes) > ROWS:
        raise ValueError(f"a sheet holds {ROWS} fields")
    H, W = frame.shape[:2]
    out = np.full((SHEET, SHEET, 3), 114, np.uint8)
    rows = []
    for i, (x, y, w, h) in enumerate(boxes):
        k = min(FIELD_H / h, SHEET / w)  # a very wide field is fitted to the row's width instead
        sw, sh = SHEET / k, ROW_H / k  # the source region one row shows
        x0, y0 = x + w / 2 - sw / 2, y + h / 2 - sh / 2
        m = np.array([[k, 0, -x0 * k], [0, k, -y0 * k]], np.float32)
        out[i * ROW_H : (i + 1) * ROW_H] = cv2.warpAffine(frame, m, (SHEET, ROW_H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        rows.append(Row((x, y, w, h), x0, y0, k))
    return out, rows


class DigitReader:
    def __init__(self, weights: Path = WEIGHTS, conf: float = 0.25, device: str = "mps"):
        from ultralytics import YOLO

        if not weights.exists():
            raise FileNotFoundError(f"{weights} not found; train it with `uv run python -m hok.hud.digits train`")
        self.model = YOLO(str(weights))
        self.conf = conf
        self.device = device

    def read(self, frames: list[np.ndarray], boxes: list[Box]) -> list[list[list[Digit]]]:
        """For each frame, for each field box, the digits inside it from left to right."""
        sheets, layouts = zip(*(sheet(f, boxes) for f in frames))
        results = self.model.predict(list(sheets), imgsz=SHEET, conf=self.conf, iou=0.4, device=self.device, verbose=False, agnostic_nms=True)
        out = []
        for res, rows in zip(results, layouts):
            fields: list[list[Digit]] = [[] for _ in rows]
            xywh = res.boxes.xywh.cpu().numpy()
            for (cx, cy, w, h), cls, conf in zip(xywh, res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                i = int(cy // ROW_H)
                if i >= len(rows):
                    continue
                row = rows[i]
                fx, fy = row.x0 + cx / row.k, row.y0 + (cy - i * ROW_H) / row.k
                bx, by, bw, bh = row.box
                if bx <= fx <= bx + bw and by <= fy <= by + bh:  # the strip is wider than the field: keep what is inside it
                    fields[i].append(Digit(int(cls), float(conf), fx, fy, w / row.k, h / row.k))
            out.append([sorted(f, key=lambda d: d.x) for f in fields])
        return out


def train(epochs: int, name: str, base: str = "yolo11n.pt", batch: int = 64) -> Path:
    from ultralytics import YOLO

    model = YOLO(base)
    model.train(
        data=str(DATASET_DIR / "data.yaml"),
        imgsz=SHEET,
        epochs=epochs,
        batch=batch,
        device="mps",
        project=str(MODELS),
        name=name,
        exist_ok=True,
        fliplr=0.0,  # a mirrored 2 is not a 5
        flipud=0.0,
        degrees=0.0,
        hsv_h=0.02,
        hsv_s=0.4,
        hsv_v=0.3,
        scale=0.25,
        translate=0.05,
        mosaic=0.3,
        close_mosaic=5,
        erasing=0.0,
        workers=4,
        plots=False,
        verbose=False,
    )
    return MODELS / name / "weights" / "best.pt"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--name", default="hud_digits_v1")
    t.add_argument("--base", default="yolo11n.pt")
    args = ap.parse_args()
    print(train(args.epochs, args.name, args.base))


if __name__ == "__main__":
    main()
