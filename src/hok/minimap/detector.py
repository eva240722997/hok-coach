"""Train the avatar detector: where each hero avatar is, and its team from the ring colour.

    uv run python -m hok.minimap.detector --epochs 30
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ..paths import ROOT
from .synth import DATASET_DIR

MODELS = ROOT / "models"
IMG_SIZE = 480  # a 300 px minimap enlarged, so a 39 px avatar becomes about 62 px


def train(epochs: int, name: str, base: str = "yolo11n.pt", batch: int = 32) -> Path:
    from ultralytics import YOLO

    model = YOLO(base)
    model.train(
        data=str(DATASET_DIR / "data.yaml"),
        imgsz=IMG_SIZE,
        epochs=epochs,
        batch=batch,
        device="mps",
        project=str(MODELS),
        name=name,
        exist_ok=True,
        hsv_h=0.0,  # the team is the ring colour: never shift hue
        hsv_s=0.3,
        hsv_v=0.3,
        fliplr=0.0,
        scale=0.2,
        mosaic=0.5,
        close_mosaic=5,
        workers=4,
        plots=False,
        verbose=False,
    )
    return MODELS / name / "weights" / "best.pt"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--name", default="minimap_det_v4")
    ap.add_argument("--base", default="yolo11n.pt")
    args = ap.parse_args()
    print(train(args.epochs, args.name, args.base))


if __name__ == "__main__":
    main()
