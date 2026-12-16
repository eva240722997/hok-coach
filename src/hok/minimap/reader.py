"""Read a minimap crop: where each hero avatar is, whose team it is, and which hero.

Two models, both trained on synthetic scenes: the detector finds avatars and
tells the team from the ring colour; the identity model names the hero. When
the ten heroes of the match are known, pass them as `allowed`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .detector import IMG_SIZE, MODELS
from .identify import CROP, WEIGHTS, Identifier
from .synth import TEAMS, crop_avatar

DET_WEIGHTS = MODELS / "minimap_det_v4" / "weights" / "best.pt"  # scores: docs/ARCHITECTURE.md section 8
Roster = list[str] | dict[str, list[str]] | None


@dataclass
class Avatar:
    team: str  # ally, enemy or self
    cx: float  # box in the minimap crop, 0-1
    cy: float
    w: float
    h: float
    conf: float  # detector confidence
    hero: str | None = None
    hero_conf: float = 0.0
    hero_alt: str | None = None  # second choice, for review

    def to_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


class MinimapReader:
    def __init__(
        self,
        det_weights: Path = DET_WEIGHTS,
        id_weights: Path | None = WEIGHTS,
        conf: float = 0.4,
        device: str = "mps",
    ):
        from ultralytics import YOLO

        self.det = YOLO(str(det_weights))
        self.ident = Identifier(id_weights, device) if id_weights and Path(id_weights).exists() else None
        self.conf = conf
        self.device = device

    def read(self, crops: list[np.ndarray], allowed: Roster = None) -> list[list[Avatar]]:
        """Avatars in each BGR minimap crop.

        `allowed` limits the hero choice: a list of names, or per team
        `{"ally": [...], "enemy": [...], "self": [...]}` when the sides are known.
        """
        out: list[list[Avatar]] = []
        for i in range(0, len(crops), 64):
            batch = crops[i : i + 64]
            results = self.det.predict(
                batch, imgsz=IMG_SIZE, conf=self.conf, iou=0.7, agnostic_nms=True, device=self.device, verbose=False
            )
            for img, res in zip(batch, results):
                boxes = res.boxes
                avatars = [
                    Avatar(TEAMS[int(c)], *[float(v) for v in xywhn], float(p))
                    for xywhn, c, p in zip(boxes.xywhn.cpu().numpy(), boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy())
                ]
                if self.ident and avatars:
                    for team in TEAMS if isinstance(allowed, dict) else [None]:
                        group = [a for a in avatars if team is None or a.team == team]
                        if not group:
                            continue
                        names = allowed.get(team) if team else allowed
                        faces = np.stack([crop_avatar(img, a.cx, a.cy, a.w, a.h, size=CROP) for a in group])
                        for a, top in zip(group, self.ident.top2(faces, names)):
                            a.hero, a.hero_conf = top[0]
                            a.hero_alt = top[1][0] if len(top) > 1 else None
                out.append(avatars)
        return out
