"""Identity model: which hero is in a detected avatar crop.

Trained only on synthetic crops. At use time the answer can be limited to the
heroes known to be in the match, which turns a 141-way choice into a 10-way one.

    uv run python -m hok.minimap.identify --scenes 20000 --epochs 8
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from ..paths import KB
from .detector import MODELS
from .synth import identity_crops, load_gallery

CROP = 64
WEIGHTS = MODELS / "minimap_id_v4.pt"


def build_model(n_classes: int) -> nn.Module:
    """ResNet-18 for 64-pixel crops: a 3x3 first layer without stride, so one halving before the blocks.

    A real avatar is about 40 pixels across, so working at 32x32 after the first
    layer loses little and trains four times faster than keeping 64x64.
    """
    m = torchvision.models.resnet18(weights=None)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


def _to_tensor(x: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(x).to(device).permute(0, 3, 1, 2).float().div(255).sub(0.5).div(0.25)


def train(n_scenes: int, epochs: int, seed: int = 0, out: Path = WEIGHTS) -> dict:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    gallery = load_gallery()
    x, y = identity_crops(n_scenes, seed, CROP)
    xv, yv = identity_crops(max(n_scenes // 20, 200), seed + 1, CROP)
    print(f"train crops {len(x)}, val crops {len(xv)}, classes {len(gallery)}", flush=True)

    model = build_model(len(gallery)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=5e-4)
    batch = 256
    steps = epochs * (len(x) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    rng = np.random.default_rng(seed)
    acc = 0.0
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(x))
        total = 0.0
        for i in range(0, len(order) - batch + 1, batch):
            idx = order[i : i + batch]
            xb, yb = _to_tensor(x[idx], device), torch.from_numpy(y[idx]).to(device)
            xb = xb * (1 + 0.2 * (torch.rand(len(idx), 1, 1, 1, device=device) - 0.5))  # brightness
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        acc = accuracy(model, xv, yv, device)
        print(f"epoch {epoch + 1}/{epochs} loss {total / (len(order) // batch):.3f} val acc {acc:.4f}", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    classes = [{"idx": h.idx, "ename": h.ename, "cname": h.cname, "en_name": h.en_name} for h in gallery]
    torch.save({"state": model.state_dict(), "classes": classes, "crop": CROP}, out)
    return {"val_acc": acc, "weights": str(out)}


@torch.no_grad()
def accuracy(model: nn.Module, x: np.ndarray, y: np.ndarray, device: str) -> float:
    model.eval()
    hits = 0
    for i in range(0, len(x), 512):
        pred = model(_to_tensor(x[i : i + 512], device)).argmax(1).cpu().numpy()
        hits += int((pred == y[i : i + 512]).sum())
    return hits / len(x)


def named_since(c: dict) -> str:
    """A class's name today. A hero of the global version whose Chinese name was not known when the model was trained
    was stored under his English one (Fatih); once `kb/heroes.csv` has the name (法提赫), that is what a roster calls
    him, so the class answers to it without the model being trained again."""
    if c["cname"] != c["en_name"]:
        return c["cname"]
    with (KB / "heroes.csv").open(encoding="utf-8", newline="") as f:
        return next((r["cname"] for r in csv.DictReader(f) if r["en_name"] == c["en_name"] and r["cname"]), c["cname"])


class Identifier:
    def __init__(self, weights: Path = WEIGHTS, device: str | None = None):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        ckpt = torch.load(weights, map_location="cpu")
        self.classes = [dict(c, cname=named_since(c)) for c in ckpt["classes"]]
        self.by_name = {c["cname"]: c["idx"] for c in self.classes}
        self.model = build_model(len(self.classes))
        self.model.load_state_dict(ckpt["state"])
        self.model.to(self.device).eval()

    @torch.no_grad()
    def top2(self, crops: np.ndarray, allowed: list[str] | None = None) -> list[list[tuple[str, float]]]:
        """The two most likely heroes for each crop, with probabilities. `allowed` limits the choice."""
        if len(crops) == 0:
            return []
        logits = self.model(_to_tensor(crops, self.device))
        if allowed:
            mask = torch.full((logits.shape[1],), float("-inf"), device=self.device)
            mask[[self.by_name[n] for n in allowed]] = 0
            logits = logits + mask
        conf, idx = logits.softmax(1).topk(min(2, len(allowed) if allowed else 2), dim=1)
        return [
            [(self.classes[i]["cname"], float(c)) for i, c in zip(row_i, row_c)]
            for row_i, row_c in zip(idx.tolist(), conf.tolist())
        ]

    def predict(self, crops: np.ndarray, allowed: list[str] | None = None) -> list[tuple[str, float]]:
        """Hero name and probability for each crop."""
        return [top[0] for top in self.top2(crops, allowed)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=WEIGHTS, help="where to write the weights")
    args = ap.parse_args()
    print(json.dumps(train(args.scenes, args.epochs, args.seed, args.out), ensure_ascii=False))


if __name__ == "__main__":
    main()
