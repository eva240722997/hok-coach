"""Draw kb/heroes.csv as one picture, so a person can check every name against its face.

    uv run python -m hok.minimap.names        # writes data/assets/minimap/hero_names.png

One cell per row: the mainland avatar, the global icon where that is another
picture, the Chinese name and the English name. A hero that exists only on the
global version is marked, with the mainland hero whose skills it has. A row
without any picture is drawn as an empty cell, so it is seen to be missing.
"""

from __future__ import annotations

import csv

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..paths import ASSETS, KB
from .synth import CJK_FONTS

OUT = ASSETS / "minimap" / "hero_names.png"
CELL_W, CELL_H, FACE, COLS = 190, 138, 84, 10


def _font(px: int) -> ImageFont.FreeTypeFont:
    for path in CJK_FONTS:
        try:
            return ImageFont.truetype(path, px)
        except OSError:
            continue
    return ImageFont.load_default()


def draw() -> np.ndarray:
    with (KB / "heroes.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    by_id = {r["ename"]: r for r in rows if r["ename"]}
    sheet = Image.new("RGB", (CELL_W * COLS, CELL_H * -(-len(rows) // COLS)), (18, 18, 18))
    d = ImageDraw.Draw(sheet)
    for i, r in enumerate(rows):
        x, y = (i % COLS) * CELL_W, (i // COLS) * CELL_H
        key = r["ename"] or "global_" + r["en_name"].lower()
        paths = [ASSETS / "official" / "avatars" / f"{key}.jpg", ASSETS / "global" / "icons" / f"{key}.jpg"]
        for k, p in enumerate(p for p in paths if p.exists()):
            sheet.paste(Image.open(p).convert("RGB").resize((FACE, FACE), Image.LANCZOS), (x + 6 + k * (FACE + 4), y + 4))
        if not any(p.exists() for p in paths):
            d.rectangle((x + 6, y + 4, x + 6 + FACE, y + 4 + FACE), outline=(120, 60, 60))
            d.text((x + 14, y + 36), "no picture", font=_font(13), fill=(200, 110, 110))
        d.text((x + 6, y + FACE + 8), r["cname"] or "(中文名未知)", font=_font(16), fill=(255, 255, 255) if r["cname"] else (200, 110, 110))
        d.text((x + 6, y + FACE + 28), r["en_name"] or "-", font=_font(13), fill=(150, 210, 255))
        if r["global_art"] in ("only global", "no picture yet"):
            kit = by_id.get(r.get("kit_of", ""), {}).get("cname")
            d.text((x + 100, y + FACE + 28), "仅国际服" + (f" ={kit}技能" if kit else ""), font=_font(11), fill=(255, 200, 90))
    return np.asarray(sheet)


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(draw()).save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
