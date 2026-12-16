"""Synthetic training pictures for the HUD digit reader.

The reader looks at a 320 x 320 sheet of four rows, one HUD field per row (see
`digits.sheet`). The pictures made here have the same shape: each row is a strip cut from a
real video frame with text drawn on it in a random font, colour and size. Every digit gets
a box and a class; colons, commas, "vs", letters and icon-like symbols are drawn too and
left unlabelled, so the detector learns to pass over them.

No game font is needed: the HUD uses plain sans-serif digits, and some forty system fonts
in several weights cover that. Whether it is enough is decided on real frames
(`hok.hud.score`), never on these pictures.

    uv run python -m hok.hud.digits_synth --n 8000

Backgrounds come from the keyframes of the library videos, so run `hok prep` first.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..paths import DATA, VIDEOS

OUT = DATA / "datasets" / "hud_digits"
SHEET = 320
ROWS = 4
ROW_H = SHEET // ROWS

_SYS = Path("/System/Library/Fonts")
_SUP = _SYS / "Supplemental"
# (file, face indices to try). Mostly sans-serif; a few others so the reader does not lean on one look.
FONT_FILES: list[tuple[Path, range]] = [
    (_SUP / "Arial.ttf", range(1)),
    (_SUP / "Arial Bold.ttf", range(1)),
    (_SUP / "Arial Narrow.ttf", range(1)),
    (_SUP / "Arial Narrow Bold.ttf", range(1)),
    (_SUP / "Arial Rounded Bold.ttf", range(1)),
    (_SUP / "Arial Black.ttf", range(1)),
    (_SUP / "DIN Alternate Bold.ttf", range(1)),
    (_SUP / "DIN Condensed Bold.ttf", range(1)),
    (_SUP / "Futura.ttc", range(5)),
    (_SUP / "GillSans.ttc", range(6)),
    (_SUP / "Impact.ttf", range(1)),
    (_SUP / "Tahoma.ttf", range(1)),
    (_SUP / "Tahoma Bold.ttf", range(1)),
    (_SUP / "Trebuchet MS.ttf", range(1)),
    (_SUP / "Trebuchet MS Bold.ttf", range(1)),
    (_SUP / "Verdana.ttf", range(1)),
    (_SUP / "Verdana Bold.ttf", range(1)),
    (_SUP / "PTSans.ttc", range(6)),
    (_SUP / "Skia.ttf", range(1)),
    (_SUP / "Krungthep.ttf", range(1)),
    (_SUP / "Silom.ttf", range(1)),
    (_SUP / "Thonburi.ttc", range(3)),
    (_SUP / "Rockwell.ttc", range(2)),
    (_SYS / "Avenir.ttc", range(12)),
    (_SYS / "Avenir Next.ttc", range(12)),
    (_SYS / "Avenir Next Condensed.ttc", range(12)),
    (_SYS / "Helvetica.ttc", range(6)),
    (_SYS / "HelveticaNeue.ttc", range(14)),
    (_SYS / "Geneva.ttf", range(1)),
    (_SYS / "SFNS.ttf", range(1)),
    (_SYS / "SFCompact.ttf", range(1)),
    (_SYS / "SFNSRounded.ttf", range(1)),
    (_SYS / "SFNSMono.ttf", range(1)),
    (_SYS / "Menlo.ttc", range(4)),
    (_SYS / "LucidaGrande.ttc", range(2)),
    (_SYS / "Optima.ttc", range(4)),
]
SYMBOL_FILE = _SYS / "Apple Symbols.ttf"
SYMBOL_RANGES = [(0x2190, 0x21FF), (0x25A0, 0x25FF), (0x2600, 0x26FF), (0x2700, 0x27BF)]  # arrows, shapes, signs, dingbats

# Colours seen on the HUD (RGB): white clock and K/D/A, blue and red score, pale-yellow gold, red and grey countdowns.
COLOURS = [(255, 255, 255), (235, 240, 245), (215, 225, 235), (70, 160, 250), (110, 190, 255), (235, 70, 70), (250, 110, 100), (245, 225, 165), (250, 235, 190), (255, 215, 90), (120, 230, 120), (170, 175, 185)]


def _faces() -> list[tuple[Path, int]]:
    out = []
    for path, indices in FONT_FILES:
        if not path.exists():
            continue
        for i in indices:
            try:
                f = ImageFont.truetype(str(path), 40, index=i)
            except OSError:
                break
            name = " ".join(f.getname()).lower()
            if "italic" in name or "oblique" in name:
                continue  # the HUD never slants its digits
            if f.getlength("0") > 0:
                out.append((path, i))
    return out


def _symbols() -> list[str]:
    """Characters the symbol font really draws (a missing one comes out as an empty box)."""
    if not SYMBOL_FILE.exists():
        return []
    font = ImageFont.truetype(str(SYMBOL_FILE), 32)
    missing = bytes(font.getmask("\uffff"))  # what the font draws for a character it does not have
    out = []
    for lo, hi in SYMBOL_RANGES:
        for c in range(lo, hi + 1):
            mask = bytes(font.getmask(chr(c)))
            if mask and mask != missing and any(mask):
                out.append(chr(c))
    return out


def _backgrounds() -> list[np.ndarray]:
    frames = [cv2.imread(str(p)) for p in sorted(VIDEOS.glob("*/keyframes/*.jpg"))]
    frames = [f for f in frames if f is not None]
    if not frames:
        raise FileNotFoundError(f"no keyframes under {VIDEOS}; run `uv run hok prep --all` first")
    return frames


class Maker:
    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.faces = _faces()
        self.symbols = _symbols()
        self.bgs = _backgrounds()

    # ---- pieces ----

    def _strip(self) -> Image.Image:
        """A 320 x 80 background: a piece of a real frame, sometimes dimmed like a HUD panel."""
        r = self.rng
        bg = r.choice(self.bgs)
        h, w = bg.shape[:2]
        ch = r.randint(28, 110)  # the source height one row covers; HUD fields are 30-60 px tall in a 1080p frame
        cw = ch * SHEET // ROW_H
        x, y = r.randint(0, w - cw), r.randint(0, h - ch)
        strip = cv2.resize(bg[y : y + ch, x : x + cw], (SHEET, ROW_H), interpolation=cv2.INTER_CUBIC)
        if r.random() < 0.55:  # the dark see-through panel most HUD numbers sit on
            k = r.uniform(0.15, 0.6)
            strip = (strip * k + np.array(r.choice([(20, 20, 20), (40, 30, 20), (15, 25, 35)])) * (1 - k)).astype(np.uint8)
        if r.random() < 0.15:  # a plain flat backdrop now and then
            strip[:] = r.randint(10, 90)
        return Image.fromarray(strip[..., ::-1])

    def _text_plan(self) -> list[tuple[str, str]]:
        """What one row says, as (text, role) pieces; role picks the colour and whether it is small."""
        r = self.rng
        kind = r.choices(["clock", "score", "kda", "number", "frac", "decimal", "words", "empty"], [14, 14, 16, 28, 6, 6, 6, 10])[0]
        if kind == "clock":
            return [(f"{r.randint(0, 39):02d}", "a"), (r.choice([":", ":", ":", "."]), "a"), (f"{r.randint(0, 59):02d}", "a")]
        if kind == "score":
            return [(str(r.randint(0, 45)), "blue"), (" ", "a"), (r.choice(["vs", "VS", "vs"]), "small"), (" ", "a"), (str(r.randint(0, 45)), "red")]
        if kind == "kda":
            plan: list[tuple[str, str]] = []
            for _ in range(3):
                plan += [("?", "icon"), (str(r.choice([r.randint(0, 9), r.randint(0, 9), r.randint(10, 30)])), "a"), (" ", "a")]
            return plan + [("?", "icon")]
        if kind == "number":
            v = r.choice([r.randint(0, 9), r.randint(0, 99), r.randint(0, 999), r.randint(0, 9999), r.randint(0, 99999)])
            s = f"{v:,}" if r.random() < 0.3 else str(v)
            pre = [("?", "icon"), (" ", "a")] if r.random() < 0.25 else []
            return pre + [(s, "a")]
        if kind == "frac":
            a, b = r.randint(0, 9999), r.randint(100, 60000)
            return [(f"{min(a, b):,}", "a"), ("/", "a"), (f"{b:,}", "a")]
        if kind == "decimal":
            return [(f"{r.uniform(0, 9.9):.1f}", "a")]
        if kind == "words":
            return [(r.choice(["FPS", "Recall", "Recovery", "Slow", "Damage", "ms", "Lvl", "vs", "g", "Ally:"]), "a"), (" ", "a"), (str(r.randint(0, 120)), "a"), (r.choice(["", "ms", "s", " g", "/2"]), "a")]
        return []

    def _draw_row(self, strip: Image.Image) -> list[tuple[int, float, float, float, float]]:
        """Draw one row's text onto `strip`; returns (digit, x0, y0, x1, y1) in strip pixels."""
        r = self.rng
        plan = self._text_plan()
        if not plan:
            return []
        path, index = r.choice(self.faces)
        small_k, icon_k = r.uniform(0.5, 0.75), r.uniform(0.7, 1.0)
        base_col = r.choice(COLOURS)
        role_col = {
            "a": base_col,
            "blue": r.choice([(70, 160, 250), (110, 190, 255), (90, 175, 245)]),
            "red": r.choice([(235, 70, 70), (250, 110, 100), (225, 60, 80)]),
            "small": r.choice([(255, 255, 255), (220, 225, 235), base_col]),
            "icon": r.choice([(255, 255, 255), (220, 225, 235), base_col]),
        }
        icon_ok = bool(self.symbols)
        pieces = [((r.choice(self.symbols) if icon_ok else "*") if role == "icon" else ch, role) for text, role in plan for ch in text]
        track_k = r.uniform(-0.04, 0.12)

        size = r.randint(26, 70)  # digit height comes out near 0.7 of this
        while True:  # shrink until the row holds the text
            fonts = {
                "a": ImageFont.truetype(str(path), size, index=index),
                "small": ImageFont.truetype(str(path), max(10, int(size * small_k)), index=index),
                "icon": ImageFont.truetype(str(SYMBOL_FILE if icon_ok else path), max(10, int(size * icon_k))),
            }
            font_of = lambda role: fonts.get(role, fonts["a"])  # noqa: E731
            advances = [font_of(role).getlength(ch) + track_k * size for ch, role in pieces]
            if sum(advances) <= SHEET - 8 or size <= 14:
                break
            size = max(14, int(size * (SHEET - 8) / sum(advances)) - 1)

        stroke = r.choice([0, 0, 0, 1, 1, 2]) if size >= 24 else r.choice([0, 0, 1])
        stroke_fill = tuple(r.randint(0, 50) for _ in range(3))
        shadow = r.random() < 0.4
        opacity = int(255 * r.uniform(0.75, 1.0))
        x = r.uniform(4, max(4.0, SHEET - 4 - sum(advances)))
        base = r.uniform(max(size * 0.8, ROW_H * 0.45), ROW_H - 4) if size * 0.8 < ROW_H - 4 else ROW_H - 3
        under = np.asarray(strip.convert("L"))[int(max(0, base - size * 0.7)) : int(base) + 1, int(x) : int(x + sum(advances)) + 1]
        if under.size and abs(float(under.mean()) - float(np.dot(base_col, (0.299, 0.587, 0.114)))) < 70:
            stroke, stroke_fill, shadow, opacity = max(stroke, 2 if size >= 24 else 1), (0, 0, 0), True, 255
        layer = Image.new("RGBA", strip.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        boxes = []
        for (ch, role), adv in zip(pieces, advances):
            f = font_of(role)
            if ch != " ":
                if shadow:
                    d.text((x + 2, base + 2), ch, font=f, fill=(0, 0, 0, int(opacity * 0.7)), anchor="ls")
                d.text((x, base), ch, font=f, fill=(*role_col[role], opacity), anchor="ls", stroke_width=stroke, stroke_fill=(*stroke_fill, opacity))
                if ch.isdigit() and role not in ("icon", "small"):
                    left, top, right, bottom = f.getbbox(ch, anchor="ls", stroke_width=stroke)
                    boxes.append((int(ch), x + left, base + top, x + right, base + bottom))
            x += adv
        if r.random() < 0.5:
            layer = layer.filter(ImageFilter.GaussianBlur(r.uniform(0.3, 1.1)))
        strip.paste(layer, (0, 0), layer)
        return boxes

    def _degrade(self, strip: np.ndarray) -> np.ndarray:
        """What a small HUD field goes through: video compression at its real size, then enlargement."""
        r = self.rng
        k = r.uniform(1.3, 2.8)
        small = cv2.resize(strip, (max(8, int(SHEET / k)), max(4, int(ROW_H / k))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, r.randint(30, 90)])
        small = cv2.imdecode(buf, 1)
        return cv2.resize(small, (SHEET, ROW_H), interpolation=r.choice([cv2.INTER_CUBIC, cv2.INTER_LINEAR, cv2.INTER_LANCZOS4]))

    # ---- one picture ----

    def sheet(self) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]]:
        rows, labels = [], []
        for i in range(ROWS):
            strip = self._strip()
            boxes = self._draw_row(strip)
            rows.append(self._degrade(np.asarray(strip.convert("RGB"))[..., ::-1].copy()))
            for cls, x0, y0, x1, y1 in boxes:
                x0, x1 = max(0.0, x0), min(float(SHEET), x1)
                y0, y1 = max(0.0, y0), min(float(ROW_H), y1)
                if x1 - x0 < 3 or y1 - y0 < 6:
                    continue
                labels.append((cls, (x0 + x1) / 2 / SHEET, (y0 + y1) / 2 / SHEET + i / ROWS, (x1 - x0) / SHEET, (y1 - y0) / SHEET))
        return np.vstack(rows), labels


def build(n_train: int, n_val: int, seed: int = 11) -> Path:
    for split, n, s in (("train", n_train, seed), ("val", n_val, seed + 1)):
        img_dir, lab_dir = OUT / "images" / split, OUT / "labels" / split
        for d in (img_dir, lab_dir):
            d.mkdir(parents=True, exist_ok=True)
            for old in d.iterdir():
                old.unlink()
        maker = Maker(s)
        for i in range(n):
            img, labels = maker.sheet()
            cv2.imwrite(str(img_dir / f"{i:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (lab_dir / f"{i:05d}.txt").write_text("".join(f"{c} {x:.5f} {y:.5f} {w:.5f} {h:.5f}\n" for c, x, y, w, h in labels))
    (OUT / "data.yaml").write_text(f"path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n" + "".join(f"  {i}: '{i}'\n" for i in range(10)))
    return OUT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=8000, help="training pictures")
    ap.add_argument("--val", type=int, default=600)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    out = build(args.n, args.val, args.seed)
    print(f"{args.n} + {args.val} pictures -> {out}")


if __name__ == "__main__":
    main()
