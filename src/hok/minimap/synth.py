"""Synthetic minimap scenes with exact labels.

A scene is a real minimap background with hero avatars pasted on it the way the
game draws them: the hero's default avatar in a circle, with a ring whose colour
says ally, enemy or self. Sizes and ring colours were measured on real 1080p
footage (avatar diameter about 13% of the minimap width).

On top of that the generator imitates what real videos do to a minimap, taken
from real examples: different map colouring, the two dragon pits swapped (blue
or red side), avatars cut by the minimap edge, respawn countdown numbers, skill
range circles, pings and signal icons, video watermarks, a shop popup or a
scoreboard portrait covering part of the map, cropped edges, blur and compression.

    uv run python -m hok.minimap.synth --train 6000 --val 500
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..paths import ASSETS, DATA, KB
from .background import BG_DIR

TEAMS = ["ally", "enemy", "self"]
# Ring colours seen in real footage, BGR. A sprite's ring is a blend of two of its team's colours.
RING_BGR = {
    "ally": [(215, 180, 140), (235, 215, 190), (225, 170, 160), (220, 200, 120)],
    "enemy": [(70, 60, 205), (60, 90, 225), (110, 90, 215)],
    "self": [(105, 190, 100), (90, 210, 170), (120, 165, 122)],
}
# Some enemy rings are purple or pink instead of red (two of about thirty in the user's
# screenshots, colours measured there). The user reads them as red: enemy.
ENEMY_MAGENTA_BGR = [(180, 110, 190), (170, 135, 200), (205, 120, 225)]
MAGENTA_P = 0.12
# One real avatar (铠, in the user's screenshots) was the mirror image of the official
# picture, and the identity model could not read it. Why the game showed it so is not known.
MIRROR_P = 0.15
AVATAR_FRAC = 0.129  # avatar diameter / minimap width, measured
MIN_VISIBLE = 0.25  # avatars hidden more than this (by others, the edge or a popup) get no label
DATASET_DIR = DATA / "datasets" / "minimap_det"
CJK_FONTS = ["/System/Library/Fonts/STHeiti Medium.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc"]
WATERMARKS = ["游戏解说", "王者教学", "bilibili", "国服打野", "巅峰赛", "抖音号", "小铭解说", "HoK", "上分攻略"]
# Lanes as polylines in minimap coordinates (0-1, origin top-left), for minion waves.
LANES = [
    [(0.06, 0.90), (0.06, 0.08), (0.92, 0.06)],
    [(0.10, 0.90), (0.90, 0.10)],
    [(0.10, 0.94), (0.93, 0.94), (0.94, 0.10)],
]


@dataclass
class Hero:
    idx: int  # class index used by the identity model
    ename: int  # official hero id; 0 for a hero that only exists on the global server
    cname: str
    en_name: str
    imgs: list[np.ndarray]  # BGR avatars: the CN default, plus the global icon where it is drawn differently


@dataclass
class Label:
    team: int
    hero: int
    cx: float  # box, normalised to the image size and clipped to it
    cy: float
    w: float
    h: float
    visible: float
    face_hidden: bool = False  # a ping marker covers the face; the ring still shows


def load_gallery() -> list[Hero]:
    """One class per row of kb/heroes.csv, in file order, with every avatar that hero can show.

    Pictures per hero: the official avatar, the global icon where it differs, and
    anything named `<hero id>_*` in data/assets/minimap/variants/. A hero of the
    global version that has a mainland hero's skills under another name and
    face (column `kit_of`) is a class of its own.
    """
    gallery = []
    with (KB / "heroes.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["global_art"] == "no picture yet":
                continue  # known to exist, but there is nothing to train a class from
            if row["ename"]:
                key, name = row["ename"], row["cname"]
                paths = [ASSETS / "official" / "avatars" / f"{key}.jpg", ASSETS / "global" / "icons" / f"{key}.jpg"]
            else:
                key, name = "global_" + row["en_name"].lower(), row["cname"] or row["en_name"]
                paths = [ASSETS / "global" / "icons" / f"{key}.jpg"]
            paths += sorted((ASSETS / "minimap" / "variants").glob(f"{key}_*"))  # extra pictures, e.g. real crops
            imgs = [img for img in (cv2.imread(str(p)) for p in paths if p.exists()) if img is not None]
            if not imgs:
                raise FileNotFoundError(f"no avatar for {name} ({key})")
            gallery.append(Hero(len(gallery), int(row["ename"] or 0), name, row["en_name"], imgs))
    names = [h.cname for h in gallery]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ValueError(f"kb/heroes.csv lists a hero more than once: {twice}")
    return gallery


def load_backgrounds() -> list[np.ndarray]:
    paths = sorted(BG_DIR.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"no backgrounds in {BG_DIR}; run hok.minimap.background first")
    return [cv2.imread(str(p)) for p in paths]


def render_sprite(avatar: np.ndarray, team: str, diameter: int, rng: np.random.Generator) -> np.ndarray:
    """BGRA sprite of the avatar in its team ring, `diameter` pixels across."""
    ss = 4  # draw large, then shrink, for smooth edges
    size = diameter * ss
    c = size / 2
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.hypot(xx + 0.5 - c, yy + 0.5 - c)

    palette = ENEMY_MAGENTA_BGR if team == "enemy" and rng.random() < MAGENTA_P else RING_BGR[team]
    if rng.random() < MIRROR_P:
        avatar = avatar[:, ::-1]
    a, b = palette[rng.integers(len(palette))], palette[rng.integers(len(palette))]
    t = rng.random()
    ring = np.clip(np.array(a, np.float32) * t + np.array(b, np.float32) * (1 - t) + rng.normal(0, 8, 3), 0, 255)
    sprite = np.zeros((size, size, 4), np.float32)
    sprite[..., :3] = ring
    sprite[..., 3] = (r <= c - 1) * 255

    ring_w = size * rng.uniform(0.055, 0.09)
    if rng.random() < 0.15:  # some rings have a pale outer edge
        sprite[r > c - 1 - ring_w * 0.35, :3] = (235, 235, 240)
    inner_r = c - 1 - ring_w
    zoom = rng.uniform(1.0, 1.18)
    h, w = avatar.shape[:2]
    cw = int(w / zoom)
    x0 = int(np.clip((w - cw) / 2 + rng.uniform(-0.04, 0.04) * w, 0, w - cw))
    y0 = int(np.clip((h - cw) / 2 + rng.uniform(-0.04, 0.04) * h, 0, h - cw))
    face = cv2.resize(avatar[y0 : y0 + cw, x0 : x0 + cw], (size, size), interpolation=cv2.INTER_CUBIC)
    scale = inner_r / c  # the face fills the inner circle
    m = np.float32([[scale, 0, c * (1 - scale)], [0, scale, c * (1 - scale)]])
    face = cv2.warpAffine(face, m, (size, size), flags=cv2.INTER_AREA)
    inside = r <= inner_r
    sprite[inside, :3] = face[inside]
    return cv2.resize(sprite, (diameter, diameter), interpolation=cv2.INTER_AREA)


def _theme(bg: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Recolour the map, and sometimes swap the two dragon pits as the other side sees them."""
    if rng.random() < 0.35:
        bg = cv2.flip(cv2.transpose(bg), -1)  # mirror about the base-to-base diagonal
    hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-8, 8)) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.6, 1.5), 0, 255)
    v = (hsv[..., 2] / 255) ** rng.uniform(0.6, 1.5)
    v = (v - 0.5) * rng.uniform(0.8, 1.3) + 0.5 + rng.uniform(-0.08, 0.12)
    hsv[..., 2] = np.clip(v, 0, 1) * 255
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _minion_waves(img: np.ndarray, rng: np.random.Generator) -> None:
    h, w = img.shape[:2]
    for _ in range(rng.integers(0, 7)):
        lane = LANES[rng.integers(len(LANES))]
        seg = rng.integers(len(lane) - 1)
        (x0, y0), (x1, y1) = lane[seg], lane[seg + 1]
        t = rng.random()
        px, py = (x0 + (x1 - x0) * t) * w, (y0 + (y1 - y0) * t) * h
        length = np.hypot((x1 - x0) * w, (y1 - y0) * h)
        ux, uy = (x1 - x0) * w / length, (y1 - y0) * h / length
        colour = [(230, 200, 60), (60, 60, 220), (235, 235, 225)][rng.integers(3)]
        gap = rng.uniform(5, 8)
        for k in range(rng.integers(2, 6)):
            centre = (int(px + ux * gap * k + rng.normal(0, 1)), int(py + uy * gap * k + rng.normal(0, 1)))
            cv2.circle(img, centre, int(rng.integers(1, 3)), colour, -1, cv2.LINE_AA)


def _distractors(img: np.ndarray, rng: np.random.Generator) -> None:
    """Round things about the size of an avatar that are not heroes: HUD buttons, recall and skill effects."""
    h, w = img.shape[:2]
    if rng.random() < 0.35:  # a round HUD button in a corner of the minimap, sometimes with a countdown in it
        r = int(w * rng.uniform(0.05, 0.08))
        inset = int(r * rng.uniform(0.9, 1.4))
        c = (inset if rng.random() < 0.5 else w - inset, inset if rng.random() < 0.5 else h - inset)
        base = (rng.uniform(120, 190), rng.uniform(115, 165), rng.uniform(95, 150))  # grey-blue
        layer = img.copy()
        cv2.circle(layer, c, r, base, -1, cv2.LINE_AA)
        a = rng.uniform(0.45, 0.95)
        img[:] = (layer.astype(np.float32) * a + img.astype(np.float32) * (1 - a)).astype(np.uint8)
        if rng.random() < 0.6:
            cv2.circle(img, c, r, tuple(min(255.0, v + 35) for v in base), int(rng.integers(1, 3)), cv2.LINE_AA)
        if rng.random() < 0.4:
            org = (int(c[0] - r * 0.7), int(c[1] + r * 0.4))
            cv2.putText(img, str(rng.integers(1, 30)), org, cv2.FONT_HERSHEY_SIMPLEX, r / 24, (225, 225, 225), int(rng.integers(1, 3)), cv2.LINE_AA)
    if rng.random() > 0.3:
        return
    for _ in range(rng.integers(1, 3)):
        r = int(w * AVATAR_FRAC * rng.uniform(0.3, 0.6))
        c = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
        base = [(255, 190, 70), (255, 225, 140), (70, 215, 255), (235, 235, 235), (200, 120, 255)][rng.integers(5)]
        light = tuple(int(min(255, v + 60)) for v in base)
        layer = img.copy()
        cv2.circle(layer, c, r, base, -1, cv2.LINE_AA)
        for _ in range(rng.integers(2, 5)):  # swirl strokes
            axes = (int(r * rng.uniform(0.4, 0.9)), int(r * rng.uniform(0.25, 0.6)))
            cv2.ellipse(layer, c, axes, rng.uniform(0, 360), 0, rng.uniform(120, 300), light, 2, cv2.LINE_AA)
        if rng.random() < 0.5:
            cv2.circle(layer, c, r, light, 2, cv2.LINE_AA)
        a = rng.uniform(0.5, 0.95)
        img[:] = (layer.astype(np.float32) * a + img.astype(np.float32) * (1 - a)).astype(np.uint8)


def _blend(img: np.ndarray, layer: np.ndarray, alpha: np.ndarray) -> None:
    img[:] = (layer * alpha + img * (1 - alpha)).astype(np.uint8)


def _text_layer(shape: tuple[int, int], text: str, xy: tuple[int, int], px: int, rgb: tuple[int, int, int]):
    """Text rendered with a font that has Chinese glyphs. Returns (BGR layer, alpha 0-1)."""
    h, w = shape
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    font = None
    for path in CJK_FONTS:
        try:
            font = ImageFont.truetype(path, px)
            break
        except OSError:
            continue
    ImageDraw.Draw(canvas).text(xy, text, font=font or ImageFont.load_default(), fill=(*rgb, 255))
    arr = np.asarray(canvas)
    return arr[..., 2::-1].astype(np.float32), arr[..., 3:4].astype(np.float32) / 255


def _pings(img: np.ndarray, rng: np.random.Generator, placed: list[tuple[float, float, int]]) -> set[int]:
    """A teammate's marker drawn on top of an avatar, often with pale range rings around it.

    Returns the avatars whose face the marker hides. Their ring still shows, so
    the detector keeps their label; the identity model skips them.
    """
    hidden: set[int] = set()
    if not placed or rng.random() > 0.12:
        return hidden

    def wash(centre: tuple[int, int], radius: int, colour: tuple[int, int, int], a: float) -> None:
        layer = img.copy()
        cv2.circle(layer, centre, radius, colour, -1, cv2.LINE_AA)
        img[:] = (layer.astype(np.float32) * a + img.astype(np.float32) * (1 - a)).astype(np.uint8)

    for k in rng.permutation(len(placed))[: rng.integers(1, 3)]:
        cx, cy, d = placed[k]
        c = (int(round(cx)), int(round(cy)))
        if rng.random() < 0.6:
            for radius, a in ((d * rng.uniform(0.85, 1.15), 0.2), (d * rng.uniform(1.5, 2.0), 0.12)):
                wash(c, int(radius), (255, 255, 255), a)
                cv2.circle(img, c, int(radius), (245, 245, 245), int(rng.integers(1, 3)), cv2.LINE_AA)
        yellow = [(40, 225, 240), (60, 240, 215), (30, 200, 255)][rng.integers(3)]
        r = d * rng.uniform(0.26, 0.34)
        wash(c, int(r * 1.15), tuple(int(v * 0.6) for v in yellow), rng.uniform(0.35, 0.7))
        cv2.circle(img, c, int(r), yellow, max(2, int(d * 0.07)), cv2.LINE_AA)
        turn = rng.uniform(0, np.pi / 2) if rng.random() < 0.3 else 0.0
        for ang in np.arange(4) * np.pi / 2 + turn:
            p0 = (int(cx + np.cos(ang) * r * 0.75), int(cy + np.sin(ang) * r * 0.75))
            p1 = (int(cx + np.cos(ang) * r * 1.35), int(cy + np.sin(ang) * r * 1.35))
            cv2.line(img, p0, p1, yellow, max(2, int(d * 0.06)), cv2.LINE_AA)
        cv2.circle(img, c, max(2, int(r * 0.3)), yellow, 1, cv2.LINE_AA)
        hidden.add(int(k))
    return hidden


def _overlays(img: np.ndarray, rng: np.random.Generator, gallery: list[Hero]) -> list[tuple[int, int, int, int]]:
    """Draw things the game and video editors put over the minimap.

    Returns rectangles (x0, y0, x1, y1) where the map is covered so heavily that
    avatars underneath should not be labelled.
    """
    h, w = img.shape[:2]
    covered: list[tuple[int, int, int, int]] = []

    if rng.random() < 0.15:  # skill range circles
        for _ in range(rng.integers(1, 3)):
            layer = img.copy()
            centre = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
            radius = int(rng.uniform(0.12, 0.45) * w)
            colour = [(255, 255, 255), (120, 230, 150), (60, 170, 255)][rng.integers(3)]
            cv2.circle(layer, centre, radius, colour, -1, cv2.LINE_AA)
            a = rng.uniform(0.08, 0.2)
            img[:] = (layer.astype(np.float32) * a + img.astype(np.float32) * (1 - a)).astype(np.uint8)
            cv2.circle(img, centre, radius, colour, int(rng.integers(1, 3)), cv2.LINE_AA)

    if rng.random() < 0.5:  # respawn and pit countdown numbers
        for _ in range(rng.integers(1, 4)):
            colour = [(255, 255, 255), (60, 220, 255), (235, 110, 225), (70, 200, 250)][rng.integers(4)]
            org = (int(rng.uniform(0.05, 0.85) * w), int(rng.uniform(0.15, 0.95) * h))
            scale, thick = rng.uniform(0.45, 0.95), int(rng.integers(1, 3))
            text = str(rng.integers(1, 99))
            if rng.random() < 0.4:  # dark outline, as on the pit timers
                cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (40, 30, 40), thick + 2, cv2.LINE_AA)
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)

    if rng.random() < 0.1:  # signal icons: small orange or yellow zigzags
        for _ in range(rng.integers(1, 3)):
            x, y = rng.uniform(0.05, 0.95) * w, rng.uniform(0.05, 0.95) * h
            size = rng.uniform(8, 18)
            pts = np.array([[x + rng.uniform(-1, 1) * size, y + rng.uniform(-1, 1) * size] for _ in range(rng.integers(3, 6))], np.int32)
            colour = [(40, 170, 255), (60, 220, 255), (70, 120, 250)][rng.integers(3)]
            cv2.polylines(img, [pts], False, colour, int(rng.integers(2, 5)), cv2.LINE_AA)

    if rng.random() < 0.08:  # ping marker
        c = (int(rng.uniform(0.1, 0.9) * w), int(rng.uniform(0.1, 0.9) * h))
        r = int(rng.integers(7, 12))
        cv2.circle(img, c, r, (40, 220, 250), 2, cv2.LINE_AA)
        cv2.line(img, (c[0] - r, c[1]), (c[0] + r, c[1]), (40, 220, 250), 1, cv2.LINE_AA)
        cv2.line(img, (c[0], c[1] - r), (c[0], c[1] + r), (40, 220, 250), 1, cv2.LINE_AA)

    if rng.random() < 0.05:  # highlight box
        bw, bh = int(rng.uniform(0.2, 0.4) * w), int(rng.uniform(0.12, 0.25) * h)
        x0, y0 = int(rng.uniform(0, w - bw)), int(rng.uniform(0, h - bh))
        cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (245, 245, 245), int(rng.integers(1, 3)))

    if rng.random() < 0.1:  # video watermark
        for _ in range(rng.integers(1, 3)):
            text = WATERMARKS[rng.integers(len(WATERMARKS))]
            xy = (int(rng.uniform(0, 0.6) * w), int(rng.uniform(0, 0.8) * h))
            layer, alpha = _text_layer((h, w), text, xy, int(rng.uniform(20, 36)), (255, 255, 255))
            _blend(img, layer, alpha * rng.uniform(0.35, 0.75))

    if rng.random() < 0.04:  # shop or tooltip popup
        pw, ph = int(rng.uniform(0.4, 0.8) * w), int(rng.uniform(0.3, 0.7) * h)
        x0, y0 = int(rng.uniform(0, w - pw)), int(rng.uniform(0, h - ph))
        a = rng.uniform(0.45, 0.85)
        panel = np.full((ph, pw, 3), (60, 45, 30), np.float32)
        img[y0 : y0 + ph, x0 : x0 + pw] = (panel * a + img[y0 : y0 + ph, x0 : x0 + pw] * (1 - a)).astype(np.uint8)
        for i, line in enumerate(["闪电匕首", "+40 物理攻击", "+35% 攻击速度"][: rng.integers(1, 4)]):
            rgb = (255, 255, 255) if i else (255, 215, 90)
            layer, alpha = _text_layer((h, w), line, (x0 + 6, y0 + 6 + i * 26), int(rng.uniform(16, 24)), rgb)
            _blend(img, layer, alpha)
        if a >= 0.65:
            covered.append((x0, y0, x0 + pw, y0 + ph))

    if rng.random() < 0.1:  # a scoreboard or kill banner portrait: a big square face without a ring
        for _ in range(rng.integers(1, 3)):
            face = gallery[rng.integers(len(gallery))].imgs[0]
            side = int(w * AVATAR_FRAC * rng.uniform(1.0, 3.2))
            face = cv2.resize(face, (side, side), interpolation=cv2.INTER_AREA)
            x0, y0 = int(rng.uniform(-0.3, 1) * w), int(rng.uniform(-0.3, 1) * h)
            cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x0 + side, w), min(y0 + side, h)
            if cx1 - cx0 < 8 or cy1 - cy0 < 8:
                continue
            a = rng.uniform(0.75, 1.0)
            part = face[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0].astype(np.float32)
            img[cy0:cy1, cx0:cx1] = (part * a + img[cy0:cy1, cx0:cx1] * (1 - a)).astype(np.uint8)
            covered.append((cx0, cy0, cx1, cy1))
    return covered


def _degrade(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """What recording, re-encoding and resizing do to a minimap."""
    s = rng.uniform(0.78, 1.15)
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    if rng.random() < 0.2:  # a low-resolution source, enlarged again
        h, w = img.shape[:2]
        k = rng.uniform(0.5, 0.8)
        img = cv2.resize(cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (w, h))
    if rng.random() < 0.7:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.3))
    _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(22, 92))])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def make_scene(
    backgrounds: list[np.ndarray], gallery: list[Hero], rng: np.random.Generator
) -> tuple[np.ndarray, list[Label]]:
    img = _theme(backgrounds[rng.integers(len(backgrounds))], rng)
    h, w = img.shape[:2]
    if rng.random() < 0.4:
        # The map drawn larger than its frame, or the minimap box found a little off. Avatars keep
        # their size; towers, camps and pits end up cut by the edge, where they must not be
        # taken for an avatar that hangs over it.
        s = rng.uniform(1.03, 1.4)
        zw, zh = int(w / s), int(h / s)
        zx, zy = int(rng.integers(0, w - zw + 1)), int(rng.integers(0, h - zh + 1))
        img = cv2.resize(img[zy : zy + zh, zx : zx + zw], (w, h), interpolation=cv2.INTER_CUBIC)
    _minion_waves(img, rng)
    _distractors(img, rng)

    n = int(rng.choice(11, p=[0.03, 0.04, 0.06, 0.09, 0.12, 0.14, 0.14, 0.13, 0.11, 0.08, 0.06]))
    heroes = rng.choice(len(gallery), size=n, replace=False)
    teams = ["self" if rng.random() < 0.85 else "ally"] + ["ally"] * 4 + ["enemy"] * 5
    teams = [teams[i] for i in rng.permutation(len(teams))[:n]]
    base_d = w * AVATAR_FRAC * rng.uniform(0.92, 1.08)

    owner = np.full((h, w), -1, np.int32)
    placed: list[tuple[float, float, int]] = []  # cx, cy, diameter
    areas: list[int] = []
    out = img.astype(np.float32)
    for k in range(n):
        d = base_d * rng.uniform(0.96, 1.04)
        if rng.random() < 0.1:  # the game briefly enlarges an avatar
            d *= rng.uniform(1.1, 1.45)
        d = int(round(d))
        if placed and rng.random() < 0.45:  # next to another avatar, so they overlap
            px, py, pd = placed[rng.integers(len(placed))]
            ang, dist = rng.uniform(0, 2 * np.pi), rng.uniform(0.25, 1.1) * pd
            cx, cy = px + np.cos(ang) * dist, py + np.sin(ang) * dist
        else:
            cx, cy = rng.uniform(-0.02, 1.02) * w, rng.uniform(-0.02, 1.02) * h
        # the centre may sit a little outside the minimap, leaving about a third of the avatar in view
        cx, cy = float(np.clip(cx, -d * 0.12, w + d * 0.12)), float(np.clip(cy, -d * 0.12, h + d * 0.12))
        variants = gallery[heroes[k]].imgs
        sprite = render_sprite(variants[rng.integers(len(variants))], teams[k], d, rng)

        x0, y0 = int(round(cx - d / 2)), int(round(cy - d / 2))
        sx0, sy0 = max(0, -x0), max(0, -y0)
        sx1, sy1 = min(d, w - x0), min(d, h - y0)
        region = out[y0 + sy0 : y0 + sy1, x0 + sx0 : x0 + sx1]
        part = sprite[sy0:sy1, sx0:sx1]
        alpha = part[..., 3:4] / 255.0
        region[:] = part[..., :3] * alpha + region * (1 - alpha)
        owner[y0 + sy0 : y0 + sy1, x0 + sx0 : x0 + sx1][alpha[..., 0] > 0.5] = k
        areas.append(int((sprite[..., 3] > 127).sum()))
        placed.append((cx, cy, d))

    img = np.clip(out, 0, 255).astype(np.uint8)
    face_hidden = _pings(img, rng, placed)
    for x0, y0, x1, y1 in _overlays(img, rng, gallery):
        owner[y0:y1, x0:x1] = -1

    left = top = 0
    if rng.random() < 0.3:  # a cropped video cuts into the minimap
        left, top, right, bottom = (int(rng.uniform(0, 0.12) * w) if rng.random() < 0.5 else 0 for _ in range(4))
        img = img[top : h - bottom, left : w - right]
        owner = owner[top : h - bottom, left : w - right]
    ch, cw = owner.shape

    labels = []
    for k, (cx, cy, d) in enumerate(placed):
        visible = float((owner == k).sum()) / max(areas[k], 1)
        if visible < MIN_VISIBLE:
            continue
        # the box is the avatar's full circle, clipped to the image
        bx0, bx1 = max(0.0, cx - d / 2 - left), min(float(cw), cx + d / 2 - left)
        by0, by1 = max(0.0, cy - d / 2 - top), min(float(ch), cy + d / 2 - top)
        labels.append(
            Label(TEAMS.index(teams[k]), int(heroes[k]), (bx0 + bx1) / 2 / cw, (by0 + by1) / 2 / ch,
                  (bx1 - bx0) / cw, (by1 - by0) / ch, visible, k in face_hidden)  # fmt: skip
        )
    return _degrade(img, rng), labels


def crop_avatar(
    img: np.ndarray, cx: float, cy: float, w: float, h: float, *, rng: np.random.Generator | None = None, size: int = 64
) -> np.ndarray:
    """Square crop around a detected avatar. With `rng`, jitter like an imperfect detector."""
    ih, iw = img.shape[:2]
    d = max(w * iw, h * ih)
    x, y = cx * iw, cy * ih
    if rng is not None:
        x += rng.uniform(-0.08, 0.08) * d
        y += rng.uniform(-0.08, 0.08) * d
        d *= rng.uniform(0.95, 1.2)
    else:
        d *= 1.08
    half = d / 2
    m = np.float32([[size / d, 0, -(x - half) * size / d], [0, size / d, -(y - half) * size / d]])
    return cv2.warpAffine(img, m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _crops_chunk(args: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    n_scenes, seed, size = args
    rng = np.random.default_rng(seed)
    gallery, backgrounds = load_gallery(), load_backgrounds()
    xs, ys = [], []
    for _ in range(n_scenes):
        img, labels = make_scene(backgrounds, gallery, rng)
        for lab in labels:
            if lab.face_hidden:
                continue
            xs.append(crop_avatar(img, lab.cx, lab.cy, lab.w, lab.h, rng=rng, size=size))
            ys.append(lab.hero)
    return np.stack(xs), np.array(ys, np.int64)


def identity_crops(n_scenes: int, seed: int, size: int = 64, workers: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Avatar crops cut from synthetic scenes, as the identity model will see them."""
    per = max(n_scenes // workers, 1)
    jobs = [(per, seed * 1000 + k, size) for k in range(workers)]
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(_crops_chunk, jobs))
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def write_detector_dataset(n_train: int, n_val: int, seed: int = 0, out_dir: Path = DATASET_DIR) -> Path:
    gallery, backgrounds = load_gallery(), load_backgrounds()
    rng = np.random.default_rng(seed)
    for split, n in (("train", n_train), ("val", n_val)):
        for sub in ("images", "labels"):
            folder = out_dir / sub / split
            folder.mkdir(parents=True, exist_ok=True)
            for old in folder.iterdir():
                old.unlink()
        with (out_dir / f"{split}_heroes.jsonl").open("w", encoding="utf-8") as meta:
            for i in range(n):
                img, labels = make_scene(backgrounds, gallery, rng)
                stem = f"{i:06d}"
                cv2.imwrite(str(out_dir / "images" / split / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                lines = [f"{lab.team} {lab.cx:.6f} {lab.cy:.6f} {lab.w:.6f} {lab.h:.6f}" for lab in labels]
                (out_dir / "labels" / split / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
                meta.write(json.dumps({"image": stem, "heroes": [gallery[lab.hero].cname for lab in labels]}, ensure_ascii=False) + "\n")
    for cache in (out_dir / "labels").glob("*.cache"):
        cache.unlink()
    names = "\n".join(f"  {i}: {t}" for i, t in enumerate(TEAMS))
    (out_dir / "data.yaml").write_text(
        f"path: {out_dir}\ntrain: images/train\nval: images/val\nnames:\n{names}\n", encoding="utf-8"
    )
    return out_dir / "data.yaml"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=int, default=6000)
    ap.add_argument("--val", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    print(write_detector_dataset(args.train, args.val, args.seed))


if __name__ == "__main__":
    main()
