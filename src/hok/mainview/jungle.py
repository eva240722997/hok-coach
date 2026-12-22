"""The jungle's monsters in the main view: which are there and where they stand.

    uv run python -m hok.mainview.jungle align            # line each camp's monsters up over all the kept pictures
    uv run python -m hok.mainview.jungle build            # label those pictures and write the training set
    uv run python -m hok.mainview.jungle sheet            # contact sheets of the labels, to look at before training
    uv run python -m hok.mainview.jungle train --name jungle_det_v1
    uv run python -m hok.mainview.jungle score models/jungle_det_v1/weights/best.pt

An unhurt monster shows no health bar, so what finds heroes and minions does not see it. A small detector of its
own does (`MonsterDetector`); the hero model is left as it is.

The labels. The player walked round the training camp on 2026-12-21 and took ten screenshots in which every camp and
both river monsters are to be seen; the monsters in them were boxed by eye (`refs.json`). Monsters stand at fixed
places until they are fought, and the camera never turns: so a picture whose hero's place on the minimap is known has
every monster at a known place in it, 10 to 20 px off (`Places.boxes`). Whether he is really there is another matter:
killed, or out of sight behind a wall, the ground is empty while the minimap's mark still shows. Both are settled by
his own colours (`LOOK`): the pattern they make was averaged over all the pictures of one place (`align`), each
picture is lined up with that average, and one that does not match it has no such monster, whatever share of the box
happens to be red. What is in doubt is painted over, so the training is told neither "monster" nor "none" there.

A monster that is being fought leaves its place and comes to stand beside the hero. Those pictures (`FIGHTS`) are
labelled by what the game draws on the target it has locked: an orange frame round its bar and an orange ring at its
feet, matched together (`LockOn`); the second one of a pair by its own bar. In half of them the ring and the frame
are taken out again, so that the model learns the monster and not the ring (`awake`).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..live.sight import GROUND
from ..paths import DATA, ROOT

SET = DATA / "datasets" / "jungle"
REFS = SET / "refs.json"
PATTERNS = SET / "patterns.npz"  # for every place, the average pattern of the monster's own colours (`align`)
FRAMES = SET / "frames.json"  # ... and the monster's box in that average, put by eye on the average picture
GROW = 2.2  # a place is cut this much larger than its box: the monster is looked for in it
MATCH = 0.60  # how well a picture's colours must fit the average pattern to be averaged into it
MODELS = ROOT / "models"
DEFAULT = MODELS / "jungle_det_v2" / "weights" / "best.pt"
KINDS = ["red", "blue", "boar", "wolf", "lizard", "parrot", "monkey", "chicken", "tyrant", "overlord"]
NAMES = {"red": "红buff", "blue": "蓝buff", "boar": "野猪", "wolf": "狼", "lizard": "蜥蜴", "parrot": "小鸟", "monkey": "猴子", "chicken": "火鸡", "tyrant": "暴君", "overlord": "主宰"}
HERO_PX = (960.0, 626.0)  # where the player's hero stands in a 1920 px wide picture: the camera is fixed to him
MAP_SCALE = 10.07  # reaches a whole minimap side is (fitted on 2244 pairs of camp pictures: 0.027 reaches off)
UNDER_PANEL = {"221401": (0.4588, 0.7509)}  # its minimap is under the camp's panel: worked out from the red buff, which two screenshots share
OLD_ZOOM = 1.143  # the recording of 2026-12-17 was played with the camera this much nearer
SHOTS, WALKS = DATA / "live" / "aim_bench" / "jungle_shots", DATA / "live" / "aim_bench" / "jungle_live"
FIGHTS = DATA / "live" / "aim_bench" / "jungle_fight"  # monsters woken in the camp, with the camp's name to each picture
LOCKED = SET / "lockon.npz"  # what the game draws on a locked monster: the frame round its bar and the ring at its feet
KIND_OF = {"ally_buff_bot": "red", "enemy_buff_top": "red", "ally_buff_top": "blue", "enemy_buff_bot": "blue"}
KIND_OF |= {"ally_camp_1": "lizard", "enemy_camp_6": "lizard", "ally_camp_2": "parrot", "enemy_camp_5": "parrot"}
KIND_OF |= {"ally_camp_3": "wolf", "enemy_camp_4": "wolf", "ally_camp_4": "boar", "enemy_camp_3": "boar"}
KIND_OF |= {"ally_camp_5": "monkey", "enemy_camp_2": "monkey", "ally_camp_6": "chicken", "enemy_camp_1": "chicken", "river_bot": "tyrant"}
PAIRS = ("boar", "wolf")
# An awake monster's box, px on the hero's row: width, height, and how far above its lower edge the ring's middle is
# (share of the height). Read off the boxes the first model drew on awake monsters (2026-12-21).
AWAKE = {"blue": (118, 122, 0.22), "red": (120, 119, 0.22), "boar": (69, 78, 0.28), "chicken": (58, 59, 0.29), "lizard": (80, 65, 0.42)}
AWAKE |= {"monkey": (54, 54, 0.37), "parrot": (69, 46, 0.40), "wolf": (72, 68, 0.45), "tyrant": (200, 182, 0.23)}
SMALL = {"boar": (46, 54, 0.28), "wolf": (44, 48, 0.40)}  # the lesser one of a pair
# The least share of an awake monster's box that has to be in its own colours: under it a flash of the swords, the hero
# or his bar covers it, and there is nothing to learn from (read off a sheet of the boxes with the least, 2026-12-21).
SHOWN = {"red": 0.015, "blue": 0.045, "boar": 0.09, "wolf": 0.012, "lizard": 0.05, "parrot": 0.006, "monkey": 0.045, "chicken": 0.025}

# The colours that are the monster's own and not its camp's, as (hue from, to, least saturation, least value[, most
# saturation, most value]); then the share of the box up to which the camp is empty, and from which he is there; then
# how well the pattern must fit. Read off sheets of the boxes, sorted by share and by fit (2026-12-21): below that
# fit stood a tower's red bar taken for a monkey (up to 0.76), a badge or a portrait taken for a boar (up to 0.80).
LOOK = {
    "red": (((0, 14, 195, 110), (172, 180, 195, 110)), 0.02, 0.08, 0.70),
    "blue": (((98, 124, 165, 90),), 0.10, 0.135, 0.70),
    "boar": (((0, 14, 62, 70, 175, 235), (168, 180, 55, 70, 175, 235)), 0.012, 0.045, 0.86),
    "wolf": (((122, 158, 75, 55), (0, 180, 0, 128, 38, 255)), 0.03, 0.08, 0.72),
    "parrot": (((19, 33, 165, 150), (105, 126, 135, 45), (80, 103, 150, 115)), 0.006, 0.018, 0.81),
    "lizard": (((2, 17, 125, 60),), 0.05, 0.12, 0.62),
    "chicken": (((2, 24, 135, 115),), 0.03, 0.10, 0.70),
    "monkey": (((2, 17, 95, 55), (22, 42, 165, 110)), 0.05, 0.13, 0.79),
    "tyrant": (((12, 30, 125, 150), (114, 135, 90, 45)), 0.02, 0.09, 0.60),
    "overlord": (((124, 158, 70, 60),), 0.02, 0.12, 0.70),
}


def _disc(x: float, y: float, r: float) -> tuple[float, float, float, float]:
    return x - r, y - r, x + r, y + r


# What the game and the app draw over the field, px of a 1920x1200 picture off the tablet: a monster under it is not seen.
DRESS = [
    (0, 0, 345, 345), (345, 0, 475, 125), (1270, 0, 1920, 70), (1690, 70, 1920, 520), (0, 440, 262, 670), (0, 1110, 70, 1190),
    _disc(290, 958, 170),  # the stick with its arrow
    _disc(1676, 378, 62), _disc(1676, 542, 62), (1640, 436, 1722, 474),  # the app's two buttons and its lock
    _disc(1600, 780, 68), _disc(1780, 750, 66), _disc(1465, 905, 68), _disc(1425, 1068, 68), _disc(1750, 1045, 98), _disc(1830, 885, 54), _disc(1580, 1100, 54),
    _disc(962, 1092, 58), _disc(1107, 1092, 58), _disc(1255, 1092, 58), (1085, 948, 1152, 1012), (810, 480, 1080, 575),
    _disc(1515, 685, 45), _disc(1378, 810, 45), _disc(1340, 970, 45), _disc(1692, 655, 45),
]  # fmt: skip
MATCH_DRESS = DRESS + [(0, 0, 1920, 112), (345, 100, 440, 470)]  # a match adds the teammates' portraits and the voice buttons


@dataclass
class Monster:
    x0: float
    y0: float
    x1: float
    y1: float
    kind: str
    conf: float

    @property
    def ground(self) -> tuple[float, float]:
        """Where it stands: under the middle of the box, as far above its lower edge as the ring the game draws at
        its feet lies there (`AWAKE`): its body reaches nearer to the camera than the place it stands on."""
        return (self.x0 + self.x1) / 2, self.y1 - AWAKE.get(self.kind, (0, 0, 0.23))[2] * (self.y1 - self.y0)

    @property
    def name(self) -> str:
        return NAMES[self.kind]


class MonsterDetector:
    """The monsters in a picture, surest first. An empty list is an answer: none is in view."""

    def __init__(self, weights: Path | str = DEFAULT, device: str = "mps", imgsz: int = 960, conf: float = 0.4) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.device, self.imgsz, self.conf = device, imgsz, conf

    def find(self, frame: np.ndarray) -> list[Monster]:
        r = self.model.predict(frame, device=self.device, imgsz=self.imgsz, conf=self.conf, verbose=False, agnostic_nms=True)[0]
        out = [Monster(*(float(v) for v in box), kind=KINDS[int(c)], conf=float(p)) for box, c, p in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())]
        return sorted(out, key=lambda m: -m.conf)


# ---------------------------------------------------------------- labels


def fit(im: np.ndarray) -> np.ndarray:
    """A picture at the 1920x1200 everything here is measured in (the tablet's screenshots are 2800 wide)."""
    if im.shape[1] == 1920:
        return im
    return cv2.resize(im, (1920, round(im.shape[0] * 1920 / im.shape[1])), interpolation=cv2.INTER_AREA)[:1200]


def presence(im: np.ndarray, kind: str, box: tuple[float, float, float, float]) -> float:
    """The share of a box that is in this monster's own colours."""
    x0, y0, x1, y1 = max(0, round(box[0])), max(0, round(box[1])), min(im.shape[1], round(box[2])), min(im.shape[0], round(box[3]))
    return float(own_colours(im[y0:y1, x0:x1], kind).mean()) if x1 - x0 >= 8 and y1 - y0 >= 8 else 0.0


def own_colours(im: np.ndarray, kind: str) -> np.ndarray:
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    own = np.zeros(h.shape, bool)
    for h0, h1, s0, v0, *top in LOOK[kind][0]:
        s1, v1 = top or (255, 255)
        own |= (h >= h0) & (h <= h1) & (s >= s0) & (s <= s1) & (v >= v0) & (v <= v1)
    return own


def hidden(box: tuple[float, float, float, float], dress: list) -> float:
    """The share of a box that is off the picture or under the game's own dress."""
    xs, ys = np.meshgrid(np.linspace(box[0], box[2], 12), np.linspace(box[1], box[3], 12))
    under = (xs < 0) | (ys < 0) | (xs > 1919) | (ys > 1199)
    for x0, y0, x1, y1 in dress:
        under |= (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
    return float(under.mean())


class Places:
    """Where every monster stands on the ground, from the boxed screenshots and the hero's place in them."""

    def __init__(self, places: dict[str, tuple[float, float]]) -> None:
        self.at: dict[tuple[str, str, int], list[dict]] = {}
        for shot, boxes in json.loads(REFS.read_text()).items():
            if places.get(shot) is None:
                continue
            hero, count = np.array(places[shot]) * MAP_SCALE, Counter()
            for site, kind, x0, y0, x1, y1 in boxes:
                gx, gy = GROUND.to_world(((x0 + x1) / 2, y1), HERO_PX)
                near = 1.0 - GROUND.beta * gy  # what is nearer the camera is drawn larger: sizes are kept as on the hero's row
                self.at.setdefault((site, kind, count[site]), []).append({"at": hero + (gx, gy), "w": (x1 - x0) * near, "h": (y1 - y0) * near})
                count[site] += 1

    def boxes(self, me: tuple[float, float], zoom: float = 1.0) -> list[tuple[tuple[str, str, int], tuple[float, float, float, float]]]:
        """((site, kind, which of them), box) of every monster near enough to be in the picture, there or not."""
        hero, out = np.array(me) * MAP_SCALE, []
        for key, seen in self.at.items():
            b = min(seen, key=lambda q: float(np.hypot(*(q["at"] - hero))))
            dx, dy = (b["at"] - hero) * zoom
            if abs(dx) > 5.0 or not -4.0 < dy < 5.0:
                continue
            x, y = GROUND.to_screen(float(dx), float(dy), HERO_PX)
            k = zoom / (1.0 - GROUND.beta * dy)
            box = (x - b["w"] * k / 2, y - b["h"] * k, x + b["w"] * k / 2, y)
            if box[2] > 0 and box[0] < 1920 and box[3] > 0 and box[1] < 1200:
                out.append((key, box))
        return out

    def cut(self, im: np.ndarray, key: tuple[str, str, int], box: tuple[float, float, float, float]) -> tuple[np.ndarray, float]:
        """The ground about a place, always at the size it has on the hero's own row; and the scale it was drawn at."""
        b = self.at[key][0]
        w, h, k = round(b["w"] * GROW), round(b["h"] * GROW), (box[2] - box[0]) / b["w"]
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        return cv2.warpAffine(im, np.array([[1 / k, 0, w / 2 - cx / k], [0, 1 / k, h / 2 - cy / k]]), (w, h), flags=cv2.INTER_AREA), k


def pattern(cut: np.ndarray, kind: str) -> np.ndarray:
    return cv2.GaussianBlur(own_colours(cut, plain(kind)).astype(np.float32), (0, 0), 2.5)


def plain(kind: str) -> str:
    return "tyrant" if kind == "dark_tyrant" else kind


def line_up(seen: np.ndarray, mean: np.ndarray) -> tuple[float, tuple[int, int]]:
    """How well a cut's colours fit the average pattern of its place, and how far off its middle (px of the cut)."""
    h, w = mean.shape
    x0, y0 = int(w / 2 - 0.62 * w / GROW), int(h / 2 - 0.62 * h / GROW)
    _, s, _, at = cv2.minMaxLoc(cv2.matchTemplate(seen, mean[y0 : h - y0, x0 : w - x0], cv2.TM_CCOEFF_NORMED))
    return float(s), (at[0] - x0, at[1] - y0)


def align(jobs: list, out: Path) -> None:
    """Average every place's monster over its pictures, lining them up as it goes; the averages are drawn with a
    ruler, for the boxes to be put on them by eye (`FRAMES`)."""
    places, got = Places(reader_places()), {}
    for folder, r, zoom, dress, src in jobs:
        im = None
        for key, box in places.boxes(r["me"], zoom):
            if hidden(box, dress) > 0.2 or (key[1] == "tyrant") != (src == "match" and key[0] == "river_bot"):
                continue  # the young tyrant is in the recording only, the grown one in the camp
            im = cv2.imread(str(folder / r["f"])) if im is None else im
            share = presence(im, plain(key[1]), box)
            if share >= LOOK[plain(key[1])][2]:
                c, _ = places.cut(im, key, box)
                got.setdefault(key, []).append((share, c, pattern(c, key[1])))
    means, tiles = {}, []
    for key in sorted(got):
        v = sorted(got[key], key=lambda q: -q[0])[:400]
        mean = np.mean([q[2] for q in v[: max(3, len(v) // 2)]], 0)  # to begin with: those with the most of his colours
        for _ in range(6):
            fits = [line_up(q[2], mean) for q in v]
            good = [(q, d) for q, (s, d) in zip(v, fits) if s >= MATCH] or [(q, d) for q, (_, d) in zip(v, fits)]
            h, w = mean.shape
            mean = np.mean([cv2.warpAffine(q[2], np.float32([[1, 0, -d[0]], [0, 1, -d[1]]]), (w, h)) for q, d in good], 0)
        look = np.median([cv2.warpAffine(q[1], np.float32([[1, 0, -d[0]], [0, 1, -d[1]]]), (w, h)) for q, d in good[:80]], 0).astype(np.uint8)
        means["|".join(map(str, key))] = mean.astype(np.float32)
        print(f"{key[0]:15}{key[1]:12}{key[2]}  pictures {len(v):4}  lined up {len(good):4}")
        tiles.append(_ruled(look, " ".join(map(str, key))))
    np.savez_compressed(PATTERNS, **means)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 6)
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[i : i + 6]) for i in range(0, len(tiles), 6)]), [cv2.IMWRITE_JPEG_QUALITY, 88])


def _ruled(im: np.ndarray, name: str, side: int = 300) -> np.ndarray:
    h, w = im.shape[:2]
    z = side / max(w, h)
    g = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
    for a in range(0, max(w, h), 10):
        p = int(a * z)
        for on, line in ((a < w, ((p, 0), (p, g.shape[0] if a % 50 == 0 else 6))), (a < h, ((0, p), (g.shape[1] if a % 50 == 0 else 6, p)))):
            if on:
                cv2.line(g, *line, (130, 130, 130), 1)
        if a % 50 == 0:
            cv2.putText(g, str(a), (p + 1, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 255, 255), 1)
            cv2.putText(g, str(a), (1, p + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 255, 0), 1)
    box = json.loads(FRAMES.read_text()).get(name.replace(" ", "|")) if FRAMES.exists() else None
    if box:
        cv2.rectangle(g, (int(box[0] * z), int(box[1] * z)), (int(box[2] * z), int(box[3] * z)), (0, 255, 255), 1)
    g = cv2.copyMakeBorder(g, 0, side + 22 - g.shape[0], 0, side + 6 - g.shape[1], cv2.BORDER_CONSTANT)
    cv2.putText(g, f"{name} {w}x{h}", (3, side + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
    return g


class Labels:
    """The monsters of a picture, by their places, the average patterns and the boxes put on those."""

    def __init__(self) -> None:
        self.places = Places(reader_places())
        with np.load(PATTERNS) as z:
            self.mean = {tuple(k.split("|")[:2]) + (int(k.split("|")[2]),): z[k] for k in z.files}
        self.frame = {tuple(k.split("|")[:2]) + (int(k.split("|")[2]),): v for k, v in json.loads(FRAMES.read_text()).items()}

    def read(self, im: np.ndarray, me: tuple[float, float], zoom: float = 1.0, dress: list = DRESS, but: str = "") -> tuple[list, list]:
        """(the monsters seen, as (kind, box, how well he fits), the boxes to paint over). `but`: a camp left out."""
        seen, doubt, river = [], [], {}
        for key, box in self.places.boxes(me, zoom):
            kind = plain(key[1])
            if key[0] == but or key not in self.frame or key not in self.mean or hidden(box, dress) > 0.8:
                continue
            cut, k = self.places.cut(im, key, box)
            fits, (dx, dy) = line_up(pattern(cut, kind), self.mean[key])
            h, w = cut.shape[:2]
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            x0, y0, x1, y1 = self.frame[key]
            his = (cx + (x0 + dx - w / 2) * k, cy + (y0 + dy - h / 2) * k, cx + (x1 + dx - w / 2) * k, cy + (y1 + dy - h / 2) * k)
            share, (_, empty, there, fit_min) = presence(im, kind, his), LOOK[kind]
            if share <= empty:
                continue
            if fits < fit_min or share < there or hidden(his, dress) > 0.35:
                doubt.append(his if fits >= 0.4 else box)
            elif key[0].startswith("river"):  # the young and the grown monster share the place: whose pattern fits better
                if key[0] not in river or fits > river[key[0]][2]:
                    river[key[0]] = (kind, his, round(fits, 3))
            else:
                seen.append((kind, his, round(fits, 3)))
        return seen + list(river.values()), doubt


class LockOn:
    """Finds the frame and the ring the game draws on the locked target, matched as one shape."""

    X0, Y0, X1, Y1 = 630, 340, 1290, 880  # a monster being fought is about the hero (and the yellow rings of the skills' "+" are not here)

    def __init__(self) -> None:
        with np.load(LOCKED) as z:
            self.shape = {k: z[k] for k in z.files}  # 210 x 260, the ring's middle at (130, 150)

    @staticmethod
    def orange(im: np.ndarray) -> np.ndarray:
        h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        return ((h[..., 0] >= 7) & (h[..., 0] <= 22) & (h[..., 1] > 105) & (h[..., 2] > 115)).astype(np.float32)

    def find(self, im: np.ndarray, kind: str) -> tuple[int, int] | None:
        """The ring's middle, or None when neither the ring nor the frame is well seen."""
        t = self.shape["buff" if kind in ("red", "blue") else "parrot" if kind == "parrot" else "camp"]
        m = self.orange(im[self.Y0 : self.Y1, self.X0 : self.X1])
        see = np.ones_like(m)
        see[486 - self.Y0 : 568 - self.Y0, 808 - self.X0 : 1078 - self.X0] = 0.0  # under the hero's own bar and name
        m *= see

        def corr(img: np.ndarray, k: np.ndarray) -> np.ndarray:
            return cv2.filter2D(img, -1, k, anchor=(130, 150), borderType=cv2.BORDER_CONSTANT)

        ring, frame = t.copy(), t.copy()
        ring[:125], frame[125:] = 0, 0
        inner = cv2.erode(cv2.dilate(t, np.ones((9, 9))) - t, np.ones((2, 2)))
        s = corr(m, t) / np.maximum(corr(see, t), 0.35 * t.sum()) - 0.6 * corr(m, inner) / np.maximum(1, corr(see, inner))
        _, v, _, (x, y) = cv2.minMaxLoc(s)
        r, f = (float(corr(m, k)[y, x] / max(1.0, corr(see, k)[y, x])) for k in (ring, frame))
        good = (r >= 0.25 and v >= 0.2) or (f >= 0.6 and v >= 0.45)
        return (x + self.X0, y + self.Y0) if good else None

    def wipe(self, im: np.ndarray, kind: str, at: tuple[int, int]) -> None:
        """Take the ring and the frame out of the picture again: an awake monster that is not locked."""
        t = self.shape["buff" if kind in ("red", "blue") else "parrot" if kind == "parrot" else "camp"]
        near = cv2.dilate((t > 0).astype(np.uint8), np.ones((11, 11), np.uint8))
        x0, y0 = at[0] - 130, at[1] - 150
        a, b, c, d = max(0, x0), max(0, y0), min(im.shape[1], x0 + 260), min(im.shape[0], y0 + 210)
        cut = im[b:d, a:c]
        hit = (self.orange(cut) > 0).astype(np.uint8) * near[b - y0 : d - y0, a - x0 : c - x0]
        im[b:d, a:c] = cv2.inpaint(cut, cv2.dilate(hit, np.ones((3, 3), np.uint8)), 3, cv2.INPAINT_TELEA)


def about(at: tuple[float, float], size: tuple[float, float, float]) -> tuple[float, float, float, float]:
    """The box of an awake monster whose ring's middle is `at`."""
    w, h, foot = size
    return at[0] - w / 2, at[1] + foot * h - h, at[0] + w / 2, at[1] + foot * h


def awake(im: np.ndarray, site: str, lock: LockOn, det: MonsterDetector) -> tuple[list, tuple[int, int] | None] | None:
    """(the camp's awake monsters as (kind, box, how found), where the ring is), or None when the picture is no use:
    nothing locked in it, so it cannot be told whether the monster is dead or not seen; or the second of a pair is
    neither surely there nor surely gone."""
    from ..live.sight import boss_bars, boss_ground, monster_bars, monster_ground

    kind, own = KIND_OF[site], 206.0
    if kind == "tyrant":
        bars = [b for b in boss_bars(im, own) if abs((b[0] + b[2]) / 2 - 960) < 420]
        return ([(kind, about(boss_ground(bars[0], own), AWAKE[kind]), "bar")], None) if bars else None
    at = lock.find(im, kind)
    bars = [(b, monster_ground(b, own, kind)) for b in monster_bars(im, own) if b[5] == ("buff" if kind in ("red", "blue") else "camp")]
    bars = sorted(((float(np.hypot(g[0] - 960, g[1] - 626)), b, g) for b, g in bars if abs(g[0] - 960) < 330 and abs(g[1] - 626) < 260), key=lambda t: t[0])
    ring = at
    if at is None:  # not locked, or the ring is not to be seen: its bar says as well where it stands
        if not bars:
            return None
        at = (round(bars[0][2][0]), round(bars[0][2][1]))
    if presence(im, kind, about(at, AWAKE[kind])) < SHOWN[kind]:
        return None
    seen = [m for m in det.find(im) if m.kind == kind and abs(m.x0 + m.x1 - 1920) < 760 and abs(m.y1 - 640) < 300]
    main = max((m for m in seen if m.x0 - 8 < at[0] < m.x1 + 8 and m.y0 < at[1] < m.y1 + 12 and m.conf > 0.5), key=lambda m: m.conf, default=None)
    out = [(kind, (main.x0, main.y0, main.x1, main.y1), "model") if main else (kind, about(at, AWAKE[kind]), "ring" if ring else "bar")]
    if kind in PAIRS:
        more = [((m.x0, m.y0, m.x1, m.y1), "model") for m in sorted(seen, key=lambda m: -m.conf) if m is not main and m.conf > 0.3]
        for _, _, g in bars:  # the second one has been hurt too as a rule: its own bar stands over it
            if np.hypot(g[0] - at[0], g[1] - at[1]) > 24:
                more.append((about(g, SMALL[kind]), "bar"))
        for box, how in more:
            if len(out) < 2 and _overlap(box, out[0][1]) < 0.45 and np.hypot((box[0] + box[2]) / 2 - at[0], box[3] - 14 - at[1]) > 22:
                out.append((kind, box, how))
        if len(out) < 2 and any(m is not main and _overlap((m.x0, m.y0, m.x1, m.y1), out[0][1]) < 0.3 for m in seen):
            return None
    return out, ring


def unlabelled(im: np.ndarray, seen: list) -> list:
    """Where the bar of a hurt monster, or of a river boss, hangs over nothing that is labelled: an awake monster
    away from its place (somebody fights it in the player's recording). To be painted over."""
    from ..live.sight import boss_bars, boss_ground, monster_bars, monster_ground

    out, own = [], 206.0
    for g, w, up, down in [(monster_ground(b, own), 75, 95, 35) for b in monster_bars(im, own)] + [(boss_ground(b, own), 130, 190, 60) for b in boss_bars(im, own)]:
        if not any(b[0] - 30 < g[0] < b[2] + 30 and b[1] - 10 < g[1] < b[3] + 45 for _, b, _ in seen):
            out.append((g[0] - w, g[1] - up, g[0] + w, g[1] + down))
    return out


def paint_over(im: np.ndarray, boxes: list, rng: random.Random) -> None:
    for x0, y0, x1, y1 in boxes:
        x0, y0, x1, y1 = max(0, int(x0) - 6), max(0, int(y0) - 6), min(im.shape[1], int(x1) + 6), min(im.shape[0], int(y1) + 6)
        if x1 > x0 and y1 > y0:
            im[y0:y1, x0:x1] = np.array([rng.randint(20, 120) for _ in range(3)], np.uint8)


# ---------------------------------------------------------------- the training set


def _index(folder: Path) -> list[dict]:
    p = folder / "index.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip().endswith("}")] if p.exists() else []


MINIMAP = (2, 1, 340, 340)  # x, y, width, height of it in the tablet's 1920 x 1200 pictures


def hero_place():
    """A reader of the hero's own place on the minimap, in a picture off the tablet."""
    from ..minimap.reader import MinimapReader

    x0, y0, w, h = MINIMAP
    reader = MinimapReader()

    def place(im: np.ndarray) -> tuple[float, float] | None:
        mine = [a for a in reader.read([im[y0 : y0 + h, x0 : x0 + w]], None)[0] if a.team == "self"]
        return (mine[0].cx, mine[0].cy) if mine else None

    return place


def reader_places() -> dict[str, tuple[float, float]]:
    """The hero's place on the minimap in each boxed screenshot."""
    place = hero_place()
    return {s: place(fit(cv2.imread(str(SHOTS / f"s{s}.jpg")))) or UNDER_PANEL.get(s) for s in json.loads(REFS.read_text())}


def jobs_of(match: Path | None, more: Path | None) -> list:
    """The kept pictures: of the walks through the camp, of the player's recording, of the aim's bench.

    Not those a walk kept while monsters were being fought: an awake one is nowhere near its place, and a
    picture in which it stands unlabelled would teach that it is no monster."""
    fought = np.sort([r["t"] for r in _index(FIGHTS)])

    def calm(name: str) -> bool:
        t = int(Path(name).stem.lstrip("t") or 0) / 100.0
        i = int(np.searchsorted(fought, t))
        return not any(abs(fought[j] - t) < 60.0 for j in (i - 1, i) if 0 <= j < len(fought))

    out = [(WALKS, r, 1.0, DRESS, "walk") for r in _index(WALKS) if calm(r["f"])]
    out += [(match, r, OLD_ZOOM, MATCH_DRESS, "match") for r in _index(match)] if match else []
    return out + ([(more, r, 1.0, DRESS, "bench") for r in _index(more)] if more else [])


def visits(rows: list[dict]) -> list[tuple[dict, bool]]:
    """The fights' pictures, each with whether it is held out of the training: the last visit to one camp of every
    kind, and the last seventh of the river boss's. Never a picture out of the middle of a visit: its neighbours
    show the same monster in the same pose."""
    rows = [r for r in rows if r.get("site") in KIND_OF]
    n, mine = Counter(), []
    for i, r in enumerate(rows):
        new = i == 0 or r["site"] != rows[i - 1]["site"] or r["t"] - rows[i - 1]["t"] > 3.0
        n[r["site"]] += new
        mine.append(n[r["site"]])
    out_of = {"enemy_camp_1", "enemy_camp_2", "enemy_camp_4", "ally_camp_1", "ally_camp_2", "ally_camp_4", "ally_buff_top", "enemy_buff_top"}
    boss = [i for i, r in enumerate(rows) if r["site"] == "river_bot"]
    late = set(boss[len(boss) * 6 // 7 :])
    return [(r, i in late or (r["site"] in out_of and mine[i] == n[r["site"]] and n[r["site"]] > 1)) for i, r in enumerate(rows)]


def build(match: Path | None, more: Path | None, seed: int = 7, first: Path | None = None) -> dict:
    """Label every kept picture and write images and labels. `match`, `more`: folders with an `index.jsonl` of
    pictures from the player's recording and from the aim's bench. `first`: a model trained without the fights;
    with it the pictures of awake monsters (`FIGHTS`) are labelled too. The ten screenshots boxed by eye are not
    trained on: they are the score (`score`)."""
    rng, labels, n = random.Random(seed), Labels(), Counter()
    for part in ("train", "val"):
        for what in ("images", "labels"):
            d = SET / what / part
            d.mkdir(parents=True, exist_ok=True)
            for old in d.iterdir():
                old.unlink()
    log = []
    for i, (folder, r, zoom, dress, src) in enumerate(jobs_of(match, more)):
        im = cv2.imread(str(folder / r["f"]))
        if im is None:
            continue
        seen, doubt = labels.read(im, r["me"], zoom, dress)
        doubt = doubt + unlabelled(im, seen)
        if not seen and rng.random() > 0.45:  # empty ground is needed too, but not as most of the set
            continue
        paint_over(im, [d for d in doubt if not any(_overlap(d, b) > 0.3 for _, b, _ in seen)], rng)
        rare = any(k == "overlord" for k, _, _ in seen)  # few pictures of it: all of them train, each four times
        part = "val" if (i // 40) % 8 == 5 and not rare else "train"  # whole stretches of a walk, not every eighth picture: neighbours look alike
        name = f"{src}_{Path(r['f']).stem}"
        cv2.imwrite(str(SET / "images" / part / f"{name}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        for kind, _, _ in seen:
            n[(part, kind)] += 1
        (SET / "labels" / part / f"{name}.txt").write_text("".join(_line(k, b) for k, b, _ in seen))
        for j in range(3 if rare else 0):
            shutil.copy(SET / "images" / part / f"{name}.jpg", SET / "images" / part / f"{name}_{j}.jpg")
            shutil.copy(SET / "labels" / part / f"{name}.txt", SET / "labels" / part / f"{name}_{j}.txt")
        n[(part, "pictures")] += 1
        n[(part, "empty")] += not seen
        n[(src, "pictures")] += 1
        log.append({"name": name, "part": part, "src": src, "seen": [(k, [round(v) for v in b], s) for k, b, s in seen], "doubt": len(doubt)})
    det, lock, place = (MonsterDetector(first, "mps", conf=0.12), LockOn(), hero_place()) if first else (None, None, None)
    for i, (r, held) in enumerate(visits(_index(FIGHTS)) if first else []):
        if i % (4 if r["site"] == "river_bot" else 2):
            continue
        im = cv2.imread(str(FIGHTS / r["f"]))
        got = None if im is None else awake(im, r["site"], lock, det)
        me = place(im) if got else None
        if me is None:
            continue
        others, doubt = labels.read(im, me, but=r["site"])
        doubt = doubt + unlabelled(im, got[0] + others)
        kind = KIND_OF[r["site"]]
        if got[1] and rng.random() < 0.5:
            lock.wipe(im, kind, got[1])
        seen = got[0] + [s for s in others if not any(_overlap(s[1], b) > 0.3 for _, b, _ in got[0])]
        paint_over(im, [d for d in doubt if not any(_overlap(d, b) > 0.05 for _, b, _ in seen)], rng)
        part, name = "val" if held else "train", f"fight_{Path(r['f']).stem}"
        cv2.imwrite(str(SET / "images" / part / f"{name}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (SET / "labels" / part / f"{name}.txt").write_text("".join(_line(k, b) for k, b, _ in seen))
        for k, _, _ in seen:
            n[(part, k)] += 1
        n[(part, "pictures")] += 1
        n[("fight", "pictures")] += 1
        n[("fight " + part, kind)] += len(got[0])
        log.append({"name": name, "part": part, "src": "fight", "site": r["site"], "seen": [(k, [round(v) for v in b], h if isinstance(h, str) else round(h, 3)) for k, b, h in seen], "doubt": len(doubt)})
    (SET / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in log) + "\n")
    (SET / "data.yaml").write_text(f"path: {SET}\ntrain: images/train\nval: images/val\nnames: {json.dumps(KINDS)}\n")
    return {f"{a} {b}": v for (a, b), v in sorted(n.items())}


def _line(kind: str, box: tuple[float, float, float, float]) -> str:
    x0, y0, x1, y1 = max(0.0, box[0]), max(0.0, box[1]), min(1920.0, box[2]), min(1200.0, box[3])
    return f"{KINDS.index(kind)} {(x0 + x1) / 3840:.5f} {(y0 + y1) / 2400:.5f} {(x1 - x0) / 1920:.5f} {(y1 - y0) / 1200:.5f}\n"


def _overlap(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, w) * max(0.0, h)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def sheet(out: Path, each: int = 14, src: str = "") -> None:
    """One row a kind: boxes as labelled, the ones with the least of the monster's colours first."""
    by: dict[str, list] = {}
    for line in (SET / "labels.jsonl").read_text().splitlines():
        r = json.loads(line)
        for kind, box, share in r["seen"]:
            if not src or r["src"] == src:
                by.setdefault(kind, []).append((share, r["part"], r["name"], box))
    rows = []
    for kind in KINDS:
        v, row = sorted(by.get(kind, []), key=lambda b: (str(b[0]) if isinstance(b[0], str) else "", 0.0 if isinstance(b[0], str) else b[0], b[2])), []
        for i in np.unique(np.linspace(0, max(0, len(v) - 1), each).astype(int)) if v else []:
            share, part, name, (x0, y0, x1, y1) = v[i]
            im = cv2.imread(str(SET / "images" / part / f"{name}.jpg"))
            h, cx, cy = 0.8 * max(x1 - x0, y1 - y0), (x0 + x1) / 2, (y0 + y1) / 2
            cv2.rectangle(im, (x0, y0), (x1, y1), (0, 255, 255), 1)
            a, b = int(max(0, cx - h)), int(max(0, cy - h))
            t = cv2.resize(im[b : int(cy + h), a : int(cx + h)], (130, 130))
            cv2.putText(t, f"{share if isinstance(share, str) else round(share, 2)} {name[:1]}", (3, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
            row.append(t)
        head = np.zeros((130, 90, 3), np.uint8)
        cv2.putText(head, f"{kind}", (2, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(head, f"{len(v)}", (2, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        rows.append(np.hstack([head, *row, *[np.zeros((130, 130, 3), np.uint8)] * (each - len(row))]))
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 86])


# ---------------------------------------------------------------- the score


def score(weights: Path, device: str = "mps", conf: float = 0.4, draw: Path | None = None) -> dict:
    """The ten screenshots boxed by eye, which the training never saw: found, missed, wrong kind, on nothing."""
    det, n, tiles, off = MonsterDetector(weights, device, conf=conf), Counter(), [], []
    for shot, boxes in json.loads(REFS.read_text()).items():
        im = fit(cv2.imread(str(SHOTS / f"s{shot}.jpg")))
        got = det.find(im)
        left = list(got)
        for _, kind, *box in boxes:
            kind = "tyrant" if kind == "dark_tyrant" else kind
            best = max(left, key=lambda m: _overlap((m.x0, m.y0, m.x1, m.y1), box), default=None)
            if best is None or _overlap((best.x0, best.y0, best.x1, best.y1), box) < 0.4:
                n["missed"] += 1
                n[f"missed {kind}"] += 1
                continue
            left.remove(best)
            n["found"] += 1
            n["wrong kind"] += best.kind != kind
            off.append(float(np.hypot((best.x0 + best.x1 - box[0] - box[2]) / 2, best.y1 - box[3])))
        n["extra"] += len(left)
        for m in got:
            cv2.rectangle(im, (int(m.x0), int(m.y0)), (int(m.x1), int(m.y1)), (0, 0, 255) if m in left else (0, 255, 255), 3)
            cv2.putText(im, f"{m.kind} {m.conf:.2f}", (int(m.x0), int(m.y0) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tiles.append(cv2.resize(im, (960, 600)))
    if draw:
        cv2.imwrite(str(draw), np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles) - 1, 2)]), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return dict(n) | {"feet off, px (median, worst)": (round(float(np.median(off)), 1), round(max(off), 1)) if off else None}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="do", required=True)
    for name in ("align", "build"):
        b = sub.add_parser(name)
        b.add_argument("--match", type=Path)
        b.add_argument("--more", type=Path)
        b.add_argument("--first", type=Path, help="a model trained without the fights: with it awake monsters are labelled too")
        b.add_argument("--out", type=Path, default=SET / "patterns.jpg")
    s = sub.add_parser("sheet")
    s.add_argument("--out", type=Path, default=SET / "labels.jpg")
    s.add_argument("--src", default="")
    t = sub.add_parser("train")
    t.add_argument("--name", default="jungle_det_v1")
    t.add_argument("--base", default=str(MODELS / "mainview_det_v4" / "weights" / "last.pt"))
    t.add_argument("--epochs", type=int, default=14)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--lr0", type=float, default=0.001)
    c = sub.add_parser("score")
    c.add_argument("weights", type=Path)
    c.add_argument("--conf", type=float, default=0.4)
    c.add_argument("--draw", type=Path)
    a = p.parse_args()
    if a.do == "align":
        align(jobs_of(a.match, a.more), a.out)
    elif a.do == "build":
        for k, v in build(a.match, a.more, first=a.first).items():
            print(f"{k:24} {v}")
    elif a.do == "sheet":
        sheet(a.out, src=a.src)
        print(a.out)
    elif a.do == "train":
        from .detector import train

        train(a.name, a.base, 960, a.epochs, a.batch, "mps", data=SET / "data.yaml", lr0=a.lr0)
    else:
        print(json.dumps(score(a.weights, conf=a.conf, draw=a.draw), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
