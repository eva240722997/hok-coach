"""The lanes in the main view: minions of both sides and their siege carts, the towers and the two bases.

    uv run python -m hok.mainview.lane cut                # cut the walking minions out of the recordings made standing still
    uv run python -m hok.mainview.lane sort               # contact sheets of the cut-outs, one a kind, to look at before going on
    uv run python -m hok.mainview.lane build              # write the training set
    uv run python -m hok.mainview.lane train --name lane_det_v1
    uv run python -m hok.mainview.lane score models/lane_det_v1/weights/best.pt

An unhurt minion carries no health bar (seen 2026-12-22: ten of them in a clump beside the hero and not one bar), so
what finds minions by their bars (`live.sight.minion_bars`) is blind to a fresh wave. This detector sees their bodies.

The labels. The camera of this game never turns and does not move while the hero stands still. So the hero was walked
beside every lane of the training camp on 2026-12-22 and stood there while waves went by (`STANDS`): whatever differs
from the ground, which is the middle value of each pixel over the half minute, has walked there, and its body is the
patch that differs. Those that walk alone are cut out (`cut`), sorted by side and kind (`sort`). In a clump the
patches run into one another, and a clump is what matters most here; so clumps are put together from the cut-outs, on
the camp's own ground and under the game's own buttons, the nearer ones over the farther ones, with bars over some of
them: there every body's box is known to the pixel (`compose`). Towers and bases stand at fixed places on the map: a
picture whose hero's place on the minimap is known has each of them at a known place in it (`buildings`).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..live.sight import GROUND
from ..minimap import layers as L
from ..paths import DATA, ROOT
from .jungle import DRESS, HERO_PX, MAP_SCALE, hidden

SET = DATA / "datasets" / "lane"
LIVE = DATA / "live" / "lane_1222"
STANDS, WAY = LIVE / "stand", LIVE / "way"
MODELS = ROOT / "models"
DEFAULT = MODELS / "lane_det_v1" / "weights" / "best.pt"
# By the colour of the body, not by friend or foe: the blue side's minions are blue and the red side's red, whichever
# the player is on (seen 2026-12-22 in five recorded games, four of them played on the red side: there the minions
# with the red bars, the enemy's, have blue bodies). `minimap.layers.own_side` says which side is the player's.
KINDS = ["red_melee", "red_ranged", "red_cart", "blue_melee", "blue_ranged", "blue_cart", "red_tower", "blue_tower", "red_base", "blue_base"]
SORTS = KINDS[:6]  # the minions; the siege cart is one of them
NAMES = {"melee": "近战兵", "ranged": "远程兵", "cart": "炮车", "tower": "塔", "base": "基地"}
W, H = 1920, 1200
TOP = [(985, 0, 1330, 75)]  # the clock, the score and the locked target's health lie here: figures that change
STEP = 2  # every second picture of a stand is cut


@dataclass
class Body:
    """A minion, a tower or a base in the main view."""

    x0: float
    y0: float
    x1: float
    y1: float
    kind: str  # one of KINDS
    conf: float

    @property
    def side(self) -> str:
        """"red" or "blue": the side it was born on, whoever the player is."""
        return self.kind.partition("_")[0]

    @property
    def what(self) -> str:
        return self.kind.partition("_")[2]

    @property
    def minion(self) -> bool:
        return self.kind in SORTS

    @property
    def name(self) -> str:
        return NAMES[self.what]

    @property
    def ground(self) -> tuple[float, float]:
        """Where it stands on the glass: the middle of its box, a little above the lower edge."""
        return (self.x0 + self.x1) / 2.0, self.y1 - FOOT * (self.y1 - self.y0)


WINDOW_W = 1476  # px: how wide the part of the picture is that the aim looks at (`live.sight.reach_window`)
FOOT = 0.08  # of a body's height: how far above its box's lower edge the middle of its feet is


class LaneDetector:
    """The minions, towers and bases in a picture, surest first. An empty list is an answer: none is in view."""

    def __init__(self, weights: Path | str = DEFAULT, device: str = "mps", imgsz: int = 1280, conf: float = 0.35) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.device, self.imgsz, self.conf = device, imgsz, conf

    def find(self, frame: np.ndarray, window: tuple[int, int, int, int] | None = None) -> list[Body]:
        """`window`: only that part of the picture is looked at; the answer is in the whole picture's px. Bodies in a
        clump cover one another by up to half, so only a box that is nearly another's twin is dropped."""
        x, y, x1, y1 = window or (0, 0, frame.shape[1], frame.shape[0])
        size = self.imgsz if window else int(np.ceil(frame.shape[1] * self.imgsz / WINDOW_W / 32)) * 32  # bodies as large as in the aim's window
        r = self.model.predict(frame[y:y1, x:x1], device=self.device, imgsz=size, conf=self.conf, iou=0.6, verbose=False, agnostic_nms=True)[0]
        out = [Body(*(float(v) + o for v, o in zip(box, (x, y, x, y))), kind=KINDS[int(c)], conf=float(p)) for box, c, p in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())]
        return sorted(out, key=lambda b: -b.conf)


def under(row: float) -> float:
    """How much larger something on this row of the picture is drawn than on the hero's own row."""
    return 1.0 / (1.0 - GROUND.beta * (GROUND.to_world((HERO_PX[0], row), HERO_PX)[1]))


def dress_mask() -> np.ndarray:
    """1 where the field is seen, 0 under what the game and the app draw over it."""
    m = np.ones((H, W), np.uint8)
    for x0, y0, x1, y1 in DRESS + TOP:
        m[max(0, int(y0)) : int(y1) + 1, max(0, int(x0)) : int(x1) + 1] = 0
    return m


# ---------------------------------------------------------------- cut-outs


# Where minions stood still for most of a stand, so that the middle value of the pixels has them in it (looked up by eye).
BUSY = {
    "a": [(600, 610, 900, 880), (960, 420, 1160, 620)],
    "bot_16": [(1120, 0, 1380, 130)],
    "bot_30": [(560, 0, 830, 180)],
    "mid_34": [(1000, 230, 1330, 520)],
    "mid_86": [(840, 380, 1100, 560)],
    "enemy_base": [(740, 610, 1060, 800)],
    "red_a": [(0, 780, 300, 1110)],
    "red_b": [(870, 400, 1020, 530)],
    "red_c": [(800, 540, 1010, 690), (980, 410, 1080, 520)],
    "red_d": [(730, 540, 1010, 690), (1040, 440, 1200, 570)],
    "red_e": [(820, 540, 1010, 690), (870, 430, 990, 530)],
    "red_f": [(670, 330, 770, 430), (1000, 420, 1210, 600), (900, 540, 1060, 660)],
    "red_g": [(630, 530, 790, 660), (820, 420, 1150, 680), (60, 740, 380, 1090)],
    "red_h": [(630, 420, 1150, 690), (60, 740, 400, 1100)],
}


def busy(stand: str) -> list[tuple[int, int, int, int]]:
    return next((b for name, b in BUSY.items() if stand == name or stand.startswith(name + "_")), [])


def ground_of(ims: list[np.ndarray], stand: str = "", n: int = 61) -> np.ndarray:
    """The field without those who walk on it: the middle value of each pixel over the whole recording, and where
    minions stood still, that of the pictures in which none of them is near the pixel."""
    pick = [ims[i] for i in np.unique(np.linspace(0, len(ims) - 1, n).astype(int))]
    out = np.zeros_like(pick[0])
    for y in range(0, H, 100):
        out[y : y + 100] = np.median(np.stack([p[y : y + 100] for p in pick]), axis=0).astype(np.uint8)
    for x0, y0, x1, y1 in busy(stand):
        v = np.stack([im[y0:y1, x0:x1] for im in ims[::3]]).astype(np.float32)
        for t in v:
            red, blue = sides(t.astype(np.uint8))
            t[cv2.dilate((red | blue).astype(np.uint8), np.ones((23, 19), np.uint8)) > 0] = np.nan
        few = np.isfinite(v[..., 0]).sum(axis=0) < 4
        v[:, few] = 0.0
        part = np.nanmedian(v, axis=0).astype(np.uint8)
        out[y0:y1, x0:x1] = cv2.inpaint(part, cv2.dilate(few.astype(np.uint8), np.ones((3, 3), np.uint8)), 5, cv2.INPAINT_TELEA)
    return out


def sides(im: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the red of the enemy's minions, the blue of our own)."""
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((h <= 8) | (h >= 170)) & (s > 120) & (v > 60), (h >= 98) & (h <= 118) & (s > 110) & (v > 50)


def walkers(im: np.ndarray, ground: np.ndarray, seen: np.ndarray) -> list[dict]:
    """The patches of a picture that differ from the ground: box, mask, and the share of each side's colour in it."""
    d = cv2.GaussianBlur(cv2.absdiff(im, ground).max(axis=2), (3, 3), 0)
    m = ((d > 24) & (seen > 0)).astype(np.uint8)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    red, blue = sides(im)
    out = []
    for i in range(1, n):
        x, y, w, h, a = (int(t) for t in st[i])
        if a < 300:
            continue
        on = lab[y : y + h, x : x + w] == i
        near = seen[max(0, y - 3) : y + h + 3, max(0, x - 3) : x + w + 3]
        cut = x < 3 or y < 3 or x + w > W - 3 or y + h > H - 3 or bool((near == 0).any())
        out.append({"box": (x, y, x + w, y + h), "on": on, "area": a, "red": float(red[y : y + h, x : x + w][on].mean()), "blue": float(blue[y : y + h, x : x + w][on].mean()), "cut": cut})
    return out


def _stand(folder: Path) -> tuple[str, list[dict]]:
    """One recording's cut-outs, written as pictures with their masks."""
    cv2.setNumThreads(1)
    files = sorted(folder.glob("*.jpg"))
    ims = [im for im in (cv2.imread(str(f)) for f in files) if im is not None and im.shape[:2] == (H, W)]
    if len(ims) < 40:
        return folder.name, []
    ground, seen = ground_of(ims, folder.name), dress_mask()
    (SET / "ground").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(SET / "ground" / f"{folder.name}.jpg"), ground, [cv2.IMWRITE_JPEG_QUALITY, 95])
    out_dir = SET / "cutouts" / folder.name
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    found = [(k, w) for k in range(0, len(ims), STEP) for w in walkers(ims[k], ground, seen)]
    # What sways where it is -- a sleeping monster, a banner, water -- is found at one place in most of the pictures.
    at = Counter((round((w["box"][0] + w["box"][2]) / 40), round((w["box"][1] + w["box"][3]) / 40)) for _, w in found)
    rows, many = [], 0.45 * len(ims) / STEP
    for k, w in found:
        x0, y0, x1, y1 = w["box"]
        z = under(y1)
        if w["cut"] or max(w["red"], w["blue"]) < 0.08 or not 22 < (x1 - x0) / z < 74 or not 26 < (y1 - y0) / z < 84:
            continue
        cx, cy = round((x0 + x1) / 40), round((y0 + y1) / 40)
        if sum(at[(cx + i, cy + j)] for i in (-1, 0, 1) for j in (-1, 0, 1)) > many:
            continue
        mask = np.zeros((y1 - y0 + 4, x1 - x0 + 4), np.uint8)
        mask[2:-2, 2:-2] = w["on"] * 255
        shape, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(mask, shape, -1, 255, -1)  # holes: what is as dark as the ground under it
        im = ims[k][max(0, y0 - 2) : y1 + 2, max(0, x0 - 2) : x1 + 2]
        name = f"{k:04d}_{x0}_{y0}.png"
        cv2.imwrite(str(out_dir / name), np.dstack([im, mask]))
        rows.append({"f": f"{folder.name}/{name}", "side": "red" if w["red"] > w["blue"] else "blue", "w": round((x1 - x0) / z, 1), "h": round((y1 - y0) / z, 1), "z": round(z, 4), "area": round(w["area"] / z / z), "red": round(w["red"], 3), "blue": round(w["blue"], 3)})
    return folder.name, rows


def cut(folders: list[Path]) -> None:
    """Cut the walkers out of every recording (`cutouts.jsonl`)."""
    SET.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        got = list(pool.map(_stand, folders))
    with (SET / "cutouts.jsonl").open("w") as fh:
        for name, rows in got:
            print(f"{name:32} {len(rows):5}  red {sum(r['side'] == 'red' for r in rows):4}  blue {sum(r['side'] == 'blue' for r in rows):4}")
            for r in rows:
                fh.write(json.dumps(r) + "\n")


# ---------------------------------------------------------------- which is which

CANVAS = (76, 92)  # px on the hero's row: a cut-out's feet stand at the middle of the lower edge


def rgba(row: dict) -> np.ndarray:
    return cv2.imread(str(SET / "cutouts" / row["f"]), cv2.IMREAD_UNCHANGED)


def stamp(im: np.ndarray, z: float) -> np.ndarray:
    """A cut-out as it is compared with others: on grey, at the size of the hero's row, a quarter as fine."""
    im = cv2.resize(im, None, fx=1 / z, fy=1 / z, interpolation=cv2.INTER_AREA)
    a = im[..., 3:].astype(np.float32) / 255.0
    c = im[..., :3] * a + 120.0 * (1 - a)
    w, h = CANVAS
    c, a = c[-h:, max(0, (c.shape[1] - w) // 2) :][:, :w], a[-h:, max(0, (a.shape[1] - w) // 2) :][:, :w]
    out = np.full((h, w, 4), 120.0, np.float32)
    out[..., 3] = 0.0
    y, x = h - c.shape[0], (w - c.shape[1]) // 2
    out[y:, x : x + c.shape[1], :3], out[y:, x : x + c.shape[1], 3] = c, a[..., 0] * 255.0
    return cv2.resize(cv2.GaussianBlur(out, (0, 0), 1.5), (w // 4, h // 4), interpolation=cv2.INTER_AREA).ravel()


def cutouts() -> list[dict]:
    return [json.loads(line) for line in (SET / "cutouts.jsonl").read_text().splitlines()]


def groups(rows: list[dict], k: int = 60, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """(which group each cut-out is in, the groups' middles): those that look alike."""
    x = np.stack([stamp(rgba(r), r["z"]) for r in rows]).astype(np.float32)
    cv2.setRNGSeed(seed)
    _, who, mid = cv2.kmeans(x, min(k, len(x)), None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.1), 4, cv2.KMEANS_PP_CENTERS)
    return who.ravel(), mid


def group_sheet(rows: list[dict], who: np.ndarray, out: Path, each: int = 13) -> None:
    """One row a group: its number, how many, and some of them, for the groups to be named by eye (`NAMED`)."""
    lines = []
    for g in range(who.max() + 1):
        v = np.flatnonzero(who == g)
        line = [np.full((96, 60, 3), 40, np.uint8)]
        cv2.putText(line[0], str(g), (4, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(line[0], str(len(v)), (4, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        for i in v[np.unique(np.linspace(0, len(v) - 1, each).astype(int))] if len(v) else []:
            im, z = rgba(rows[i]), 1.05 / rows[i]["z"]
            im = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_AREA)[-94:, :80]
            a, t = im[..., 3:] / 255.0, np.full((96, 82, 3), 120, np.uint8)
            t[96 - im.shape[0] : 96, : im.shape[1]] = (im[..., :3] * a + 120 * (1 - a)).astype(np.uint8)
            line.append(t)
        lines.append(np.hstack(line + [np.full((96, 82, 3), 40, np.uint8)] * (each + 1 - len(line))))
    half = (len(lines) + 1) // 2
    lines += [np.zeros_like(lines[0])] * (2 * half - len(lines))
    cv2.imwrite(str(out), np.hstack([np.vstack(lines[:half]), np.vstack(lines[half:])]), [cv2.IMWRITE_JPEG_QUALITY, 86])


NAMED = SET / "named.npz"  # stamps of cut-outs that were named by eye, and their names ("" for what is no minion)


def name_groups(rows: list[dict], who: np.ndarray, names: dict[int, str]) -> None:
    """Keep the stamps of the groups named by eye: later cut-outs are sorted by the ones they look most like."""
    x = np.stack([stamp(rgba(r), r["z"]) for r in rows]).astype(np.float32)
    keep = [i for i in range(len(rows)) if int(who[i]) in names]
    y = np.array([names[int(who[i])] for i in keep])
    if NAMED.exists():
        with np.load(NAMED, allow_pickle=False) as z:
            x, y = np.vstack([z["x"], x[keep]]), np.concatenate([z["y"], y])
    else:
        x = x[keep]
    np.savez_compressed(NAMED, x=x.astype(np.float16), y=y)


def sort(rows: list[dict], far: float = 1.0) -> list[str]:
    """The kind of each cut-out: that of the named ones it looks most like, "" when they do not agree or it is like none."""
    with np.load(NAMED, allow_pickle=False) as z:
        x, y = z["x"].astype(np.float32), z["y"]
    out = []
    for r in rows:
        s = stamp(rgba(r), r["z"])
        d = np.sqrt(((x - s) ** 2).mean(axis=1))
        near = np.argsort(d)[:5]
        name, n = Counter(y[near].tolist()).most_common(1)[0]
        if d[near[0]] < 1.0:  # it was named itself
            name, n = str(y[near[0]]), 5
        out.append(name if n >= 4 and d[near[0]] < 26.0 * far else "")
    return out


def kind_sheet(rows: list[dict], sorts: list[str], kind: str, out: Path, across: int = 26, most: int = 520) -> int:
    """All cut-outs taken for one kind, small, side by side, each with its number: whatever is wrong among them is seen at once."""
    v = [i for i, k in enumerate(sorts) if k == kind]
    show = [v[i] for i in np.unique(np.linspace(0, len(v) - 1, most).astype(int))] if v else []
    tiles = []
    for i in show:
        im, z = rgba(rows[i]), 1.0 / rows[i]["z"]
        im = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_AREA)[-84:, :72]
        a, t = im[..., 3:] / 255.0, np.full((98, 74, 3), 120, np.uint8)
        t[84 - im.shape[0] : 84, : im.shape[1]] = (im[..., :3] * a + 120 * (1 - a)).astype(np.uint8)
        cv2.putText(t, str(i), (2, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
        tiles.append(t)
    if tiles:
        tiles += [np.full((98, 74, 3), 40, np.uint8)] * (-len(tiles) % across)
        cv2.imwrite(str(out), np.vstack([np.hstack(tiles[i : i + across]) for i in range(0, len(tiles), across)]), [cv2.IMWRITE_JPEG_QUALITY, 86])
    return len(v)


# ---------------------------------------------------------------- towers and bases

# Their boxes about the place the minimap's table gives them, px on the hero's row, read off the average of the pictures
# of each (2026-12-22): from the foot to the tip. The red side's tower is a tall figure, the blue side's a low blade of
# crystal; and where the bar hangs over each.
BODY = {"red_tower": (-44, -162, 42, 8), "blue_tower": (-50, -112, 28, 32), "red_base": (-112, -136, 120, 65), "blue_base": (-122, -108, 108, 76)}
BAR = {"red_tower": (-116, -184, 116, -164), "blue_tower": (-108, -172, 92, -124), "red_base": (-180, -166, 180, -140), "blue_base": (-160, -128, 145, -112)}
OFF = {"ally_bot_1": (-8, 20), "enemy_top_1": (0, -55)}  # two first towers of the camp's map stand a little beside the table's place


def buildings(me: tuple[float, float], table: tuple = L.TURNED, own: str = "blue") -> list[tuple[str, tuple[float, float, float, float], tuple[float, float, float, float]]]:
    """(kind, box, where its bar is) of every tower and base near enough to be in a picture taken from this place.
    `own`: the side the player is on; the camp's is the blue one, on the map drawn `TURNED`."""
    other = "red" if own == "blue" else "blue"
    out = []
    for s in table:
        if s.kind not in ("tower", "base"):
            continue
        dx, dy = (s.x - me[0]) * MAP_SCALE, (s.y - me[1]) * MAP_SCALE
        if abs(dx) > 5.0 or not -4.2 < dy < 4.4:
            continue
        x, y = GROUND.to_screen(dx, dy, HERO_PX)
        z = 1.0 / (1.0 - GROUND.beta * dy)
        kind, off = (own if s.team == "ally" else other) + "_" + s.kind, OFF.get(s.name, (0, 0))
        box, bar = (tuple((v + off[i % 2]) * z + (x, y)[i % 2] for i, v in enumerate(b)) for b in (BODY[kind], BAR[kind]))
        if box[2] > 8 and box[0] < W - 8 and box[3] > 8 and box[1] < H - 8:
            out.append((kind, box, bar))
    return out


def barred(im: np.ndarray, foe: bool, bar: tuple[float, float, float, float]) -> float | None:
    """The share of the place of a building's bar that is in its colour (red the enemy's, blue our own, whatever the
    building's own side is); None where that place is not seen."""
    if hidden(bar, DRESS + TOP) > 0.5:
        return None
    x0, y0, x1, y1 = max(0, int(bar[0])), max(0, int(bar[1]) - 14), min(W, int(bar[2])), min(H, int(bar[3]) + 14)
    hsv = cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    on = ((h <= 6) | (h >= 174)) & (s > 130) & (v > 130) if foe else (h >= 104) & (h <= 114) & (s > 110) & (v > 150)
    return float(on.any(axis=0).mean())


# ---------------------------------------------------------------- the training set

# A hurt minion's bar, read off the camp (`live.sight.minion_bars`): how wide, 8 px high, and how far its lower edge
# hangs over the feet; the health left from the left, black after it.
BAR_W, BAR_H, BAR_UP = {"melee": 75, "ranged": 75, "cart": 99}, 8, 39
LEFT = {"foe": (84, 84, 214), "own": (74, 178, 92)}  # BGR: the enemy's pink-red, our own green, whatever the body's colour


class Crowd:
    """Puts minions into a picture of the camp in which there are none, and says where each one's body is."""

    def __init__(self, seed: int, rows: list[dict], kinds: list[str]) -> None:
        self.rng = np.random.default_rng(seed)
        self.seen = dress_mask()
        self.of: dict[str, list[tuple[np.ndarray, float]]] = {k: [] for k in SORTS}
        for r, kind in zip(rows, kinds):
            if kind:
                im = rgba(r)
                im[..., 3] = cv2.erode(im[..., 3], np.ones((2, 2), np.uint8))  # the rim is half ground
                self.of[kind].append((im, r["z"]))

    def _places(self, n: int) -> np.ndarray:
        """Where the feet of one side's minions are: a clump, a column on the march, or one here and there."""
        g, how = self.rng, self.rng.random()
        mid = np.array([g.uniform(420, 1500), g.uniform(250, 1010)]) if g.random() < 0.75 else np.array([g.uniform(60, 1860), g.uniform(120, 1160)])
        if how < 0.55:
            spread, out = np.array([g.uniform(26, 85), g.uniform(18, 60)]), []
            for _ in range(60 * n):
                q = mid + g.normal(size=2) * spread
                if all(np.hypot(*((q - o) * (1.0, 1.35))) > g.uniform(17, 34) for o in out):
                    out.append(q)
                if len(out) == n:
                    break
            return np.array(out)
        if how < 0.85:
            a, gap = g.uniform(0, 2 * np.pi), g.uniform(34, 75)
            return mid + np.arange(n)[:, None] * gap * np.array([np.cos(a), 0.7 * np.sin(a)]) + g.normal(size=(n, 2)) * 9
        return np.column_stack([g.uniform(60, 1860, n), g.uniform(120, 1170, n)])

    def add(self, im: np.ndarray, keep: tuple[int, int, int, int] | None = None) -> list[tuple[str, tuple[float, float, float, float], float]]:
        """Paint a wave or two into the picture; (kind, box of the whole body, share of it that can be seen) of each.
        `keep`: a part of the picture that stays as it is, on top of them."""
        g, todo, under_all, seen = self.rng, [], im.copy(), self.seen
        if keep is not None:
            seen = seen.copy()
            seen[keep[1] : keep[3], keep[0] : keep[2]] = 0
        self.own = "blue" if g.random() < 0.65 else "red"  # whose bars are green: the player may be on either side
        for side in ("red", "blue"):
            for _ in range(int(g.choice([0, 1, 2], p=[0.18, 0.62, 0.20]))):
                n = int(g.choice([1, 2, 3, 4, 5, 6, 7, 8, 10], p=[0.12, 0.10, 0.14, 0.13, 0.13, 0.14, 0.10, 0.09, 0.05]))
                for q in self._places(n):
                    kind = f"{side}_{g.choice(['melee', 'ranged', 'cart'], p=[0.36, 0.36, 0.28])}"
                    if self.of[kind]:
                        todo.append((float(q[1]), float(q[0]), kind))
        who, spots, bars = np.full((H, W), -1, np.int16), [], []
        for i, (y, x, kind) in enumerate(sorted(todo)):  # the farther ones first: the nearer cover them
            cut_, z0 = self.of[kind][int(g.integers(len(self.of[kind])))]
            z = under(y) / z0 * g.uniform(0.94, 1.06)
            s = cv2.resize(cut_, None, fx=z, fy=z, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR)
            if g.random() < 0.35:
                s = s[:, ::-1]
            h, w = s.shape[:2]
            x0, y0 = int(round(x - w / 2)), int(round(y - h))
            a, b, c, d = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
            if c - a < 12 or d - b < 12:
                continue
            s = s[b - y0 : d - y0, a - x0 : c - x0]
            alpha = cv2.GaussianBlur(s[..., 3], (3, 3), 0).astype(np.float32)[..., None] / 255.0
            body = np.clip(s[..., :3].astype(np.float32) * g.uniform(0.9, 1.1), 0, 255)
            im[b:d, a:c] = (body * alpha + im[b:d, a:c] * (1 - alpha)).astype(np.uint8)
            who[b:d, a:c][s[..., 3] > 127] = i
            spots.append((i, kind, (a, b, c, d), int((cut_[..., 3] > 127).sum() * z * z)))
            if g.random() < 0.42:
                bars.append((x, y, kind))
        for x, y, kind in bars:
            self._bar(im, who, x, y, kind)
        im[seen == 0] = under_all[seen == 0]  # the game's buttons and the player's bar lie over the field
        who[seen == 0] = -1
        n_of = np.bincount(who[who >= 0].ravel(), minlength=len(todo) + 1)
        return [(kind, box, float(n_of[i]) / max(1, whole)) for i, kind, box, whole in spots]

    def _bar(self, im: np.ndarray, who: np.ndarray, x: float, y: float, kind: str) -> None:
        g, w = self.rng, BAR_W[kind.partition("_")[2]]
        x0, y1 = int(round(x - w / 2 + g.normal() * 2)), int(round(y - BAR_UP * under(y) + g.normal() * 2))
        y0, left = y1 - BAR_H, int(w * g.choice([g.uniform(0.02, 1.0), g.uniform(0.02, 0.4)]))
        if x0 < 1 or y0 < 1 or x0 + w >= W - 1 or y1 >= H - 1:
            return
        im[y0 - 1 : y1 + 1, x0 - 1 : x0 + w + 1] = (12, 12, 12)
        im[y0:y1, x0 : x0 + left] = np.clip(np.array(LEFT["own" if kind.startswith(self.own) else "foe"]) + g.integers(-14, 15, 3), 0, 255)
        who[y0 - 1 : y1 + 1, x0 - 1 : x0 + w + 1] = -1


def cleared(im: np.ndarray, ground: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """A picture of a stand with everybody who walks taken out: the ground where they are."""
    d = cv2.GaussianBlur(cv2.absdiff(im, ground).max(axis=2), (3, 3), 0)
    m = cv2.dilate(((d > 22) & (seen > 0)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    out = im.copy()
    out[m] = ground[m]
    return out


SHOTS = SET / "shots.json"  # minions in pictures the player cut out of recordings (`LIVE / "shots"`), boxed by eye; "?" is painted over
CROP = (1108, 830)  # px of the picture a training image shows: at 960 px wide as large as the aim's window is at 1280


def paste_shot(im: np.ndarray, rng: np.random.Generator, seen: np.ndarray, boxes: dict) -> tuple[list, tuple[int, int, int, int]] | None:
    """Lay one of the player's cut-outs into a picture, at the size minions have there: (its labels, where it lies)."""
    name = str(rng.choice(list(boxes)))
    shot = cv2.imread(str(LIVE / "shots" / f"{name}.png"))
    if shot is None:
        return None
    big = {"u15": 0.34, "u14": 0.62}.get(name, 0.72)  # bodies there are 1.3 to 2.6 times as large as on the tablet
    y = rng.uniform(300, 1000)
    z = big * under(y) * rng.uniform(0.8, 1.25)
    shot, k = shot.copy(), []
    for kind, x0, y0, x1, y1 in boxes[name]:
        if kind == "?":
            shot[max(0, y0) : y1, max(0, x0) : x1] = rng.integers(30, 120, 3)
        else:
            k.append((kind, (x0 * z, y0 * z, x1 * z, y1 * z)))
    shot = cv2.resize(shot, None, fx=z, fy=z, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR)
    h, w = shot.shape[:2]
    x, y = int(rng.uniform(280, 1560 - w)), int(np.clip(y - h / 2, 120, 1080 - h))
    if (seen[y : y + h, x : x + w] == 0).mean() > 0.1:
        return None
    im[y : y + h, x : x + w] = shot
    return [(kind, (b[0] + x, b[1] + y, b[2] + x, b[3] + y)) for kind, b in k], (x, y, x + w, y + h)


def _within(a: tuple, b: tuple) -> float:
    """The share of box `a` that lies in box `b`."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h) / max(1.0, (a[2] - a[0]) * (a[3] - a[1]))


def save(name: str, part: str, im: np.ndarray, labels: list[tuple[str, tuple]], rng: np.random.Generator) -> list[str]:
    """Write one crop of a picture with its labels; the kinds in it."""
    w, h = CROP
    aim = [b for _, b in labels if b[2] - b[0] < 200]
    if aim and rng.random() < 0.8:  # about somebody, so that few crops are empty
        b = aim[int(rng.integers(len(aim)))]
        cx, cy = (b[0] + b[2]) / 2 + rng.uniform(-0.42, 0.42) * w, (b[1] + b[3]) / 2 + rng.uniform(-0.42, 0.42) * h
    else:
        cx, cy = rng.uniform(w / 2, W - w / 2), rng.uniform(h / 2, H - h / 2)
    x0, y0 = int(np.clip(cx - w / 2, 0, W - w)), int(np.clip(cy - h / 2, 0, H - h))
    crop, lines, kinds = im[y0 : y0 + h, x0 : x0 + w].copy(), [], []
    for kind, b in labels:
        b = (b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0)
        share = _within(b, (0, 0, w, h))
        if share <= 0:
            continue
        a = (max(0.0, b[0]), max(0.0, b[1]), min(float(w), b[2]), min(float(h), b[3]))
        if share < 0.35:  # the rim of somebody: neither here nor not here
            crop[int(a[1]) : int(a[3]) + 1, int(a[0]) : int(a[2]) + 1] = rng.integers(20, 120, 3)
            continue
        kinds.append(kind)
        lines.append(f"{KINDS.index(kind)} {(a[0] + a[2]) / 2 / w:.5f} {(a[1] + a[3]) / 2 / h:.5f} {(a[2] - a[0]) / w:.5f} {(a[3] - a[1]) / h:.5f}\n")
    cv2.imwrite(str(SET / "images" / part / f"{name}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 93])
    (SET / "labels" / part / f"{name}.txt").write_text("".join(lines))
    return kinds


def standing(im: np.ndarray, me: tuple[float, float] | None) -> tuple[list, list]:
    """(the towers and bases to be seen in a picture, boxes to paint over: where one may or may not be)."""
    out, doubt = [], []
    for kind, box, bar in buildings(me) if me else []:
        if hidden(box, DRESS + TOP) > 0.6:
            continue
        lit = barred(im, kind.startswith("red"), bar)
        if lit is not None and lit < 0.3:  # its bar should be there and is not
            doubt.append(box)
        else:
            out.append((kind, box))
    return out, doubt


def _work(job: tuple) -> Counter:
    """One worker's share of the training set: (what, seed, [(picture, the hero's place, its stand, its walkers)], cut-outs, their kinds, train or val)."""
    what, seed, items, rows, sorts, part = job
    cv2.setNumThreads(1)
    rng, crowd, n, seen = np.random.default_rng(seed), Crowd(seed, rows, sorts), Counter(), dress_mask()
    shots, grounds = json.loads(SHOTS.read_text()), {}
    for i, (path, me, stand, walk) in enumerate(items):
        im = cv2.imread(path)
        if im is None or im.shape[:2] != (H, W):
            continue
        labels, doubt = standing(im, me)
        if stand:
            if stand not in grounds:
                grounds[stand] = cv2.imread(str(SET / "ground" / f"{stand}.jpg"))
            whole, im = im, cleared(im, grounds[stand], seen)
            for x0, y0, x1, y1 in busy(stand):  # who stood there is known to nobody: neither here nor not here
                im[y0:y1, x0:x1] = rng.integers(20, 120, 3)
            for kind, f, x0, y0 in walk:  # those who walk alone and are known stay where they were
                m = cv2.dilate(cv2.imread(str(SET / "cutouts" / f), cv2.IMREAD_UNCHANGED)[..., 3], np.ones((5, 5), np.uint8)) > 0
                a, b = max(0, x0 - 2), max(0, y0 - 2)
                at = (slice(b, b + m.shape[0]), slice(a, a + m.shape[1]))
                im[at][m] = whole[at][m]
                labels.append((kind, (a + 2, b + 2, a + m.shape[1] - 2, b + m.shape[0] - 2)))
        for x0, y0, x1, y1 in doubt:
            im[max(0, int(y0)) : int(y1) + 1, max(0, int(x0)) : int(x1) + 1] = rng.integers(20, 120, 3)
        if what == "crowd":
            laid = paste_shot(im, rng, seen, shots) if rng.random() < 0.3 and part == "train" else None
            labels += [(k, box) for k, box, share in crowd.add(im, laid[1] if laid else None) if share >= 0.3]
            labels += laid[0] if laid else []
        got = save(f"{what}_{seed:03d}_{i:04d}", part, im, labels, rng)
        n.update(got)
        n["pictures"] += 1
        n["empty"] += not got
    return n


# ---------------------------------------------------------------- real clumps

REAL = SET / "real.jsonl"  # pictures of real clumps with their labels, read by an earlier detector and the health bars, looked over by eye
HEAD = {"melee": (21, 58), "ranged": (21, 52), "cart": (29, 54)}  # half the width and the height of a body on the hero's row, px, for one of whom only the bar is known


def own_side_bars(im: np.ndarray) -> list[tuple[str, tuple, tuple[float, float]]]:
    """Every minion's bar in a picture of the camp: (the side whose colour its body wears, the bar, where it stands)."""
    from ..live import sight as SI

    out = [("red", b) for b in SI.minion_bars(im, 206.0) if not SI.on_monster_bar(im, b, 206.0)] + [("blue", b) for b in SI.minion_bars(im, 206.0, own=True)]
    return [(side, b, SI.minion_ground(b, 206.0)) for side, b in out]


def label(im: np.ndarray, det: LaneDetector, around: list[list[Body]] = (), sure: float = 0.5) -> tuple[list[tuple[str, tuple]], list[tuple]]:
    """(the bodies in a picture of real minions, the places where somebody may or may not be).

    Taken for true: what the detector is `sure` of; what it only guesses at under a health bar of that side; and what it
    guesses at where it is sure in two of the pictures taken just before and after (`around`: the camera stands still).
    In doubt: a guess with nothing to support it, and a bar with no guess under it."""
    guesses, bars = det.find(im), own_side_bars(im)
    out, doubt, held = [], [], set()
    pairs = sorted((float(np.hypot(g.ground[0] - x, g.ground[1] - y)), i, j) for i, g in enumerate(guesses) if g.minion for j, (side, _, (x, y)) in enumerate(bars) if g.side == side and abs(g.ground[0] - x) < 30 and abs(g.ground[1] - y) < 28)
    under_bar: dict[int, int] = {}
    for _, i, j in pairs:
        if i not in under_bar and j not in held:
            under_bar[i] = j
            held.add(j)
    for i, g in enumerate(guesses):
        box = (g.x0, g.y0, g.x1, g.y1)
        seen = sum(any(b.kind == g.kind and b.conf >= sure and alike(box, (b.x0, b.y0, b.x1, b.y1)) >= 0.5 for b in them) for them in around)
        if g.conf >= sure or (i in under_bar and g.conf >= 0.15) or (g.conf >= 0.2 and seen >= 2):
            out.append((g.kind, box))
        elif g.conf >= 0.25:
            doubt.append(box)
    for j, (_, b, (x, y)) in enumerate(bars):
        if j not in held:
            w, h = HEAD["cart" if b[2] - b[0] > 87 else "melee"]
            doubt.append((x - w, y - h, x + w, y + 6))
    return out, doubt


def _where(folder: Path) -> list[float] | None:
    """The hero's place on the minimap in a recording made standing still."""
    if (folder / "where.json").exists():
        return json.loads((folder / "where.json").read_text())["me"]
    log = folder / "log.jsonl"  # a wave bench's: its first line says it
    return json.loads(log.read_text().splitlines()[0]).get("me") if log.exists() else None


def label_folder(folder: Path, det: LaneDetector, n: int) -> list[dict]:
    """Labels for about `n` pictures of a recording made standing still, spread over it (`label`)."""
    files, me = sorted(folder.glob("*.jpg")), _where(folder)
    out = []
    for k in np.unique(np.linspace(2, len(files) - 3, min(n, max(1, len(files) - 4))).astype(int)) if len(files) > 8 else []:
        im = cv2.imread(str(files[k]))
        if im is None or im.shape[:2] != (H, W):
            continue
        labels, doubt = label(im, det, [det.find(cv2.imread(str(files[i]))) for i in (k - 2, k - 1, k + 1, k + 2)])
        them = [[kind, *(round(v, 1) for v in box)] for kind, box in labels if kind in SORTS or me is None]
        if them:
            out.append({"f": str(files[k].relative_to(DATA)), "me": me, "labels": them, "doubt": [[round(v, 1) for v in d] for d in doubt]})
    return out


def real_sheet(rows: list[dict], out: Path, across: int = 2, tile: tuple[int, int] = (960, 640)) -> None:
    """Pictures of real clumps with their labels, each cut to where the minions are, for the eye: number, kind (m r c), doubt in white."""
    colour, tiles = {"red": (90, 90, 255), "blue": (255, 190, 0)}, []
    for n, r in enumerate(rows):
        im = cv2.imread(str(DATA / r["f"]))
        b = np.array([v[1:] for v in r["labels"]] + r["doubt"])
        cx, cy = np.median((b[:, 0] + b[:, 2]) / 2), np.median((b[:, 1] + b[:, 3]) / 2)
        w, h = tile[0] / 1.6, tile[1] / 1.6
        x0, y0 = int(np.clip(cx - w / 2, 0, W - w)), int(np.clip(cy - h / 2, 0, H - h))
        t = cv2.resize(im[y0 : y0 + int(h), x0 : x0 + int(w)], tile, interpolation=cv2.INTER_CUBIC)
        for i, (kind, *q) in enumerate(r["labels"] + [["doubt", *d] for d in r["doubt"]]):
            p = [int(round((v - o) * 1.6)) for v, o in zip(q, (x0, y0, x0, y0))]
            side, _, what = kind.partition("_")
            cv2.rectangle(t, (p[0], p[1]), (p[2], p[3]), colour.get(side, (255, 255, 255)), 1)
            if side != "doubt":
                cv2.putText(t, f"{what[0]}{i}", (p[0] + 1, p[3] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        cv2.putText(t, f"#{r.get('n', n)} {Path(r['f']).parent.name}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        tiles.append(t)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % across)
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[i : i + across]) for i in range(0, len(tiles), across)]), [cv2.IMWRITE_JPEG_QUALITY, 88])


CROWDED = ("red_g", "red_h")  # stands with minions under the hero's own bar and the stick all the time: only their cut-outs are used
VAL = ("mid_74", "top_38", "bot_30", "red_d")  # stands whose pictures and cut-outs are not trained on


def _index(folder: Path) -> list[dict]:
    p = folder / "index.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip().endswith("}")] if p.exists() else []


def build(crowds: int, real: int, none: int, seed: int = 11) -> dict:
    """Write the training set: `crowds` pictures of waves put together from the cut-outs, `real` pictures of the stands
    with those who walk alone where they were, `none` pictures of the camp with its waves off (heroes, dummies, monsters
    and the swords' flight are in them, and no minion)."""
    from .jungle import WALKS

    rng = np.random.default_rng(seed)
    for part in ("train", "val"):
        for what in ("images", "labels"):
            shutil.rmtree(SET / what / part, ignore_errors=True)
            (SET / what / part).mkdir(parents=True)
    rows = cutouts()
    sorts = sort(rows)
    stands: dict[str, dict] = {}
    for d in sorted((SET / "ground").glob("*.jpg")):
        folder = STANDS / d.stem
        if (folder / "where.json").exists():
            stands[d.stem] = {"me": json.loads((folder / "where.json").read_text())["me"], "files": sorted(folder.glob("*.jpg")), "walk": {}}
    for r, kind in zip(rows, sorts):
        stand, _, f = r["f"].partition("/")
        if kind and stand in stands:
            k, x0, y0 = (int(v) for v in Path(f).stem.split("_"))
            stands[stand]["walk"].setdefault(k, []).append((kind, r["f"], x0, y0))
    calm = [(str(WALKS / r["f"]), r["me"], "", []) for r in _index(WALKS)]
    jobs, held = [], {n for n in stands if n.startswith(VAL)}
    for part, share in (("train", 1.0), ("val", 0.12)):
        names = [n for n in stands if (n in held) == (part == "val") and not n.startswith(CROWDED)]
        mine = [(r, k) for r, k in zip(rows, sorts) if (r["f"].partition("/")[0] in held) == (part == "val")]
        old = [c for i, c in enumerate(calm) if ((i // 40) % 8 == 5) == (part == "val")]

        def pick(v: list, n: int) -> list:
            return [v[i] for i in rng.integers(len(v), size=n)] if v else []

        ground = [(str(f), stands[n]["me"], n, []) for n in names for f in stands[n]["files"]]
        walk = [(str(stands[n]["files"][k]), stands[n]["me"], n, w) for n in names for k, w in stands[n]["walk"].items() if k < len(stands[n]["files"])]
        todo = [("crowd", pick(ground, int(0.45 * crowds * share)) + pick(old, int(0.55 * crowds * share))), ("real", pick(walk, int(real * share))), ("none", pick(old, int(none * share)))]
        for what, items in todo:
            for j in range(0, len(items), 60):
                jobs.append((what, seed * 1000 % 997 + len(jobs), items[j : j + 60], [r for r, _ in mine], [k for _, k in mine], part))
    n: Counter = Counter()
    with ProcessPoolExecutor(8) as pool:
        for job, got in zip(jobs, pool.map(_work, jobs)):
            n.update({f"{job[5]} {k}": v for k, v in got.items()})
    (SET / "data.yaml").write_text(f"path: {SET}\ntrain: images/train\nval: images/val\nnames: {json.dumps(KINDS)}\n")
    return dict(sorted(n.items()))


def sheet(out: Path, part: str = "train", n: int = 12, seed: int = 1, what: str = "") -> None:
    """Some of the training pictures with their labels drawn, to look at before training."""
    names = sorted((SET / "images" / part).glob(f"{what}*.jpg"))
    colour = {"red": (60, 60, 255), "blue": (255, 170, 0)}
    tiles = []
    for f in np.random.default_rng(seed).choice(np.array(names, dtype=object), size=min(n, len(names)), replace=False):
        im = cv2.imread(str(f))
        h, w = im.shape[:2]
        for line in (SET / "labels" / part / f"{f.stem}.txt").read_text().splitlines():
            c, cx, cy, bw, bh = (float(v) for v in line.split())
            side, _, kind = KINDS[int(c)].partition("_")
            x0, y0, x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h), int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            cv2.rectangle(im, (x0, y0), (x1, y1), colour[side], 1)
            cv2.putText(im, kind[0], (x0 + 1, y0 + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(cv2.resize(im, (831, 623), interpolation=cv2.INTER_AREA))
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 3)
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[i : i + 3]) for i in range(0, len(tiles), 3)]), [cv2.IMWRITE_JPEG_QUALITY, 86])


# ---------------------------------------------------------------- how good it is


def alike(a: tuple, b: tuple) -> float:
    """How much two boxes are the same one: the part both have of the part either has."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    both = max(0.0, w) * max(0.0, h)
    return both / max(1.0, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def score(weights: Path, most: int = 400, conf: float = 0.35) -> dict:
    """The detector on whole pictures it was not trained on, against four things that are known without it:

    - "alone": minions that walk by themselves past the stands held back (`VAL`), cut out and named by eye;
    - "bars": the enemy's hurt minions there and in the fights recorded from the aim, by their health bars
      (`live.sight.minion_bars`): under each a body must stand, a cart under a long one;
    - "none": the camp with its waves off, where every minion found is a wrong one;
    - "towers": the towers and bases that must be in view from where the hero stands."""
    from ..live import sight as SI
    from .jungle import WALKS

    rng, det, n, ms = np.random.default_rng(5), LaneDetector(weights, conf=conf), Counter(), []
    seen, rows = dress_mask(), cutouts()
    sorts = sort(rows)

    def few(v: list) -> list:
        return [v[i] for i in sorted(rng.permutation(len(v))[:most])]

    alone: dict[Path, list] = {}
    for r, kind in zip(rows, sorts):
        stand, _, f = r["f"].partition("/")
        if kind and stand.startswith(VAL):
            k, x0, y0 = (int(v) for v in Path(f).stem.split("_"))
            h, w = rgba(r).shape[:2]
            alone.setdefault(STANDS / stand, []).append((k, kind, (max(0, x0 - 2) + 2, max(0, y0 - 2) + 2, max(0, x0 - 2) + w - 2, max(0, y0 - 2) + h - 2)))
    for folder, them in alone.items():
        files, by = sorted(folder.glob("*.jpg")), {}
        for k, kind, box in them:
            by.setdefault(k, []).append((kind, box))
        for k, those in by.items():
            found = det.find(cv2.imread(str(files[k])))
            for kind, box in those:
                same = [b for b in found if alike(box, (b.x0, b.y0, b.x1, b.y1)) >= 0.45]
                n["alone"] += 1
                n["alone found"] += bool(same)
                n["alone right"] += any(b.kind == kind for b in same)
                n[f"alone {kind} {'missed' if not same else 'right' if any(b.kind == kind for b in same) else 'as ' + same[0].kind}"] += 1
    lanes = [f for d in STANDS.iterdir() if d.name.startswith(VAL) for f in sorted(d.glob("*.jpg"))[::4]] + sorted((DATA / "live" / "waves_1222").glob("*/*.jpg"))
    for f in few(lanes):
        im = cv2.imread(str(f))
        bars, bodies = [b for b in SI.minion_bars(im, 206.0) if not SI.on_monster_bar(im, b, 206.0)], None
        for b in bars:
            x, y = SI.minion_ground(b, 206.0)
            if not (0 <= y < H and 0 <= x < W) or not seen[int(max(0, y - 25)), int(x)]:
                continue
            bodies = det.find(im) if bodies is None else bodies
            near = sorted((float(np.hypot(m.ground[0] - x, m.ground[1] - y)), i) for i, m in enumerate(bodies) if m.minion and abs(m.ground[0] - x) < 35 and abs(m.ground[1] - y) < 33)
            wide = b[2] - b[0] > sum(SI.MINION_W) / 2 * 206.0
            n["bars"] += 1
            n["bars found"] += bool(near)
            n["bars right"] += bool(near) and bodies[near[0][1]].side == "red" and (bodies[near[0][1]].what == "cart") == wide
    calm = [WALKS / r["f"] for i, r in enumerate(_index(WALKS)) if (i // 40) % 8 == 5]
    for f in few(calm):
        im = cv2.imread(str(f))
        window = SI.reach_window(HERO_PX, im.shape)
        t = time.perf_counter()
        found = [b for b in det.find(im, window) if b.minion]
        ms.append((time.perf_counter() - t) * 1000)
        n["none"] += 1
        n["none with one"] += bool(found)
        n["none minions"] += len(found)
    for d in [d for d in STANDS.iterdir() if d.name.startswith(VAL)]:
        me = json.loads((d / "where.json").read_text())["me"]
        for f in sorted(d.glob("*.jpg"))[::40]:
            im = cv2.imread(str(f))
            found, known = det.find(im), standing(im, me)[0]
            for kind, box in known:
                n["towers"] += 1
                n["towers right"] += any(b.kind == kind and alike(box, (b.x0, b.y0, b.x1, b.y1)) >= 0.45 for b in found)
    return dict(n) | {"ms": round(float(np.median(ms)), 1) if ms else None}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="do", required=True)
    c = sub.add_parser("cut")
    c.add_argument("more", nargs="*", type=Path, help="other folders of pictures made standing still")
    k = sub.add_parser("sort")
    k.add_argument("--out", type=Path, default=SET, help="where the sheets go, one a kind")
    b = sub.add_parser("build")
    b.add_argument("--crowds", type=int, default=2600)
    b.add_argument("--real", type=int, default=700)
    b.add_argument("--none", type=int, default=600)
    s = sub.add_parser("sheet")
    s.add_argument("--out", type=Path, default=SET / "labels.jpg")
    s.add_argument("--part", default="train")
    s.add_argument("--what", default="")
    s.add_argument("--seed", type=int, default=1)
    t = sub.add_parser("train")
    t.add_argument("--name", default="lane_det_v1")
    t.add_argument("--base", default=str(MODELS / "jungle_det_v2" / "weights" / "last.pt"))
    t.add_argument("--epochs", type=int, default=14)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--lr0", type=float, default=0.001)
    q = sub.add_parser("label")
    q.add_argument("folders", nargs="+", type=Path, help="recordings of real clumps made standing still")
    q.add_argument("--weights", type=Path, default=DEFAULT)
    q.add_argument("--each", type=int, default=40, help="pictures of each recording")
    r = sub.add_parser("score")
    r.add_argument("weights", type=Path)
    r.add_argument("--conf", type=float, default=0.35)
    a = p.parse_args()
    if a.do == "cut":
        cut(sorted(d for d in STANDS.iterdir() if (d / "where.json").exists()) + a.more)
    elif a.do == "sort":
        rows = cutouts()
        sorts = sort(rows)
        for kind in SORTS + [""]:
            print(f"{kind or 'none of them':14} {kind_sheet(rows, sorts, kind, a.out / f'sorted_{kind or "none"}.jpg')}")
    elif a.do == "build":
        for k, v in build(a.crowds, a.real, a.none).items():
            print(f"{k:24} {v}")
    elif a.do == "sheet":
        sheet(a.out, a.part, what=a.what, seed=a.seed)
        print(a.out)
    elif a.do == "label":
        det = LaneDetector(a.weights, conf=0.1)
        old = [r for r in (json.loads(line) for line in REAL.read_text().splitlines()) if Path(r["f"]).parent.name not in {d.name for d in a.folders}] if REAL.exists() else []
        for d in a.folders:
            got = label_folder(d.resolve(), det, a.each)
            old += got
            print(f"{d.name:28} pictures {len(got):4}  minions {sum(len(r['labels']) for r in got):5}  in doubt {sum(len(r['doubt']) for r in got):4}", flush=True)
        REAL.write_text("".join(json.dumps(r) + "\n" for r in old))
    elif a.do == "score":
        for k, v in sorted(score(a.weights, conf=a.conf).items()):
            print(f"{k:32} {v}")
    else:
        from .detector import train

        train(a.name, a.base, 960, a.epochs, a.batch, "mps", data=SET / "data.yaml", lr0=a.lr0)


if __name__ == "__main__":
    main()
