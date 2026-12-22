"""Hero health bars in the main view, found by the game's own drawing rules.

A hero's bar is a rigid thing: a dark round badge with his level, then a framed bar whose upper stripe is his
health -- green for the player, blue for a teammate, red for an enemy -- with a thin stripe below it. A minion's
bar is a third as wide, half as high and has no badge; a tower's is wider and has no badge either. So a bar is
taken as a hero's when a stripe of the right height starts beside a dark disc of the right size.

Everything is measured in units of the bar's own inner width `W`, which differs from video to video (the
device's aspect, a cropped upload) and is measured for each (`calibrate`). Nothing here knows a pixel position.

This is the rule that labels training pictures for the detector (`hok.mainview.dataset`): it answers with
what it is sure of, and says when a picture holds something it could not settle (`Found.unsure`), so that
picture can be left out instead of teaching the detector that a hero is background.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# Shapes, as shares of the bar's inner width W. Measured on a tablet recording (W = 209 px) and a 1080p upload
# (W = 190 px); the two agree to a pixel.
HP_H = 0.080  # the health stripe's height
BADGE_R = 0.134  # the level badge's radius
BADGE_DX = -0.134  # its centre, from the stripe's left end
BADGE_DY = 0.057  # ... and from the stripe's top
FRAME_H = 0.145  # the whole framed bar's height (health stripe, gap, lower stripe), from just above the stripe

TEAM_OF = {"green": "self", "blue": "ally", "red": "enemy"}


@dataclass
class Bar:
    """One hero's bar. `x, y, w, h` is the framed bar without the badge, in the picture's pixels."""

    x: float
    y: float
    w: float
    h: float
    team: str  # "self", "ally" or "enemy"
    fill: float  # the share of the health stripe that is filled
    badge: float  # how much of the level badge is there, 0..1
    rest: float  # how much of the unfilled part looks like an empty bar, 0..1 (1 when the bar is full)
    conf: float
    # The health stripe as it was measured, to tell a tower's or a monster's bar from a hero's where the place
    # of the level badge happens to be dark: theirs is a tenth wider, a quarter thinner and has no ticks.
    wide: float = 1.0  # the stripe's width over the bar's inner width (more than 1 only on a bar that is not a hero's)
    thick: float = 1.0  # its height over a hero stripe's usual height
    ticks: int = -1  # the dark marks in it, one per thousand health; -1 when not measured

    @property
    def side(self) -> str:
        return "enemy" if self.team == "enemy" else "friendly"


@dataclass
class Found:
    bars: list[Bar] = field(default_factory=list)
    unsure: int = 0  # stripes that may be a hero's bar but could not be settled (covered, overlapping, torn)


def masks(hsv: np.ndarray) -> dict[str, np.ndarray]:
    """Where each health colour is. The colours are flat and saturated; the field's own greens and reds are not."""
    return {
        "green": cv2.inRange(hsv, (40, 120, 140), (72, 255, 255)),
        "red": cv2.inRange(hsv, (0, 140, 160), (7, 255, 255)) | cv2.inRange(hsv, (173, 140, 160), (180, 255, 255)),
        "blue": cv2.inRange(hsv, (98, 110, 170), (116, 255, 255)),
    }


def _stripes(mask: np.ndarray, W: float) -> list[tuple[int, int, int, int, float]]:
    """Horizontal runs of one colour: (x, y, w, h, how much of that box is the colour). The ticks every
    thousand health are bridged."""
    k = max(3, int(round(0.035 * W)) | 1)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, k), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    return [(int(st[i, 0]), int(st[i, 1]), int(st[i, 2]), int(st[i, 3]), float(st[i, 4]) / max(1, int(st[i, 2]) * int(st[i, 3]))) for i in range(1, n)]


def _framed(hsv: np.ndarray, x: int, y: int, w: int, h: int, W: float) -> float:
    """How much of a stripe's upper and lower edge is the bar's dark frame: a health stripe lies between two
    dark lines, a patch of the same colour on the field or on a button does not."""
    # above the colour there is first a pale line of light on the stripe's upper edge, then the dark frame;
    # below it the dark line that parts it from the lower stripe comes at once
    ta, tb = max(3, int(round(0.045 * W))), max(2, int(round(0.025 * W)))
    H = hsv.shape[0]
    if y - ta < 0 or y + h + tb > H:
        return 0.0
    v = hsv[..., 2]
    above = v[y - ta : y, x : x + w].min(axis=0) < 90  # per column: some dark pixel just above
    below = v[y + h : y + h + tb, x : x + w].min(axis=0) < 90
    return float(min(above.mean(), below.mean()))


def _badge(hsv: np.ndarray, x0: float, y0: float, W: float) -> float:
    """How much of a level badge sits left of a stripe that starts at (x0, y0): the share of its inner disc
    that is the badge's dark face or the white of its number."""
    cx, cy, r = x0 + BADGE_DX * W, y0 + BADGE_DY * W, 0.82 * BADGE_R * W  # inside the gold ring of the level's progress
    H, Wf = hsv.shape[:2]
    xa, xb, ya, yb = int(cx - r), int(cx + r) + 1, int(cy - r), int(cy + r) + 1
    if xa < 0 or ya < 0 or xb > Wf or yb > H:
        return 0.0
    patch = hsv[ya:yb, xa:xb]
    yy, xx = np.mgrid[ya:yb, xa:xb]
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    v, s = patch[..., 2], patch[..., 1]
    dark = (v < 85) & disc
    white = (v > 150) & (s < 70) & disc
    n = float(disc.sum())
    d, w = dark.sum() / n, white.sum() / n
    if d < 0.5 or w > 0.4:  # a badge is mostly dark; a white rock is not a number
        return 0.0
    if w < 0.02:
        # no number to be seen (a name printed across it, a blurred frame): then the dark has to be a disc,
        # with the field lighter around its far side, and not just a dark place
        R = 1.35 * BADGE_R * W
        xa2, ya2, yb2 = int(cx - R), int(cy - R), int(cy + R) + 1
        if xa2 < 0 or ya2 < 0 or yb2 > H:
            return 0.0
        ring = hsv[ya2:yb2, xa2 : int(cx), 2]
        yy2, xx2 = np.mgrid[ya2:yb2, xa2 : int(cx)]
        rr = (xx2 - cx) ** 2 + (yy2 - cy) ** 2
        outer = (rr >= (1.15 * BADGE_R * W) ** 2) & (rr <= R * R)
        if outer.sum() == 0 or float((ring[outer] < 85).mean()) > 0.35:
            return 0.0
        return float(0.6 * d)
    return float(min(1.0, d + w))


def _ticks(hsv: np.ndarray, x: int, y: int, w: int, h: int) -> int:
    """The dark marks across a health stripe, one per thousand health. A hero's bar has them; a tower's and a
    monster's are plain."""
    a = y + h // 4
    core = hsv[a : max(a + 1, y + h - h // 4), x : x + w, 2]
    if core.size == 0:
        return 0
    dark = (core.min(axis=0) < 110).astype(int)
    return int((np.diff(dark) == 1).sum())


def measure(hsv: np.ndarray, team: str, x: float, y: float, W: float, reach: float = 3.0) -> tuple[float, float, int, float, float] | None:
    """The health stripe of `team`'s colour whose left end is within `reach` pixels of (x, y): its width over
    the bar's, its height over the usual, its ticks, and where it starts. For a bar found before these were
    kept, and for the bar a detector's box starts with."""
    colour = next(c for c, t in TEAM_OF.items() if t == team)
    near = [s for s in _stripes(masks(hsv)[colour], W) if abs(s[0] - x) <= reach and abs(s[1] - y) <= reach and s[2] >= max(5.0, 0.03 * W)]
    if not near:
        return None
    sx, sy, w, h, _ = min(near, key=lambda s: abs(s[0] - x) + abs(s[1] - y))
    return w / W, h / (HP_H * W), _ticks(hsv, sx, sy, w, h), float(sx), float(sy)


def _rest(hsv: np.ndarray, x_fill_end: float, y0: float, hh: float, x_end: float) -> float:
    """How much of the stripe beyond the fill is an empty bar: dark, or the pale ghost of health just lost."""
    xa, xb = int(round(x_fill_end)) + 1, int(round(x_end)) - 1
    ya, yb = int(round(y0 + 0.2 * hh)), int(round(y0 + 0.8 * hh)) + 1
    if xb - xa < 4:
        return 1.0
    patch = hsv[max(ya, 0) : yb, max(xa, 0) : xb]
    if patch.size == 0:
        return 0.0
    h, s, v = patch[..., 0], patch[..., 1], patch[..., 2]
    empty = v < 100
    ghost = ((h >= 18) & (h <= 36) & (s > 120) & (v > 150)) | ((s < 60) & (v > 170))  # yellow, or a white shield
    return float((empty | ghost).mean())


def find(frame: np.ndarray, W: float) -> Found:
    """The hero bars of one picture, given the bar's inner width in this video."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hh = HP_H * W
    out = Found()
    for colour, mask in masks(hsv).items():
        for x, y, w, h, solid in _stripes(mask, W):
            if w < max(5.0, 0.03 * W) or h < 0.6 * hh:
                continue  # a lower stripe, a minion's bar, a speck
            if solid < 0.8:
                continue  # not a rectangle
            tall = h > 1.45 * hh
            if tall and not (colour == "blue" and h <= 2.3 * hh):
                continue  # not a stripe (a skill's glow, the river); a teammate's two blue stripes may have run together
            if w > 1.10 * W:
                continue  # a tower's bar, a banner
            if _framed(hsv, x, y, w, min(h, int(round(1.3 * hh))) if not tall else int(round(hh)), W) < 0.7:
                continue  # no dark frame around it
            badge = _badge(hsv, x, y, W)
            if badge < 0.55:
                if 0.4 * W <= w <= 1.05 * W and badge > 0.3:
                    out.unsure += 1  # as wide as a hero's bar and something dark beside it: cannot be settled
                continue
            ch = min(float(h), 1.3 * hh)
            rest = _rest(hsv, x + w, y, ch, x + W)
            fill = min(1.0, w / W)
            if badge < 0.72 and rest < 0.55:
                out.unsure += 1  # the badge is half hidden and something lies over the rest of the bar: not settled
                continue
            conf = float(np.clip(0.5 * badge + 0.3 * rest + 0.2 * min(1.0, h / hh), 0.0, 1.0))
            out.bars.append(Bar(x=float(x), y=float(y) - 0.012 * W, w=float(W), h=FRAME_H * W, team=TEAM_OF[colour], fill=fill, badge=badge, rest=rest, conf=conf, wide=w / W, thick=h / hh, ticks=_ticks(hsv, x, y, w, h)))
    out.bars = _dedupe(out.bars, W)
    return out


def _dedupe(bars: list[Bar], W: float) -> list[Bar]:
    """One bar a place: a torn stripe (a tick the closing did not bridge) answers twice."""
    keep: list[Bar] = []
    for b in sorted(bars, key=lambda b: -b.conf):
        if all(abs(b.y - k.y) > 0.06 * W or abs(b.x - k.x) > 0.5 * W for k in keep):
            keep.append(b)
    return keep


FRAME_RUN = 1.03  # the frame's run from a stripe's left end, over the full stripe: its dark right edge counts in


def _run(hsv: np.ndarray, x: int, y: int, h: int, limit: int) -> int | None:
    """How far a bar runs to the right of its stripe's left end: health colour, a shield's yellow or white,
    or the dark of the part that is empty, up to the first three columns of anything else."""
    band = hsv[y : y + h, x : x + limit].astype(int)
    if band.size == 0:
        return None
    s, v = band[..., 1], band[..., 2]
    bar = (v < 90) | ((s > 100) & (v > 130)) | ((s < 90) & (v > 150))
    gone = 0
    for i, c in enumerate(bar.mean(axis=0) >= 0.7):
        gone = 0 if c else gone + 1
        if gone >= 3:
            return i - 2
    return None


def _centre_green(f: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, int, int, int]]]:
    """The green stripes near the middle of a picture, where the player's own hero stands: (x, y, w, h, area)."""
    H, Wf = f.shape[:2]
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    g = masks(hsv)["green"]
    g[: int(0.15 * H)] = 0
    g[int(0.75 * H) :] = 0
    g[:, : int(0.25 * Wf)] = 0
    g[:, int(0.75 * Wf) :] = 0
    closed = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    return hsv, [tuple(int(v) for v in st[i]) for i in range(1, n)]


def _full_green(frames: list[np.ndarray]) -> float | None:
    """The width of the player's green stripe at full health: the widest that keeps coming back."""
    widths: list[int] = []
    for f in frames:
        Wf = f.shape[1]
        for _x, _y, w, h, a in _centre_green(f)[1]:
            if 0.05 * Wf <= w <= 0.2 * Wf and 0.045 * w <= h <= 0.13 * w and a > 0.75 * w * h:
                widths.append(w)
    if len(widths) < 5:
        return None
    arr = np.array(widths, float)
    top = np.percentile(arr, 97)
    full = arr[arr >= 0.94 * top]  # the stripes of a full bar; a hurt one is shorter and is left out
    if len(full) < 3:
        return None
    return float(np.median(full))


def _frame_run(frames: list[np.ndarray]) -> float | None:
    """The bar's inner width from how far its frame runs to the right of the green's left end. Over dark
    ground the run goes too far, so the commonest run is taken."""
    runs: list[int] = []
    for f in frames:
        Wf = f.shape[1]
        hsv, stripes = _centre_green(f)
        for x, y, w, h, a in stripes:
            if w < 0.02 * Wf or not 0.004 * Wf <= h <= 0.014 * Wf or a < 0.75 * w * h:
                continue
            inner = max(1, int(round(0.6 * h)))
            r = _run(hsv, x, y + (h - inner) // 2, inner, int(0.22 * Wf))
            if r is not None and 0.05 * Wf <= r <= 0.2 * Wf:
                runs.append(r)
    if len(runs) < 8:
        return None
    arr = np.array(runs, float)
    smooth = np.convolve(np.bincount(arr.astype(int)), np.ones(3), mode="same")
    near = arr[np.abs(arr - int(smooth.argmax())) <= 1.5]
    if len(near) < max(5, 0.15 * len(arr)):
        return None  # no run that keeps coming back
    return float(near.mean() / FRAME_RUN)


def calibrate(frames: list[np.ndarray]) -> float | None:
    """The bar's inner width in a video, from the player's own bar. Two measures: the widest green stripe
    (the bar at full health) and the run of the bar's frame. They agree on most videos, and then the green
    is taken. A hero that always carries a shield never shows a full green stripe (its bar ends in yellow),
    so when the frame runs clearly further than the green, the frame is right."""
    green, run = _full_green(frames), _frame_run(frames)
    if green is None or run is None:
        return green if run is None else run
    return run if 1.04 * green < run <= 1.4 * green else green


def draw(frame: np.ndarray, found: Found, W: float) -> np.ndarray:
    """A picture with what was found drawn on it, for looking at."""
    out = frame.copy()
    colour = {"self": (0, 255, 0), "ally": (255, 160, 0), "enemy": (0, 0, 255)}
    for b in found.bars:
        c = colour[b.team]
        cv2.rectangle(out, (int(b.x), int(b.y)), (int(b.x + b.w), int(b.y + b.h)), c, 2)
        cv2.circle(out, (int(b.x + BADGE_DX * W), int(b.y + 0.012 * W + BADGE_DY * W)), int(BADGE_R * W), c, 1)
        cv2.putText(out, f"{b.team} {b.conf:.2f} f{b.fill:.2f}", (int(b.x), int(b.y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
    if found.unsure:
        cv2.putText(out, f"unsure x{found.unsure}", (20, out.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    return out
