"""What the minimap shows besides hero avatars: towers, jungle camps, the two river monsters, minions.

The player's base is always drawn at the bottom left, so every tower, camp and river
monster has a fixed place on the map (`SITES`, measured on three videos of two clients).
Once a second each place is looked at:

- a tower: standing, standing with little health left, or gone. The icon is filled
  with its team's colour as far up as the tower has health, so the reading goes by how
  much of the video's own tower icon is coloured, and by whether the place is plain map;
- a camp or buff: its orange marker is there or not;
- a river monster: which of the two icons it is, and bright (alive) or pale (away);
- a buff or river monster that is away: the countdown printed on it, read by the HUD
  digit reader (`hok.hud.digits`), which reads these numbers as they are;
- minions: small dots of the two team colours, placed on the lane they walk along as a
  fraction of the way from the player's base (0) to the enemy's (1).

A place under a hero avatar answers nothing. Neither does a place whose surroundings
do not look like the map there (`clear`): the shop or another screen lies over it, or
the picture is tinted. Then the rules of the game clean the readings: a tower
never comes back; a camp's state has to last a few seconds; a countdown reading `v` at
game time `g` says the thing comes back at `g + v`, and readings that agree on that
moment are one countdown.

Everything is on the game clock (`hok.hud.read.game_time`), so cuts, pauses and other
playback speeds in a commentary video do not move it. The hero avatars of each frame are
stored too. Result: `minimap.json` beside the video.

    uv run python -m hok.minimap.layers <video_id> [--redo]
    uv run python -m hok.minimap.layers <video_id> --sheet 12 [--seed 1]   # check sheet
    uv run python -m hok.minimap.layers --score                            # checked sheets
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .. import library
from ..frames import Box, read_crops
from ..paths import DATA

STORE = "minimap.json"
GOLDEN = DATA / "golden" / "minimap_layers"
SIDE = 300  # every crop is read at this size
CHUNK = 240  # frames read at a time


@dataclass(frozen=True)
class Site:
    name: str
    kind: str  # tower, base, camp, buff, river
    team: str | None  # ally or enemy by the half of the map; None for the river
    x: float  # centre, as a fraction of the minimap
    y: float


def _sites() -> tuple[Site, ...]:
    out = []
    towers = {
        "ally": {"top": [(0.042, 0.268), (0.035, 0.568), (0.046, 0.756)], "mid": [(0.396, 0.588), (0.320, 0.709), (0.187, 0.820)], "bot": [(0.698, 0.957), (0.477, 0.960), (0.250, 0.960)]},
        "enemy": {"top": [(0.267, 0.062), (0.531, 0.052), (0.758, 0.047)], "mid": [(0.614, 0.430), (0.687, 0.302), (0.821, 0.190)], "bot": [(0.979, 0.707), (0.972, 0.443), (0.962, 0.254)]},
    }  # fmt: skip
    for team, lanes in towers.items():
        for lane, places in lanes.items():
            for tier, (x, y) in enumerate(places, 1):  # 1 is the outer tower
                out.append(Site(f"{team}_{lane}_{tier}", "tower", team, x, y))
    out += [Site("ally_base", "base", "ally", 0.094, 0.912), Site("enemy_base", "base", "enemy", 0.913, 0.092)]
    buffs = {"ally_buff_top": (0.277, 0.476), "ally_buff_bot": (0.538, 0.789), "enemy_buff_top": (0.466, 0.209), "enemy_buff_bot": (0.728, 0.522)}
    out += [Site(n, "buff", n.split("_")[0], x, y) for n, (x, y) in buffs.items()]
    camps = {
        "ally": [(0.180, 0.304), (0.149, 0.466), (0.205, 0.592), (0.477, 0.676), (0.375, 0.803), (0.667, 0.857)],
        "enemy": [(0.337, 0.146), (0.631, 0.200), (0.526, 0.327), (0.800, 0.410), (0.857, 0.540), (0.825, 0.700)],
    }
    for team, places in camps.items():
        out += [Site(f"{team}_camp_{i}", "camp", team, x, y) for i, (x, y) in enumerate(places, 1)]
    out += [Site("river_top", "river", None, 0.340, 0.290), Site("river_bot", "river", None, 0.670, 0.722)]
    return tuple(out)


SITES = _sites()
BY_NAME = {s.name: s for s in SITES}
# The first tower of each side lane stands at one of two places. The two side lanes are not alike: the first towers
# of 对抗路 stand further out along their lane than those of 发育路, and the map is drawn turned for one of the two
# sides, so which lane is the upper one goes with the side the player is on. The table's own places were measured on
# games with 发育路 (the Tyrant's side) above; these on the player's own game of 2026-12-17, the first with it below,
# where the reader had looked for the four at the table's places and never once read one standing. Nothing else moves:
# the other fourteen towers and the bases were within 0.009 of the table in that game, the camps and buffs within 0.005
OUTER_TURNED = {"ally_top_1": (0.027, 0.302), "enemy_top_1": (0.305, 0.062), "ally_bot_1": (0.749, 0.954), "enemy_bot_1": (0.968, 0.754)}
TURNED = tuple(replace(s, x=OUTER_TURNED[s.name][0], y=OUTER_TURNED[s.name][1]) if s.name in OUTER_TURNED else s for s in SITES)
HALF = {"tower": (10, 15), "base": (13, 13), "camp": (6, 6), "buff": (9, 9), "river": (20, 20)}  # half width and height of the window looked at, px
COVER = {"tower": 4, "base": 4, "camp": 2, "buff": 4, "river": 10}  # an avatar this close to the window's middle covers the place, px beyond its ring
DIGIT_BOX = {"buff": (0.05, 0.035), "river": (0.07, 0.045)}  # half width and height of the countdown, as fractions

# The path minions walk, from the player's base to the enemy's. Traced from where ally
# minion dots were seen over three matches; the far halves by the map's symmetry.
LANES = {
    "top": [(0.09, 0.90), (0.06, 0.86), (0.06, 0.25), (0.075, 0.16), (0.11, 0.115), (0.17, 0.08), (0.25, 0.065), (0.80, 0.058), (0.91, 0.09)],
    "mid": [(0.10, 0.90), (0.13, 0.87), (0.50, 0.47), (0.70, 0.28), (0.88, 0.12), (0.91, 0.09)],
    "bot": [(0.10, 0.91), (0.13, 0.943), (0.80, 0.945), (0.86, 0.90), (0.945, 0.82), (0.945, 0.15), (0.91, 0.09)],
}
LANE_REACH = 0.035  # a dot this far from a lane's path is on that lane
DOT_AREA = (4, 150)  # px of a minion dot at SIDE; dots that touch come as one piece and count as one
DOT_SPAN = 26
BEAST_LIVE = 180  # px of gold at a river pit from which the beast is there: more than its countdown's digits can be
BEAST_DIGITS = 150  # and up to which gold over the pale icon is a countdown
DRAGON_PALE = 180  # px of lilac from which the dragon's pale icon is there, whatever is printed over it


# ---- one frame ----


def colours(crop: np.ndarray) -> dict[str, np.ndarray]:
    """Masks of the colours the icons are drawn in, for a SIDE x SIDE BGR crop."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.int16)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = ((h <= 6) | (h >= 174)) & (s > 150)
    return {
        "enemy": red & (v > 130),  # enemy towers
        "ally": (h >= 88) & (h <= 108) & (s > 120) & (v > 140),  # ally towers, with their lighter tops
        "gold": (h >= 8) & (h <= 38) & (s > 150) & (v > 150),  # camp and buff markers, the live beast: orange on the global client, yellow on the mainland one
        "beige": (h >= 12) & (h <= 34) & (s >= 25) & (s < 110) & (v > 120),  # the beast while it is away
        "magenta": (h >= 138) & (h <= 168) & (s > 110) & (v > 160),  # the live dragon
        "lilac": (h >= 120) & (h <= 160) & (s >= 20) & (s < 100) & (v > 110),  # the dragon while it is away
        "dot_ally": (h >= 84) & (h <= 106) & (s >= 80) & (s <= 195) & (v > 185),  # ally minions: brighter and less saturated than a tower
        "dot_enemy": red & (v > 150),
    }


def _window(site: Site) -> tuple[slice, slice]:
    hw, hh = HALF[site.kind]
    cx, cy = round(site.x * SIDE), round(site.y * SIDE)
    return slice(max(0, cy - hh), min(SIDE, cy + hh + 1)), slice(max(0, cx - hw), min(SIDE, cx + hw + 1))


def covered(site: Site, avatars: list[tuple[float, float, float]]) -> bool:
    """Is the place under a hero avatar? `avatars` are (centre x, centre y, radius) in px at SIDE."""
    cx, cy = site.x * SIDE, site.y * SIDE
    return any((cx - ax) ** 2 + (cy - ay) ** 2 < (r + COVER[site.kind]) ** 2 for ax, ay, r in avatars)


def untint(crop: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray | None, float]:
    """The crop with a tint over the whole minimap taken off, and how much of the map fits; None if it is not the minimap.

    While the player is dead the whole screen is washed red, and an open panel dims it.
    Either is the clean map blended with one colour, so each channel is a straight line
    of the clean map's channel: `shown = a * clean + b`. The line is fitted on a grid of
    pixels, leaving out those that do not follow it (avatars, icons, minions), and
    inverted. A frame in which under half of the pixels follow any line is another screen.
    """
    y = crop[3::6, 3::6].reshape(-1, 3).astype(np.float32)
    x = ref[3::6, 3::6].reshape(-1, 3).astype(np.float32)
    lines, fit = [], []
    for c in range(3):
        keep = np.ones(len(x), bool)
        a, b = 1.0, 0.0
        for _ in range(4):
            if keep.sum() < 50 or float(np.ptp(x[keep, c])) < 20:
                return None, 0.0
            a, b = np.polyfit(x[keep, c], y[keep, c], 1)
            r = np.abs(y[:, c] - (a * x[:, c] + b))
            keep = r <= max(10.0, 2.5 * float(np.median(r[keep])))
        lines.append((float(a), float(b)))
        fit.append(float((r <= 14).mean()))
    share = min(fit)
    if share < 0.5 or not all(0.3 <= a <= 1.4 for a, _ in lines):
        return None, share
    if all(abs(a - 1) <= 0.06 and abs(b) <= 6 for a, b in lines):
        return crop, share  # no tint worth taking off
    out = crop.astype(np.float32)
    for c, (a, b) in enumerate(lines):
        out[..., c] = (out[..., c] - b) / a
    return np.clip(out, 0, 255).astype(np.uint8), share


RING = 4  # px around a place's window that are compared with the clean map
RING_DIFF = 22  # median difference of those pixels (0-255) above which something lies over the place


@lru_cache(maxsize=None)
def _ring(site: Site) -> tuple[slice, slice, np.ndarray]:
    hw, hh = HALF[site.kind]
    cx, cy = round(site.x * SIDE), round(site.y * SIDE)
    y0, y1, x0, x1 = max(0, cy - hh - RING), min(SIDE, cy + hh + RING + 1), max(0, cx - hw - RING), min(SIDE, cx + hw + RING + 1)
    m = np.ones((y1 - y0, x1 - x0), bool)
    m[max(0, cy - hh) - y0 : min(SIDE, cy + hh + 1) - y0, max(0, cx - hw) - x0 : min(SIDE, cx + hw + 1) - x0] = False
    return slice(y0, y1), slice(x0, x1), m


def clear(site: Site, crop: np.ndarray, ref: np.ndarray) -> bool:
    """Does the map around a place look as it does when nothing lies over it?

    `ref` is the video's own minimap with everything that moves taken out (the median of
    many frames). Only the rim around the place is compared, so the icon itself, there or
    not, does not count; the median of the differences ignores a minion walking by.
    """
    ys, xs, m = _ring(site)
    diff = np.abs(crop[ys, xs].astype(np.int16) - ref[ys, xs].astype(np.int16)).max(axis=2)[m]
    return float(np.median(diff)) <= RING_DIFF


def chroma(img: np.ndarray) -> np.ndarray:
    """How coloured each pixel is (largest channel minus smallest): icons are, the map under them is not."""
    f = img.astype(np.int16)
    return (f.max(axis=2) - f.min(axis=2)).astype(np.float32)


def _cut(img: np.ndarray, cx: int, cy: int, hw: int, hh: int) -> np.ndarray:
    out = np.zeros((2 * hh + 1, 2 * hw + 1), np.float32)
    x0, y0 = cx - hw, cy - hh
    xs0, ys0, xs1, ys1 = max(0, x0), max(0, y0), min(SIDE, cx + hw + 1), min(SIDE, cy + hh + 1)
    out[ys0 - y0 : ys1 - y0, xs0 - x0 : xs1 - x0] = img[ys0:ys1, xs0:xs1]
    return out


def sites_on(ref: np.ndarray) -> tuple[Site, ...]:
    """The table of places for the map as this game draws it: `SITES`, or `TURNED` when the first towers of the side
    lanes are at their other places. `ref` is the map with what moves taken out; the table is the one at whose four
    places it has more of an icon's colour (a tower that fell early is plain map at both, and the other three decide)."""
    rc = chroma(ref)
    hw, hh = HALF["tower"]

    def icons(table: tuple[Site, ...]) -> int:
        return sum(int((_cut(rc, round(s.x * SIDE), round(s.y * SIDE), hw, hh) > 90).sum()) for s in table if s.name in OUTER_TURNED)

    return TURNED if icons(TURNED) > icons(SITES) else SITES


# Each side has towers of its own look, in the field and on the minimap: two blades of crystal on the blue side, a figure
# with a ring over its head on the red side (17 x 25 px at SIDE, a bit a pixel, read off the tablet's own minimap).
# The game paints the player's own towers blue and the enemy's red whichever side he is on, so an icon's colour does not
# say which side is his; its shape does. (2026-12-22: the camp and one recorded game on the blue side, four on the red.)
BLADES = 0x40063007B803FE01FF00FF80FFE07FF03FF83FFE1FFF0FFF87FFC3FFE1FFF07FF01FF00FF80FFC07FF0
FIGURE = 0xC380FFC07FE03FF81FFC0FFC07FE03FF00FF003F001F800FC007E007F803FC01FE00FF007FC03FE01FF00FF807F80000000000000
ICON = (17, 25)
SIDE_SURE = (0.25, -0.15)  # single pictures: blue side 0.67 to 0.94, red side -0.55 to -0.12 (three of the four red games at a third less resolution)


@lru_cache(maxsize=2)
def _icon(bits: int) -> np.ndarray:
    w, h = ICON
    return np.array([c == "1" for c in f"{bits:0{w * h}b}"], np.float32).reshape(h, w)


def own_side(crop: np.ndarray) -> str | None:
    """Which side the player is on, "blue" or "red", by the shapes of the towers on a SIDE x SIDE minimap; None when it
    cannot be told. It decides whose minions are whose: their bodies wear their side's colour, their bars the player's
    view (red for an enemy's), and an unhurt minion shows no bar.

    The first towers of the side lanes are left out (they stand at one of two places, `sites_on`).
    """
    rc, (w, h) = chroma(crop), ICON

    def like(a: np.ndarray, shape: np.ndarray) -> float:
        return max(_ncc(np.roll(a, (dy, dx), (0, 1))[3:-3, 2:-2], shape[3:-3, 2:-2]) for dy in range(-3, 4) for dx in range(-3, 4))

    fits: dict[str, list[float]] = {"ally": [], "enemy": []}
    for s in SITES:
        if s.kind == "tower" and s.name not in OUTER_TURNED:
            a = _cut(rc, round(s.x * SIDE), round(s.y * SIDE) - 1, w // 2, h // 2)
            if (a > 70).sum() >= 60:  # a tower stands there
                fits[s.team].append(like(a, _icon(BLADES)) - like(a, _icon(FIGURE)))
    if not any(fits.values()):
        return None
    sure = sum(sign * float(np.median(fits[team])) for team, sign in (("ally", 1), ("enemy", -1)) if fits[team])
    return "blue" if sure >= SIDE_SURE[0] else "red" if sure <= SIDE_SURE[1] else None


def edges(crop: np.ndarray) -> np.ndarray:
    """How sharply the picture changes at each pixel: an icon has edges, the map under it next to none."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


_K3 = np.ones((3, 3), np.uint8)


def tower_tones(crop: np.ndarray) -> dict[str, np.ndarray]:
    """What the tower reading looks at in a frame: each team's colour, the dark red of an emptied enemy icon, any strong colour, brightness, edges."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.int16)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    strong = chroma(crop)
    red, blue = (h <= 12) | (h >= 168), (h >= 80) & (h <= 115)
    return {
        "enemy": (red & (strong > 80)).astype(np.float32),
        "ally": (blue & (strong > 80)).astype(np.float32),
        "enemy_dim": (red & (s > 90) & (v > 45)).astype(np.float32),
        "any": (strong > 90).astype(np.float32),
        "lum": cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32),
        "edge": edges(crop),
    }


class TowerIcons:
    """The tower icon of each team, taken from the video's own clean map, and the reading against it.

    The icon shows the tower's health: it is filled with the team's colour from the
    foot up, and the part above the health left is emptied. A tower at its last sliver
    of health is the emptied icon alone, for minutes at a time: a dark red outline for
    an enemy tower, a dark shape for an ally one. A fallen tower leaves the plain map. So:

    - "up": at least a quarter of the icon is in the team's colour, standing on its foot;
    - "low": less than that is, or nothing is and the emptied icon is there;
    - "down": no colour at the place and no emptied icon;
    - otherwise no answer (a minion or another icon on the place, a blink under attack).
    """

    HALF = {"tower": (8, 12), "base": (12, 12)}
    FULL, PART, SOME, NONE = 0.5, 0.25, 0.08, 0.02  # share of the icon in the team's colour: a tower for sure; "up" not "low"; a foot at least; nothing
    FOOT = 0.5  # share of the icon's lowest third that must be coloured for a part-filled icon to be a tower
    RED_OUTLINE = (0.01, 0.08)  # share of the outline in dark red: under the first there is none, from the second an emptied enemy icon
    DARKER, CONTRAST = (6.0, 10.0), 20.0  # an emptied ally icon is this much darker than the map around it, with edges this much stronger on its outline

    def __init__(self, ref: np.ndarray, sites: tuple[Site, ...] = SITES):
        rc = chroma(ref)
        self.mask: dict[str, np.ndarray] = {}
        self.foot: dict[str, np.ndarray] = {}
        self.outline: dict[str, np.ndarray] = {}
        self.inner: dict[str, np.ndarray] = {}
        self.around: dict[str, np.ndarray] = {}
        self.offset: dict[str, tuple[int, int]] = {}
        table = sites
        for team in ("ally", "enemy"):
            sites = [s for s in table if s.kind == "tower" and s.team == team]
            strong = [c for c in (self._at(rc, s) for s in sites) if (c > 90).sum() >= 60]  # places where a tower stood for most of the video
            if not strong:
                continue
            t = np.median(np.stack(strong), axis=0)
            m = (t > 0.4 * t.max()).astype(np.uint8)
            rows = np.flatnonzero(m.any(axis=1))
            foot = m.astype(bool).copy()
            foot[: rows[0] + round((rows[-1] - rows[0]) * 2 / 3)] = False
            self.mask[team], self.foot[team] = m.astype(bool), foot
            self.outline[team] = cv2.GaussianBlur((cv2.dilate(m, _K3) - cv2.erode(m, _K3)).astype(np.float32), (3, 3), 0) > 0.5
            self.inner[team] = cv2.erode(m, _K3).astype(bool)
            self.around[team] = cv2.dilate(m, _K3, iterations=3).astype(bool) & ~cv2.dilate(m, _K3).astype(bool)
            for s in sites:  # each icon sits a pixel or two off its measured place
                score, dx, dy = max((_ncc(self._at(rc, s, dx, dy), t), dx, dy) for dx in range(-3, 4) for dy in range(-3, 4))
                self.offset[s.name] = (dx, dy) if score >= 0.6 else (0, 0)
        for s in table:
            if s.kind == "base":
                c = self._at(rc, s)
                if (c > 90).sum() >= 80:
                    self.mask[s.name] = c > 0.4 * c.max()

    def _at(self, img: np.ndarray, site: Site, dx: int = 0, dy: int = 0) -> np.ndarray:
        hw, hh = self.HALF[site.kind]
        return _cut(img, round(site.x * SIDE) + dx, round(site.y * SIDE) + dy, hw, hh)

    def measure(self, site: Site, tones: dict[str, np.ndarray]) -> dict[str, float]:
        """The numbers `read` decides on, for a tower."""
        team = site.team
        m = self.mask[team]
        ox, oy = self.offset[site.name]
        fill, dx, dy = max((float(self._at(tones[team], site, ox + dx, oy + dy)[m].mean()), dx, dy) for dx in (-2, -1, 0, 1, 2) for dy in (-2, -1, 0, 1, 2))
        out = {"fill": fill, "foot": float(self._at(tones[team], site, ox + dx, oy + dy)[self.foot[team]].mean()), "colour": float(self._at(tones["any"], site, ox, oy).mean())}
        on = self.outline[team]
        near = [(ex, ey) for ex in (-1, 0, 1) for ey in (-1, 0, 1)]
        out["red_outline"] = max(float(self._at(tones["enemy_dim"], site, ox + ex, oy + ey)[on].mean()) for ex, ey in near)
        out["contrast"] = max(float(w[on].mean() - w[~on].mean()) for w in (self._at(tones["edge"], site, ox + ex, oy + ey) for ex, ey in near))
        lum = self._at(tones["lum"], site, ox, oy)
        out["darker"] = float(np.median(lum[self.around[team]]) - np.median(lum[self.inner[team]]))
        return out

    def read(self, site: Site, tones: dict[str, np.ndarray]) -> str | None:
        """`tones` is `tower_tones` of the frame. None also when the video gave no icon to compare with."""
        if site.kind == "base":  # a base falls only as the match ends
            m = self.mask.get(site.name)
            return "up" if m is not None and float(self._at(tones[site.team], site)[m].mean()) >= self.FULL else None
        if site.team not in self.mask:
            return None
        v = self.measure(site, tones)
        if v["fill"] >= self.FULL:
            return "up"
        if v["fill"] >= self.SOME:
            return ("up" if v["fill"] >= self.PART else "low") if v["foot"] >= self.FOOT else None
        if v["fill"] > self.NONE or v["colour"] > self.NONE:
            return None
        if site.team == "enemy":
            return "low" if v["red_outline"] >= self.RED_OUTLINE[1] else "down" if v["red_outline"] <= self.RED_OUTLINE[0] else None
        if v["darker"] >= self.DARKER[1] and v["contrast"] >= self.CONTRAST:
            return "low"
        return "down" if v["darker"] <= self.DARKER[0] else None


def read_site(site: Site, masks: dict[str, np.ndarray]) -> str | None:
    """The state of a camp, buff or river monster in one frame, or None when the picture does not say.

    camp, buff: "up" or "down". river: "beast" or "dragon", then ":alive" or ":away".
    Towers and bases are read by `TowerIcons`.
    """
    win = _window(site)
    if site.kind in ("camp", "buff"):
        gold = int(masks["gold"][win].sum())
        need, none = (10, 2) if site.kind == "camp" else (30, 4)
        return "up" if gold >= need else "down" if gold <= none else None
    gold, beige = int(masks["gold"][win].sum()), int(masks["beige"][win].sum())
    magenta, lilac = int(masks["magenta"][win].sum()), int(masks["lilac"][win].sum())
    # In the minute before a monster comes, its countdown is printed over the pale icon in the monster's own bright
    # colour: some bright colour is not a live monster. Measured on three games at SIDE: the digits are up to 130 px
    # of gold and 95 of magenta, a live beast 230 and more of gold, a live dragon 190 and more of magenta, and under
    # the dragon's digits the pale icon still shows whole (230 px and more of lilac; 135 at most beside a live one).
    # The pale icon and the live one do not show together: both in full is something lying over the place
    if gold >= BEAST_LIVE and magenta < 40 and beige < 150:
        return "beast:alive"
    if magenta >= 80 and gold < 40 and lilac < DRAGON_PALE:
        return "dragon:alive"
    if lilac < 120 and ((beige >= 180 and gold < 60) or (beige >= 80 and 20 <= gold < BEAST_DIGITS)):
        return "beast:away"
    if lilac >= 220 and beige < 120 and magenta < 150:
        return "dragon:away"
    return None


def _lane_table() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    out = {}
    for lane, pts in LANES.items():
        p = np.array(pts, np.float64)
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        out[lane] = (p, seg, np.concatenate([[0.0], np.cumsum(seg)]))
    return out


_LANE = _lane_table()


def on_lane(x: float, y: float) -> tuple[str, float] | None:
    """The lane a point (fractions of the minimap) is on and how far along it, 0 at the player's base and 1 at the enemy's."""
    best: tuple[float, str, float] | None = None
    q = np.array([x, y])
    for lane, (p, seg, cum) in _LANE.items():
        for i in range(len(seg)):
            a, b = p[i], p[i + 1]
            u = float(np.clip(np.dot(q - a, b - a) / (seg[i] ** 2), 0, 1))
            d = float(np.linalg.norm(q - (a + u * (b - a))))
            if best is None or d < best[0]:
                best = (d, lane, float((cum[i] + u * seg[i]) / cum[-1]))
    if best is None or best[0] > LANE_REACH:
        return None
    return best[1], best[2]


def read_minions(
    masks: dict[str, np.ndarray], avatars: list[tuple[float, float, float]], icons: set[str] = frozenset(), changed: np.ndarray | None = None, sites: tuple[Site, ...] = SITES
) -> dict[str, dict[str, list[float]]]:
    """Minion dots by lane: {"mid": {"ally": [0.31, 0.33], "enemy": [0.36]}, ...}, each a place along the lane.

    A dot is a small piece of its team's colour that is not part of a tower: pieces are
    cut out of the dot colour and the tower colour together, so a tower's light top stays
    with the tower and is too big to be a dot; and nothing counts on the icon of a tower
    in `icons` (the names of those not read as fallen), whose own pieces look like dots.
    A dot lies on the map: with `changed` (how far each pixel is from the clean map,
    0-255) a piece whose surroundings are not the map is left out, which is a piece of
    a panel, of a portrait or of the arrows drawn along a lane.
    """
    out = {lane: {"ally": [], "enemy": []} for lane in LANES}
    for team in ("ally", "enemy"):
        towers = [(s.x * SIDE, s.y * SIDE) for s in sites if s.kind in ("tower", "base") and s.team == team and s.name in icons]
        dot = masks[f"dot_{team}"]
        n, lab, stats, cent = cv2.connectedComponentsWithStats((dot | masks[team]).astype(np.uint8), connectivity=8)
        for i in range(1, n):
            area, w, h = stats[i, cv2.CC_STAT_AREA], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            if not DOT_AREA[0] <= area <= DOT_AREA[1] or w > DOT_SPAN or h > DOT_SPAN:
                continue
            x0, y0 = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
            piece = lab[y0 : y0 + h, x0 : x0 + w] == i
            if dot[y0 : y0 + h, x0 : x0 + w][piece].sum() < 0.3 * area:  # mostly tower colour: a piece of an icon
                continue
            x, y = float(cent[i][0]), float(cent[i][1])
            if any((x - ax) ** 2 + (y - ay) ** 2 < (r + 3) ** 2 for ax, ay, r in avatars):  # a piece of an avatar's ring
                continue
            if any(abs(x - tx) <= 7 and abs(y - ty) <= 11 for tx, ty in towers):
                continue
            if changed is not None:
                ya, yb, xa, xb = max(0, y0 - 3), min(SIDE, y0 + h + 3), max(0, x0 - 3), min(SIDE, x0 + w + 3)
                around = changed[ya:yb, xa:xb][lab[ya:yb, xa:xb] != i]
                if around.size and float(np.median(around)) > RING_DIFF:
                    continue
            where = on_lane(x / SIDE, y / SIDE)
            if where:
                out[where[0]][team].append(round(where[1], 3))
    for lane in out.values():
        for dots in lane.values():
            dots.sort()
    return out


# ---- rules over time ----


def fall(readings: list[tuple[float, str | None]]) -> dict | None:
    """When a tower fell, from its readings (game time, "up" / "low" / "down" / None) in time order.

    A tower never comes back, so the answer is the one moment that puts most standing
    readings ("up", "low") before it and most "down" readings after it. None while it stands.
    """
    known = [(g, s) for g, s in readings if s]
    is_down = np.array([s == "down" for _, s in known], bool)
    if is_down.sum() < 5:
        return None
    up_before = np.concatenate([[0], np.cumsum(~is_down)])  # index k: the fall is between known[k - 1] and known[k]
    down_from = np.concatenate([np.cumsum(is_down[::-1])[::-1], [0]])
    score = up_before + down_from
    best = np.flatnonzero(score == score.max())
    # one stray reading on either side makes a tie; the fall is where the readings just before and just after agree most
    near = [(~is_down[max(0, k - 10) : k]).sum() + is_down[k : k + 10].sum() for k in best]
    k = int(best[int(np.argmax(near))])
    if k == len(known) or down_from[k] < 5:
        return None
    return {"after": known[k - 1][0] if k else None, "by": known[k][0], "agree": round(float(score[k]) / len(known), 3)}


def low_since(readings: list[tuple[float, str | None]], fell: dict | None, min_n: int = 3) -> float | None:
    """Since when a tower has had little health left: its first "low" reading after its last "up", up to its fall.

    None unless at least `min_n` readings say so; a minion wave over the icon makes one or two.
    """
    until = fell["by"] if fell else float("inf")
    standing = [(g, s) for g, s in readings if s in ("up", "low") and g < until]
    last_up = max((i for i, (_, s) in enumerate(standing) if s == "up"), default=-1)
    low = standing[last_up + 1 :]
    return low[0][0] if len(low) >= min_n else None


def runs(readings: list[tuple[float, str | None]], min_len: int = 3) -> list[dict]:
    """Stretches of one state from readings in time order: [{"state", "t0", "t1", "n"}].

    A stretch of fewer than `min_len` readings between two stretches of another state is a
    misreading and joins them; None readings are skipped.
    """
    out: list[dict] = []
    for g, s in readings:
        if s is None:
            continue
        if out and out[-1]["state"] == s:
            out[-1]["t1"], out[-1]["n"] = g, out[-1]["n"] + 1
        else:
            out.append({"state": s, "t0": g, "t1": g, "n": 1})
    changed = True
    while changed:
        changed = False
        for i, r in enumerate(out):
            if r["n"] < min_len and (len(out) > 1):
                if 0 < i < len(out) - 1 and out[i - 1]["state"] == out[i + 1]["state"]:
                    out[i - 1]["t1"], out[i - 1]["n"] = out[i + 1]["t1"], out[i - 1]["n"] + out[i + 1]["n"]
                    del out[i : i + 2]
                elif i == 0 or (i < len(out) - 1 and out[i - 1]["n"] < out[i + 1]["n"]):
                    out[i + 1]["t0"], out[i + 1]["n"] = r["t0"], out[i + 1]["n"] + r["n"]
                    del out[i]
                else:
                    out[i - 1]["t1"], out[i - 1]["n"] = r["t1"], out[i - 1]["n"] + r["n"]
                    del out[i]
                changed = True
                break
    return out


def countdowns(readings: list[tuple[float, int]], slack: float = 2.0, min_n: int = 3) -> list[dict]:
    """Countdowns from readings (game time, number shown): [{"zero", "first_seen", "from", "n"}].

    A countdown that shows v at game time g ends at g + v. Readings that agree on the end
    within `slack` seconds are one countdown; a number read wrong points somewhere else
    and is left out.
    """
    votes = sorted((g + v, g, v) for g, v in readings)
    out, i = [], 0
    while i < len(votes):
        j = i
        while j + 1 < len(votes) and votes[j + 1][0] - votes[i][0] <= slack:
            j += 1
        group = votes[i : j + 1]
        if len(group) >= min_n and len({v for _, _, v in group}) >= 2:
            first = min(group, key=lambda r: r[1])
            out.append({"zero": round(float(np.median([z for z, _, _ in group])), 1), "first_seen": round(first[1], 1), "from": int(first[2]), "n": len(group)})
        i = j + 1
    # one place counts down to one moment at a time: of two that overlap, the one read more often is real
    kept: list[dict] = []
    for c in sorted(out, key=lambda c: -c["n"]):
        if all(c["zero"] <= k["first_seen"] or c["first_seen"] >= k["zero"] for k in kept):
            kept.append(c)
    return sorted(kept, key=lambda c: c["zero"])


def wave_starts(frames: list[dict], lane: str, lo: float = 0.10, hi: float = 0.22, quiet: float = 12.0) -> list[float]:
    """Game times at which an ally wave walked out of the base on a lane: dots just past the base after `quiet` seconds without any."""
    out: list[float] = []
    last_seen = None
    for f in frames:
        if not f["ok"]:
            continue
        if any(lo <= s <= hi for s in f["lanes"][lane]["ally"]):
            if last_seen is None or f["g"] - last_seen > quiet:
                out.append(f["g"])
            last_seen = f["g"]
    return out


# ---- a whole video ----


def _allowed(video_id: str) -> dict[int, dict | None]:
    """The heroes the identity model may answer with, per match number (0: any match)."""
    from ..hud.roster import expand, roster_for

    r = roster_for(video_id)
    if not r:
        return {}

    def one(m: dict) -> dict:
        me = m.get("me")
        return {"ally": expand([h for h in m["ally"] if h != me]), "enemy": expand(m["enemy"]), "self": expand([me] if me else m["ally"])}

    out = {0: one(r)}
    for m in r.get("matches") or []:
        out[m["match"]] = one(m)
    return out


def read_video(video_id: str, fps: float = 1.0, say=lambda s: None) -> list[dict]:
    """Every in-game frame at `fps`: its places, minions and avatars. Frames outside a match are left out."""
    from ..hud.digits import DigitReader
    from ..hud.read import game_time
    from .locate import box_for
    from .reader import MinimapReader

    vdir = library.video_dir(video_id)
    timeline = json.loads((vdir / "timeline.json").read_text(encoding="utf-8"))
    box: Box = box_for(video_id)
    side = box[2]
    reader, digits = MinimapReader(), DigitReader()
    allowed = _allowed(video_id)
    digit_sites = [s for s in SITES if s.kind in DIGIT_BOX]
    boxes = {s.name: (round((s.x - DIGIT_BOX[s.kind][0]) * SIDE), round((s.y - DIGIT_BOX[s.kind][1]) * SIDE), round(2 * DIGIT_BOX[s.kind][0] * SIDE), round(2 * DIGIT_BOX[s.kind][1] * SIDE)) for s in digit_sites}

    # first the avatars, which need the crop as it is in the video; the crops are kept at SIDE
    times: list[tuple[float, int, float]] = []
    crops: list[np.ndarray] = []
    avatars: list[list] = []
    batch: list[tuple[int, np.ndarray]] = []

    def flush() -> None:
        by_match: dict[int, list[np.ndarray]] = {}
        for m, crop in batch:
            by_match.setdefault(m, []).append(crop)
        got = {m: iter(reader.read(cs, allowed.get(m) or allowed.get(0))) for m, cs in by_match.items()}
        avatars.extend(next(got[m]) for m, _ in batch)
        batch.clear()

    for t, crop in read_crops(library.source_path(video_id), box, fps):
        g = game_time(timeline, t)
        if g is None:
            continue
        times.append((t, g[0], g[1]))
        crops.append(cv2.resize(crop, (SIDE, SIDE), interpolation=cv2.INTER_AREA if side > SIDE else cv2.INTER_CUBIC))
        batch.append((g[0], crop))
        if len(batch) >= CHUNK:
            flush()
            say(f"  avatars: {len(crops)} frames, to video {t:.0f} s")
    if batch:
        flush()
    if not crops:
        return []

    # the map with everything that moves taken out
    ref = np.median(np.stack(crops[:: max(1, len(crops) // 150)]), axis=0).astype(np.uint8)
    sites = sites_on(ref)  # the first towers of the side lanes stand elsewhere for one of the two sides
    towers = TowerIcons(ref, sites)
    say("  the side lanes' first towers: at their other places (发育路 below)" if sites is TURNED else "  the side lanes' first towers: at the table's places")

    frames: list[dict] = []
    tower_names = [s.name for s in SITES if s.kind == "tower"]
    seen: list[set[str]] = []  # the towers each frame showed uncovered
    need = {s.name: [] for s in digit_sites}
    for i, ((t, m, g), raw) in enumerate(zip(times, crops)):
        crop, share = untint(raw, ref)
        circles = [(a.cx * SIDE, a.cy * SIDE, max(a.w, a.h) * SIDE / 2) for a in avatars[i]]
        shown = crop is not None
        if shown:
            crops[i] = crop  # the countdowns are read from the untinted picture too
            masks, tones = colours(crop), tower_tones(crop)
            open_ = {s.name: not covered(s, circles) and clear(s, crop, ref) for s in sites}
            states = {s.name: ((towers.read(s, tones) if s.kind in ("tower", "base") else read_site(s, masks)) if open_[s.name] else None) for s in sites}
            for side in ("ally", "enemy"):  # a team with every tower gone is another picture in the minimap's place, not a reading
                mine = [s.name for s in SITES if s.kind == "tower" and s.team == side]
                if sum(states[n] == "down" for n in mine) >= 7 and not any(states[n] in ("up", "low") for n in mine):
                    states.update(dict.fromkeys(mine))
            icons = {s.name for s in SITES if s.kind in ("tower", "base") and states[s.name] != "down"}
        else:
            masks, states, icons, open_ = {}, {s.name: None for s in SITES}, set(), {}
        seen.append({n for n in tower_names if open_.get(n)})
        frames.append({
            "t": round(t, 2), "m": m, "g": round(g, 2), "ok": shown, "fit": round(share, 2),
            "sites": states,
            "count": {},
            "lanes": read_minions(masks, circles, icons, np.abs(crop.astype(np.int16) - ref).max(axis=2), sites) if shown else {lane: {"ally": [], "enemy": []} for lane in LANES},
            "heroes": [{"team": a.team, "hero": a.hero, "x": round(a.cx, 3), "y": round(a.cy, 3), "conf": round(a.conf, 2), "hero_conf": round(a.hero_conf, 2)} for a in avatars[i]] if shown else [],
        })  # fmt: skip
        if shown:
            for s in digit_sites:  # a countdown is only looked for where the marker is away
                v = states[s.name]
                if v == "down" or (v and v.endswith(":away")):
                    need[s.name].append(i)
    # a tower reading counts only between two frames that showed the place too: the detector
    # misses an avatar for a frame, a panel is half way in
    for i, f in enumerate(frames):
        for n in tower_names:
            if f["sites"][n] and not (0 < i < len(frames) - 1 and n in seen[i - 1] and n in seen[i + 1]):
                f["sites"][n] = None
    for s in digit_sites:
        idx = need[s.name]
        for k in range(0, len(idx), 64):
            part = idx[k : k + 64]
            for i, fields in zip(part, digits.read([crops[j] for j in part], [boxes[s.name]])):
                ds = fields[0]
                if 1 <= len(ds) <= 2 and min(d.conf for d in ds) >= 0.4:
                    frames[i]["count"][s.name] = int("".join(str(d.d) for d in ds))
    say(f"  {len(frames)} frames read")
    return frames


def events(frames: list[dict]) -> list[dict]:
    """Per match: towers fallen, camps and buffs cleared and back, river monsters, countdowns, wave starts."""
    out = []
    for m in sorted({f["m"] for f in frames}):
        fs = [f for f in frames if f["m"] == m]
        ok = [f for f in fs if f["ok"]]
        towers, camps, river = {}, {}, {}
        for s in SITES:
            seq = [(f["g"], f["sites"][s.name]) for f in fs]
            if s.kind in ("tower", "base"):
                known = [v for _, v in seq if v]
                fell = fall(seq)
                towers[s.name] = {"seen": len(known), "fell": fell, "low_from": low_since(seq, fell)}
            elif s.kind in ("camp", "buff"):
                rs = runs(seq)
                item = {"runs": rs}
                if s.kind == "buff":
                    item["countdowns"] = countdowns([(f["g"], f["count"][s.name]) for f in fs if s.name in f["count"]])
                camps[s.name] = item
            else:
                kinds = Counter(v.split(":")[0] for _, v in seq if v)
                rs = runs([(g, v.split(":")[1] if v else None) for g, v in seq])
                river[s.name] = {
                    "icon": kinds.most_common(1)[0][0] if kinds else None,
                    "runs": rs,
                    "countdowns": countdowns([(f["g"], f["count"][s.name]) for f in fs if s.name in f["count"]]),
                }
        waves = {}
        for lane in LANES:
            starts = wave_starts(fs, lane)
            gaps = np.diff(starts) if len(starts) > 1 else np.array([])
            gaps = gaps[(gaps > 20) & (gaps < 50)]  # one wave to the next; longer gaps have a wave unseen in between
            waves[lane] = {"starts": [round(g, 1) for g in starts], "period_s": round(float(np.median(gaps)), 1) if len(gaps) >= 3 else None}
        out.append({"match": m, "frames": len(fs), "frames_minimap_shown": len(ok), "towers": towers, "camps": camps, "river": river, "waves": waves})
    return out


def run(video_id: str, fps: float = 1.0, redo: bool = False, say=lambda s: None) -> dict:
    path = library.video_dir(video_id) / STORE
    if path.exists() and not redo:
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("fps") == fps and old.get("version") == VERSION:
            return old
    frames = read_video(video_id, fps, say)
    out = {"video_id": video_id, "version": VERSION, "fps": fps, "side": SIDE, "matches": events(frames), "frames": frames}
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    shown = sum(1 for f in frames if f["ok"])
    library.mark_stage(library.load(video_id), "minimap_layers", {"fps": fps, "version": VERSION}, {"file": STORE, "frames": len(frames), "frames_minimap_shown": shown, "matches": len(out["matches"])})
    return out


VERSION = 7


# ---- looking at it ----


def fmt(g: float | None) -> str:
    return "?" if g is None else f"{int(g) // 60}:{int(g) % 60:02d}"


def describe(d: dict) -> str:
    """The events of a read video in words."""
    lines = []
    for m in d["matches"]:
        lines.append(f"match {m['match']}: {m['frames']} frames in game, minimap shown in {m['frames_minimap_shown']}")
        fell = sorted(((v["fell"]["by"], n, v["fell"]) for n, v in m["towers"].items() if v["fell"]))
        lines.append("  towers fallen: " + (", ".join(f"{n} {fmt(f['after'])}-{fmt(f['by'])}" for _, n, f in fell) or "none"))
        low = sorted((v["low_from"], n) for n, v in m["towers"].items() if v.get("low_from") is not None)
        lines.append("  towers low from: " + (", ".join(f"{n} {fmt(g)}" for g, n in low) or "none"))
        for n, r in m["river"].items():
            alive = [x for x in r["runs"] if x["state"] == "alive"]
            lines.append(f"  {n} ({r['icon']}): alive " + (", ".join(f"{fmt(x['t0'])}-{fmt(x['t1'])}" for x in alive) or "never seen") + "; countdowns to " + (", ".join(fmt(c["zero"]) for c in r["countdowns"]) or "none"))
        for n, c in m["camps"].items():
            if BY_NAME[n].kind != "buff":
                continue
            ups = [x for x in c["runs"] if x["state"] == "up"]
            lines.append(f"  {n}: there " + (", ".join(f"{fmt(x['t0'])}-{fmt(x['t1'])}" for x in ups) or "never seen") + "; countdowns to " + (", ".join(fmt(x["zero"]) for x in c["countdowns"]) or "none"))
        lines.append("  waves every " + ", ".join(f"{lane} {w['period_s']} s ({len(w['starts'])} seen, first {fmt(w['starts'][0]) if w['starts'] else '?'})" for lane, w in m["waves"].items()))
    return "\n".join(lines)


MARK = {"up": (80, 255, 80), "low": (0, 165, 255), "down": (60, 60, 255), None: (160, 160, 160)}


def draw(crop: np.ndarray, frame: dict, size: int = 660) -> np.ndarray:
    """The crop enlarged twice side by side: as it is, and with what was read drawn over it."""
    big = cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC)
    over = big.copy()
    k = size / SIDE
    for s in SITES:
        v = frame["sites"][s.name]
        hw, hh = HALF[s.kind]
        cx, cy = round(s.x * size), round(s.y * size)
        state = v.split(":")[-1] if v else None
        colour = MARK["up" if state in ("up", "alive") else "low" if state == "low" else "down" if state in ("down", "away") else None]
        if s.kind == "river":
            label = (v or "?") + (f" {frame['count'][s.name]}" if s.name in frame["count"] else "")
            cv2.putText(over, label, (cx - 46, cy + round(hh * k) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
            cv2.rectangle(over, (cx - round(hw * k), cy - round(hh * k)), (cx + round(hw * k), cy + round(hh * k)), colour, 1)
            continue
        cv2.rectangle(over, (cx - round(hw * k), cy - round(hh * k)), (cx + round(hw * k), cy + round(hh * k)), colour, 1)
        if state == "down":
            cv2.line(over, (cx - 5, cy - 5), (cx + 5, cy + 5), colour, 2)
            cv2.line(over, (cx - 5, cy + 5), (cx + 5, cy - 5), colour, 2)
        if s.name in frame["count"]:
            cv2.putText(over, str(frame["count"][s.name]), (cx + round(hw * k) + 2, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    for lane, (p, seg, cum) in _LANE.items():
        for team, colour in (("ally", (255, 255, 255)), ("enemy", (0, 255, 255))):
            for sfrac in frame["lanes"][lane][team]:
                d = sfrac * cum[-1]
                i = min(int(np.searchsorted(cum, d, side="right")) - 1, len(seg) - 1)
                q = p[i] + (d - cum[i]) / seg[i] * (p[i + 1] - p[i])
                cv2.circle(over, (round(q[0] * size), round(q[1] * size)), 7, colour, 1)
    tag = f"{frame.get('video_id', '')} t={frame['t']} g={fmt(frame['g'])}" + ("" if frame["ok"] else "  NOT THE MINIMAP")
    cv2.putText(big, tag, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    return np.hstack([big, over])


def sheet(video_id: str, n: int, seed: int, tag: str | None = None) -> Path:
    """Draw `n` random in-game frames with their readings and store the readings for checking."""
    from ..frames import frame_at
    from .locate import box_for

    d = run(video_id)
    rng = random.Random(seed)
    picks = sorted(rng.sample(d["frames"], min(n, len(d["frames"]))), key=lambda f: f["t"])
    x, y, w, h = box_for(video_id)
    out = GOLDEN / (tag or f"{video_id}_s{seed}")
    out.mkdir(parents=True, exist_ok=True)
    src = library.source_path(video_id)
    rows = []
    for i, f in enumerate(picks, 1):
        crop = cv2.resize(frame_at(src, f["t"])[y : y + h, x : x + w], (SIDE, SIDE), interpolation=cv2.INTER_AREA if w > SIDE else cv2.INTER_CUBIC)
        pic = draw(crop, {**f, "video_id": f"#{i} {video_id}"})
        rows.append(pic)
    for k in range(0, len(rows), 3):
        cv2.imwrite(str(out / f"sheet_{k // 3 + 1}.jpg"), np.vstack(rows[k : k + 3]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    pred = {"video_id": video_id, "seed": seed, "frames": [{"i": i, "t": f["t"], "g": f["g"], "ok": f["ok"], "sites": f["sites"], "count": f["count"], "lanes": f["lanes"]} for i, f in enumerate(picks, 1)]}
    (out / "pred.json").write_text(json.dumps(pred, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def score() -> list[dict]:
    """Checked sheets against what the reader says now.

    `labels.json` of a sheet holds, per frame number, only what was wrong on the sheet:
    {"3": {"sites": {"enemy_mid_1": "down"}, "count": {"river_top": 37}, "minions": {"missed": 1, "false": 0}}}.
    Every other reading of that frame was checked and is right as stored in `pred.json`.
    """
    out = []
    for folder in sorted(GOLDEN.glob("*")):
        if not (folder / "labels.json").exists():
            continue
        pred = json.loads((folder / "pred.json").read_text(encoding="utf-8"))
        fixes = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
        now = {round(f["t"], 2): f for f in run(pred["video_id"])["frames"]}
        tally: Counter = Counter()
        for f in pred["frames"]:
            fix = fixes.get(str(f["i"]), {})
            cur = now.get(round(f["t"], 2))
            for s in SITES:
                truth = fix.get("sites", {}).get(s.name, f["sites"][s.name])
                got = cur["sites"][s.name] if cur else None
                kind = "tower" if s.kind == "base" else s.kind
                if truth == "covered":  # nothing to read: the reader should say nothing
                    tally[f"{kind}_made_up"] += got is not None
                    continue
                if truth is None:  # the reader said nothing and the checker let it stand
                    continue
                tally[f"{kind}_n"] += 1
                tally[f"{kind}_right"] += got == truth
                tally[f"{kind}_wrong"] += got is not None and got != truth
            counts = {**f["count"], **fix.get("count", {})}
            for name, v in counts.items():
                if v is None:
                    tally["count_made_up"] += cur is not None and name in cur["count"]
                    continue
                tally["count_n"] += 1
                tally["count_right"] += cur is not None and cur["count"].get(name) == v
            mm = fix.get("minions", {})
            dots = sum(len(v) for lane in f["lanes"].values() for v in lane.values())
            tally["minion_marked"] += dots
            tally["minion_false"] += mm.get("false", 0)
            tally["minion_missed"] += mm.get("missed", 0)
        out.append({"sheet": folder.name, "video_id": pred["video_id"], "frames": len(pred["frames"]), **tally})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_id", nargs="?")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--sheet", type=int, metavar="N")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--score", action="store_true")
    args = ap.parse_args()
    if args.score:
        for r in score():
            print(json.dumps(r, ensure_ascii=False))
        return
    if not args.video_id:
        ap.error("a video id is needed")
    if args.sheet:
        print("sheet in", sheet(args.video_id, args.sheet, args.seed))
        return
    print(describe(run(args.video_id, redo=args.redo, say=print)))


if __name__ == "__main__":
    main()
