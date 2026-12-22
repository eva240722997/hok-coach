"""Where 干将莫邪's two swords fly, worked out from the tablet's own screen.

Measured on the tablet in the training camp (2026-12-21), by holding a skill, reading the path and the
crossed-swords marker the game draws, cancelling, and then by casting at the dummy and reading what it did:

- The two swords of a skill leave the hero on two mirrored arcs and meet at a fixed distance, whatever the
  finger's travel: only the finger's direction matters. The unit here, one "reach", is where the game draws
  skill 3's crossed-swords marker; the swords themselves fly wider and further than what is drawn, and
  meet at about 1.1 reaches (skill 2's at about 0.72).
- A sword hurts whoever its arc passes through, anywhere along it. So an enemy at the meeting distance is
  hit by both swords with the finger straight at him; a nearer one stands between the two arcs, and the
  finger straight at him sends both swords round him. He is hit by one sword with the finger turned off
  him: clockwise (toward +degrees) for the purple sword's arc, counter-clockwise for the red sword's.
- How far to turn is not taken from what the game draws. It was fitted to 581 shots at the dummy: ladders
  of turns, both ways, from six bearings all round him and many distances, each shot read for the purple
  and for the red mark (`PASS`, `HIT_R`). Fitted together with a common offset of the dummy's place and a
  rotation of the aim, both of which came out as nothing (5 px, half a degree): the places read off the
  picture are right, and the same turn serves at every bearing.
- The picture is a camera looking down at a slant: the ground maps to it by `Ground` (fitted to 1-3 px).
- A sword that hurts an enemy leaves the game's own mark on him for about three seconds: a purple slash for
  the purple sword, a red one for the red sword, both in a red ring when both hit. The training camp's dummy
  loses no health, so these marks -- not the health bar -- say whether a cast hit (`Marks`, `judge`).

Nothing here touches the device; `hok.live.aim` does the pressing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

DRAWN = {"3": 1.0, "2": 0.633}  # where the game draws each skill's crossed-swords marker while it is held, in reaches (skill 3's is the unit)
REACH = {"3": 1.10, "2": 0.72}  # where the swords were found to meet: further out than drawn
DRAG_DEV = 190.0  # device px the finger travels: past the wheel's dead middle, short of its edge and of the cancel cross

# The turn off an enemy's bearing (degrees) that sends one sword through him, by his distance from the hero
# (reaches), fitted to the shots that did and did not mark the dummy. A table ends where the shots did.
PASS = {
    "3": ((0.10, 58.0), (0.13, 54.0), (0.16, 49.0), (0.20, 45.0), (0.27, 43.0), (0.35, 41.5), (0.42, 41.0), (0.50, 40.0), (0.58, 32.0), (0.66, 24.0), (0.74, 19.5), (0.82, 14.0), (0.90, 8.0), (0.98, 4.5), (1.06, 1.5), (1.12, 0.0), (1.20, 0.0)),
    "2": ((0.10, 58.0), (0.13, 54.0), (0.16, 49.0), (0.20, 44.0), (0.25, 39.0), (0.30, 36.5), (0.36, 34.0), (0.44, 28.5), (0.52, 21.5), (0.58, 12.5), (0.64, 5.0), (0.70, 3.0), (0.74, 0.0), (0.81, 0.0)),
    # The far ends were measured on 2026-12-21 with straight shots at the camp's standing puppet, two shots a
    # place, 295 in all, from bearings -165 to -35 and a few with him below the hero (18, 35, 90). Skill 3: a
    # sword landed 82 times of 83 from 1.12 to 1.228 (the one being a cast that killed him, judged before his
    # bar was read), then 8 of 16 at 1.229-1.25 (at -60: 2 of 6 at 1.229), 0 of 10 beyond. Skill 2: 71 of 71
    # from 0.69 to 0.826, then 12 of 14 at 0.827-0.856 (both misses at -90, 0.827-0.829, where two shots at
    # 0.832 landed a sword), 0 of 14 beyond. The tables end 0.02 inside the nearest miss: 1.20 and 0.81.
    #
    # The near ends were measured on 2026-12-22 (tags near1 to near3: 237 shots at a hero dummy from 0.13 to 0.46, turns
    # 0 to 105 either way). Until then the tables began at 0.50 and 0.25, only because nobody had fired from nearer,
    # and the Kill button took everybody nearer for out of the swords' way. One sword lands all the way in, turned
    # half way between straight at him and straight past him: at 0.14 from under 30 to 75-90 degrees, at 0.18 to 0.22
    # from 15-22 to 68-75, at 0.25 from 15-22 to 54-62, at 0.30 to 60-75, at 0.35 from 22-54 to 54-62, at 0.41 from under 30
    # to 45-60. Every one of the 30 shots at 45 degrees landed, skill 2 and skill 3 alike. Nearer still (tags face1, face2,
    # ring1, 200 shots placed by the ring under his feet, `LOCK_OFF`): at 0.09 to 0.15 from 20-25 to 75-85, every time.
}
# Where the finger straight at him lands BOTH swords, the whole of the damage (the tablet's button turns gold
# there): out to this distance and no further. Beyond it the swords have passed each other and one alone
# lands, which one changing with the bearing. The same shots: skill 2 marked him with both swords 49 times
# of 49 from 0.62 to 0.785, 23 of 26 from there to 0.826 (one sword at 0.80 at -60, 0.824 below him), and
# mostly one beyond; skill 3 both 53 of 53 from 0.98 to 1.16 and 8 of 8 from there to 1.176 (plus five casts
# that killed him, which leave no mark to count), then one sword alone 8 of 8 at 1.179-1.19 at -90 and -60
# while both still landed to 1.18 at -35 and to 1.22 on the left. Each end is 0.02 to 0.03 inside the
# nearest shot that landed one sword at any bearing.
BOTH_END = {"2": 0.78, "3": 1.15}
HIT_R = {"3": 0.14, "2": 0.14}  # reaches to the side of its path at which a sword still marked him
# The same nearer in, where the path bends too much for that: half the width of the turns that landed (degrees), by distance.
HALF_NEAR = ((0.10, 34.0), (0.15, 30.0), (0.20, 26.0), (0.25, 20.0), (0.35, 17.0), (0.46, 17.5))
# On top of the hero: an enemy this near stands inside both swords as they leave the hero's hands, and the finger
# straight at him lands both, as much as where they meet far out. (Measured 2026-12-22, tags face1, face2, ring1, edge1,
# 260 shots.) At 0.05 both land whatever the direction, 24 of 24 all round; at 0.09 to 0.11 from about 8 degrees to the one
# side to 12 to the other. Then it ends at once: at 0.14 both landed below him and none to the right of him, and
# straight at him between 0.14 and 0.46 the swords go by on either side, 24 times of 24. So beyond this one sword is
# sent through him instead, turned well off (`PASS`), which lands every time.
FACE = 0.11
FACE_ROOM = ((0.05, 180.0), (0.07, 40.0), (0.09, 10.0), (0.11, 8.0))  # degrees the aim may be off and still land both, by distance
# The ring under a locked hero's feet lies this much to the right of and under the place `his_ground` has for him, px of a
# picture 1920 wide: 7 and 9 for a tall one in 35 pictures, 6 and 7 by the shots, which start from the hero's own place
# reckoned the same way (`my_ground`). The ring's place is brought back by it, so that both are told in one frame.
LOCK_OFF = (6.0, 8.0)
GUARD = 4.0  # degrees the two swords' turns must run together by before the finger goes straight at him
D_ERR = 0.02  # reaches an enemy's distance may be misread by: where the turn changes fast with distance, that costs room


def pass_deg(skill: str, d: float) -> float | None:
    """The turn off his bearing that sends one of this skill's swords through an enemy `d` reaches away; None if none does."""
    table = PASS[skill]
    if not table[0][0] <= d <= table[-1][0]:
        return None
    return float(np.interp(d, [r for r, _ in table], [t for _, t in table]))


def half_deg(skill: str, d: float) -> float:
    """Degrees either side of that turn at which the sword still marks an enemy `d` reaches away."""
    if d <= HALF_NEAR[-1][0]:
        return float(np.interp(d, [r for r, _ in HALF_NEAR], [h for _, h in HALF_NEAR]))
    return math.degrees(math.asin(min(1.0, HIT_R[skill] / d)))


def face_room(d: float) -> float | None:
    """For an enemy on top of the hero (`FACE`): the degrees the aim may be off him with both swords still landing; None farther off."""
    return float(np.interp(d, [r for r, _ in FACE_ROOM], [h for _, h in FACE_ROOM])) if d <= FACE else None


@dataclass(frozen=True)
class Ground:
    """The ground about the player's hero as the tablet's camera draws it. One unit = skill 3's reach."""

    alpha: float = 374.3  # frame px a unit sideways is, on the hero's own row (picture 1920 px wide)
    gamma: float = 255.9  # frame px a unit toward the camera is, on the hero's own row
    beta: float = 0.1417  # the slant: what is nearer the camera (lower in the picture) is drawn larger
    width: float = 1920.0  # the picture these were measured in

    def to_world(self, px: tuple[float, float], origin: tuple[float, float], frame_w: float = 1920.0) -> tuple[float, float]:
        k = self.width / frame_w
        u, v = (px[0] - origin[0]) * k, (px[1] - origin[1]) * k
        y = v / (self.gamma + self.beta * v)
        return u * (1.0 - self.beta * y) / self.alpha, y

    def to_screen(self, x: float, y: float, origin: tuple[float, float], frame_w: float = 1920.0) -> tuple[float, float]:
        k = frame_w / self.width
        den = 1.0 - self.beta * y
        return origin[0] + k * self.alpha * x / den, origin[1] + k * self.gamma * y / den


GROUND = Ground()


def my_ground(box: tuple[float, float, float, float]) -> tuple[float, float]:
    """Where the player's hero stands, from his own box (its top edge is his health bar, which never jitters)."""
    x0, y0, x1, _ = box
    w = x1 - x0
    return (x0 + x1) / 2.0 - 0.053 * w, y0 + 0.432 * w


def his_ground(box: tuple[float, float, float, float], mine: tuple[float, float, float, float] | None = None) -> tuple[float, float]:
    """Where an enemy stands, from his bar alone: a little left of its middle, and under its top by a little
    more the lower on the screen he is.

    Only the top and the sides of his box are used: they are his bar's, which the game draws over everything,
    while the box's lower edge moves with his pose and is cut short when his feet are under the player's own
    bar, a button or another figure (seen 9 to 14 px short). Read off 319 boxes of the dummy all round the
    hero: his feet are 0.432 of the bar's width under its top where the hero's own are, plus 0.027 of it, plus
    0.034 of how much lower on the screen than the hero he stands (the camera looks down at a slant, so what
    is nearer to it is drawn larger). `mine` is the player's own box; without it the two are taken as level.
    The sideways place is the one the shots at the dummy fitted (`PASS`).
    """
    x0, y0, x1, _ = box
    w = x1 - x0
    under = y0 + 0.432 * w
    lower = under - (mine[1] + 0.432 * (mine[2] - mine[0])) if mine is not None else 0.0
    return (x0 + x1) / 2.0 - 0.085 * w, under + 0.027 * w + 0.034 * lower


def his_box(ground: tuple[float, float], mine: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """`his_ground` the other way round: where the bar of an enemy hero who stands at `ground` is drawn. (Bars are all
    as wide as the player's own; the lower edge is a standing figure's, which nothing reads.)"""
    w = mine[2] - mine[0]
    mid = ground[0] + 0.085 * w
    under = (ground[1] - 0.027 * w + 0.034 * (mine[1] + 0.432 * w)) / 1.034
    return mid - w / 2.0, under - 0.432 * w, mid + w / 2.0, under + 0.07 * w


OUTLINE_MIN = 0.92  # `hero_outline` of a locked hero is 0.99 and more, of a locked monster 0.83 at the most


def hero_outline(frame: np.ndarray, box: tuple[float, float, float, float], mine: tuple[float, float, float, float]) -> float | None:
    """How much of the orange outline round a locked hero's bar is there, if his bar is at `box` or up to 20 px higher
    or lower (heroes are not all as tall): the share of its lower or its upper line, whichever is the better, of what
    the player's own bar (`mine`) leaves in view; None when it covers both.

    A monster's bar has the same outline, of another length: a line as long as a hero's is a hero's. In 291 pictures
    of locked monsters beside the hero the share was 0.83 at the most; in the 11 of a locked hero whose bar lay under
    the player's own, seven of them from a fight, 0.99 and more (2026-12-22).
    """
    w = mine[2] - mine[0]
    x0, x1 = int(max(0, box[0] + 0.2 * w)), int(box[2] - 0.02 * w)
    best = None
    for top, low in ((0.09, 0.26), (-0.10, 0.03)):
        y0, y1 = int(max(0, round(box[1] + top * w))), int(round(box[1] + low * w))
        part = frame[y0:y1, x0:x1]
        if part.size == 0:
            continue
        orange = cv2.inRange(cv2.cvtColor(part, cv2.COLOR_BGR2HSV), RING["low"], RING["high"]) > 0
        under = np.zeros(orange.shape, bool)
        ax0, ax1, ay0, ay1 = (max(0, int(v)) for v in (mine[0] - 3 - x0, mine[2] + 3 - x0, mine[1] - 3 - y0, mine[1] + 0.16 * w - y0))
        under[ay0:ay1, ax0:ax1] = True
        # the names are written over it, his and the player's: where there is writing the line is not looked for
        hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV)
        under |= cv2.dilate(((hsv[..., 2] > 185) & (hsv[..., 1] < 70)).astype(np.uint8), np.ones((5, 9), np.uint8)) > 0
        orange &= ~under
        for r in range(orange.shape[0] - 2):
            free = ~under[r : r + 3].any(0)
            if free.sum() >= 0.06 * w:
                share = float(orange[r : r + 3].any(0)[free].mean())
                best = share if best is None else max(best, share)
    return best


LOCKED = {"reach": (1.25, 0.32), "free": 0.22, "min": 0.80}  # `locked_bar`: how far from the player's own bar it looks (bar widths), the share of the outline that must be in view, and of that the share that must be orange


@lru_cache(maxsize=4)
def _outline_shapes(w: int) -> tuple[np.ndarray, np.ndarray, int, int]:
    """The outline the game draws round the bar of a locked hero, and what the player's own bar covers, at half size: 1
    where it is. Both for a bar `w` px wide with its upper left corner at the answer's last two numbers (px of the half
    size). Learnt from 120 pictures of a locked hero: the drawn shape and theirs share 4014 of 4047 px."""
    k = w / 206.0
    x0, y0, size = round(80 * k), round(26 * k), (round(84 * k), round(312 * k))
    at = lambda x, y: (round(x0 + x * k), round(y0 + y * k))  # noqa: E731
    line = np.zeros(size, np.uint8)
    cv2.circle(line, at(-29.7, 15.5), round(38.6 * k), 1, -1)
    cv2.rectangle(line, at(-8, -9), at(218, 41), 1, -1)
    cv2.circle(line, at(-29.7, 15.5), round(31.6 * k), 0, -1)
    cv2.rectangle(line, at(-8, -4), at(210, 35), 0, -1)
    own = np.zeros(size, np.uint8)
    cv2.circle(own, at(-29.7, 15.5), round(33 * k), 1, -1)
    cv2.rectangle(own, at(-8, -6), at(212, 37), 1, -1)
    half = lambda a: cv2.resize(a, (size[1] // 2, size[0] // 2), interpolation=cv2.INTER_NEAREST)  # noqa: E731
    return half(line), half(own), x0 // 2, y0 // 2


def locked_bar(frame: np.ndarray, mine: tuple[float, float, float, float]) -> tuple[tuple[float, float, float, float], float] | None:
    """The bar of a locked enemy hero that lies partly under the player's own: (its box, how sure), None if there is none.

    The game draws an orange outline round the whole of it, the badge with his level and the bar, and that shape is
    unlike anything else on the screen. It is looked for all about the player's own bar, and only what that one, and the
    names written over both, leave in view is asked for. So he is found where no reader of red bars has him, and where
    grass hides him and the ring under his feet (2026-12-22: on top of the hero in the river's grass nothing had him).
    """
    w = mine[2] - mine[0]
    line, own, ax, ay = _outline_shapes(int(round(w)))
    rx, ry = int(LOCKED["reach"][0] * w), int(LOCKED["reach"][1] * w)
    x0, y0 = int(round(mine[0])) - rx - 2 * ax, int(round(mine[1])) - ry - 2 * ay
    x1, y1 = x0 + 2 * (rx + line.shape[1]), y0 + 2 * (ry + line.shape[0])
    fh, fw = frame.shape[:2]
    part = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, fw), min(y1, fh)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    part[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0] = frame[cy0:cy1, cx0:cx1]
    hsv = cv2.cvtColor(cv2.resize(part, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, RING["low"], RING["high"])
    if cv2.countNonZero(orange) < 0.2 * line.sum():
        return None
    # what can be seen: not under the player's own bar, nor under writing (white, with a dark edge)
    free = np.full(orange.shape, 1, np.uint8)
    white = ((hsv[..., 2] > 185) & (hsv[..., 1] < 70)).astype(np.uint8)
    free[cv2.dilate(white, np.ones((3, 5), np.uint8)) > 0] = 0
    oy, ox = ry // 2, rx // 2
    free[oy : oy + own.shape[0], ox : ox + own.shape[1]][own > 0] = 0
    shape = line.astype(np.float32)
    seen = cv2.matchTemplate(free.astype(np.float32), shape, cv2.TM_CCORR)
    lit = cv2.matchTemplate(((orange > 0) & (free > 0)).astype(np.float32), shape, cv2.TM_CCORR)
    share = np.where(seen >= LOCKED["free"] * line.sum(), lit / np.maximum(seen, 1.0), 0.0)
    # the most of it lit, and of places as good the one with most of it in view: a line slid along itself fits as well, its end does not
    worth = lit - 2.0 * (seen - lit)
    worth[share < LOCKED["min"]] = -1e9
    _, top, _, (bx, by) = cv2.minMaxLoc(worth)
    if top <= 0:
        return None
    left, up = x0 + 2.0 * (bx + ax), y0 + 2.0 * (by + ay)
    return (left, up, left + w, up + 0.5 * w), round(float(share[by, bx]), 2)


BESIDE = {"low": 0.9, "line": 0.72, "part": 0.05, "bare": 0.97}  # `beside_bar`: how much of a band must be its colour or empty, how much of an edge must be dark, the least that must stick out (bar widths), the edges of a bar without mana


def beside_bar(frame: np.ndarray, mine: tuple[float, float, float, float]) -> tuple[tuple[float, float, float, float], float] | None:
    """The bar of an enemy hero that sticks out from under the right end of the player's own: (its box, how sure).

    He stands to the right of the player's hero, no nearer than what the game locks, both bars at one height, so his
    level and the left part of his bar are covered: the detector, which knows a hero by both, has nobody there
    (2026-12-22, 0.33 reaches to the right in plain view). Read as it is drawn: health red, what is lost of it dark; under
    it the mana, blue or dark; a dark line round both, which ends the bar. With so little health left that no red sticks
    out he is not told from a teammate, and is not answered.
    """
    w = mine[2] - mine[0]
    k = w / 206.0
    x0, up = int(round(mine[2] + 5 * k)), int(round(mine[1] - 42 * k))
    x1, low = int(round(mine[2] + 222 * k)), int(round(mine[1] + 80 * k))
    if up < 0 or low > frame.shape[0] or x1 > frame.shape[1]:
        return None
    hsv = cv2.cvtColor(frame[up:low, x0:x1], cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    red, blue, dark = ((h <= 5) | (h >= 173)) & (s >= 110) & (v >= 110), (h >= 98) & (h <= 118) & (s >= 60) & (v >= 140), v < 80
    n = max(6, int(round(8 * k)))  # the columns next to the player's own bar
    best = None
    for y0 in range(int(round(8 * k)), int(round(76 * k))):  # his bar's top edge, as the boxes have it (the first row of the health band): from where the player's own bar covers some of it
        a = lambda t: y0 + int(round(t * k))  # noqa: E731
        hp, mp = slice(a(3), a(17)), slice(a(24), a(29))
        edge_red = float(red[hp, :n].mean())
        if edge_red < 0.6:
            continue
        if float(dark[a(19) : a(22), :n].mean()) < 0.5:  # the line between health and mana
            continue
        fits = ((red | dark)[hp].mean(0) >= BESIDE["low"]) & ((blue | dark)[mp].mean(0) >= 0.75)
        fits = cv2.morphologyEx(np.pad(fits, 3, constant_values=False).astype(np.uint8)[None], cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))[0, 3:-3] > 0  # the edge of a tick of the scale is neither
        gone = np.nonzero(~fits)[0]
        end = int(gone[0]) if len(gone) else len(fits)
        if end < BESIDE["part"] * w or end >= len(fits) - 1:
            continue
        tail = dark[a(1) : a(30), max(0, end - 3) : end].mean(0)
        sides = [float(dark[a(-4) : a(-1), :end].max(0).mean()), float(dark[a(19) : a(22), :end].max(0).mean()), float(dark[a(31) : a(35), :end].max(0).mean()), float(tail.max(initial=0.0))]
        # a creature's bar has no mana, and a red flash no lines: with no blue in sight every line must be whole
        if min(sides) < (BESIDE["line"] if float(blue[mp, :end].mean()) >= 0.1 else BESIDE["bare"]):
            continue
        worth = (edge_red + float((blue | dark)[mp, :end].mean()) + sum(sides), y0, end)
        if best is None or worth > best:
            best = worth
    if best is None:
        return None
    right = x0 + best[2] - 3.5 * k
    top = up + best[1]
    return (right - w, float(top), right, top + 0.5 * w), round(best[0] / 6.0, 2)


def is_green(frame: np.ndarray, box: tuple[float, float, float, float]) -> float:
    """How much of the bar at the top of a box is the player's own green (a teammate's is blue)."""
    x0, y0, x1, _ = (int(round(v)) for v in box)
    band = frame[max(0, y0 - 4) : y0 + 26, max(0, x0) : x1]
    if band.size == 0:
        return 0.0
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (40, 120, 120), (75, 255, 255)) > 0
    return float(green.any(0).mean())


@dataclass
class Option:
    """One way to hit an enemy: which skill, which way the finger goes, and which sword should reach him."""

    skill: str
    deg: float  # the finger's direction (0 = right, 90 = down)
    kind: str  # "cross": he stands where the swords meet, both hit; "arc": one sword's arc runs through him
    off: float  # degrees the finger is turned off him
    room: float  # degrees the aim may be wrong by and still hit


def solve(x: float, y: float, only: str | None = None, turn: int = 1) -> list[Option]:
    """The ways to hit an enemy standing (x, y) reaches from the hero, the one with most room for error first.

    For each skill whose swords pass his distance. One sword ("arc"): the finger turned off him by what puts
    that sword's path through him (`PASS`) -- `turn` +1 for the purple sword (clockwise), -1 for the red
    one; the aim may be out by `half_deg` either way. Both ("cross"): near where the swords meet the two
    swords' turns run together, and the finger straight at him is covered on one side by one sword and on
    the other by the other -- twice the room, so it is taken as soon as the turns overlap by `GUARD`. Past
    `BOTH_END` the finger still goes straight at him, but one sword lands, and the way is called "arc".
    An enemy on top of the hero (`FACE`) gets both as well, straight at him. None if he stands beyond where the
    swords meet.
    """
    d = math.hypot(x, y)
    phi = math.degrees(math.atan2(y, x))
    out = []
    for skill in PASS:
        if only and skill != only:
            continue
        if d <= FACE:
            out.append(Option(skill, phi, "cross", 0.0, round(face_room(d), 1)))
            continue
        off = pass_deg(skill, d)
        if off is None:
            continue
        half = half_deg(skill, d)
        steep = abs((pass_deg(skill, min(d + 0.01, PASS[skill][-1][0])) or off) - (pass_deg(skill, max(d - 0.01, PASS[skill][0][0])) or off)) / 0.02
        if off <= half - GUARD:
            # straight at him: both swords out to where they were seen to land together, one alone beyond
            out.append(Option(skill, phi, "cross" if d <= BOTH_END[skill] else "arc", 0.0, round(half + off - steep * D_ERR, 1)))
        else:
            out.append(Option(skill, phi + turn * off, "arc", round(turn * off, 1), round(half - steep * D_ERR, 1)))
    return sorted(out, key=lambda o: -o.room)


@dataclass
class Shot:
    """One cast at several enemies: which skill, which way the finger goes, and which sword should reach whom."""

    skill: str
    deg: float  # the finger's direction (0 = right, 90 = down)
    kind: str  # what the first enemy gets: "cross" both swords, "arc" one
    off: float  # degrees the finger is turned off the first enemy
    room: float  # degrees the aim may be wrong by and still do all of this
    hits: list  # per enemy, in the order given: "both", "purple", "red" or ""

    @property
    def worth(self) -> tuple:
        """What a shot is worth, the most first: swords on the first enemy, then how many others are hit, then swords on them."""
        others = [h for h in self.hits[1:] if h]
        return (2 if self.hits[0] == "both" else 1 if self.hits[0] else 0, len(others), sum(2 if h == "both" else 1 for h in others))

    @property
    def count(self) -> int:
        """How many of the enemies a sword reaches."""
        return sum(1 for h in self.hits if h)

    @property
    def both(self) -> int:
        """How many of the enemies stand in the cross: both swords land on them, the whole of the damage."""
        return sum(1 for h in self.hits if h == "both")

    @property
    def swords(self) -> int:
        """How many swords land in all: two on an enemy in the cross, one on an enemy a single arc passes."""
        return self.count + self.both

    casts: int = 0  # at a wave: how many casts in all until everybody in reach is dead, this one first (0: their health is not known)
    use: float = 0.0  # ... and the swords of this one that are not wasted on somebody who is dead without them

    @property
    def wave_worth(self) -> tuple[float, float, int, int]:
        """What a cast at a minion wave is worth, the most first: the fewer casts until the wave is gone; the swords it
        lands that somebody still needs; then the clump in its cross (two minions or more: one alone is no clump); then
        how many of them it reaches. Where nobody's health is known every sword is needed."""
        return -self.casts, self.use if self.casts else self.swords, self.both if self.both >= 2 else 0, self.count


def reach(skill: str, x: float, y: float) -> tuple[float, float, float, float] | None:
    """Where the finger may point for this skill's swords to land on an enemy at (x, y) reaches.

    (his bearing, the turn off it that puts one sword through him, the degrees either side of that turn the
    sword still lands, the degrees of those a misread distance may cost); None where no shot was measured.
    The purple sword lands about bearing + turn, the red one about bearing - turn.
    """
    d = math.hypot(x, y)
    if d <= FACE:  # both swords, straight at him
        return math.degrees(math.atan2(y, x)), 0.0, face_room(d), 0.0
    off = pass_deg(skill, d)
    if off is None:
        return None
    lo, hi = PASS[skill][0][0], PASS[skill][-1][0]
    steep = abs(pass_deg(skill, min(d + 0.01, hi)) - pass_deg(skill, max(d - 0.01, lo))) / 0.02
    return math.degrees(math.atan2(y, x)), off, half_deg(skill, d), steep * D_ERR


def solve_many(foes: list[tuple[float, float]], only: str | None = None, turn: int = 1, step: float = 0.5) -> list[Shot]:
    """The casts worth making at several enemies, the best first. `foes` are (x, y) in reaches, the one that
    matters most first.

    What counts, in this order: both swords on the first enemy (he stands where a skill's swords meet); else
    one sword on him; then, without giving that up, as many of the others as the swords' arcs can take in on
    their way (a sword hurts everyone its arc passes through), then the swords on those, then the room for
    error. A sword is only counted on an enemy when the aim is `GUARD` degrees inside the turns that landed
    it on the dummy. Each skill gives at most one shot; a skill that cannot reach the first enemy gives none
    (the caller then puts another enemy first). `turn` says which sword to use (+1 purple, -1 red) when
    nothing else decides it.
    """
    out = []
    for skill in PASS:
        if only and skill != only:
            continue
        first = reach(skill, *foes[0]) if foes else None
        if first is None:
            continue
        seen = [first] + [reach(skill, x, y) for x, y in foes[1:]]
        near = [math.hypot(x, y) <= BOTH_END[skill] for x, y in foes]  # both swords land on him only this near
        phi, off, half, _ = first
        best = None
        span = off + half
        for k in range(int(round(-span / step)), int(round(span / step)) + 1):
            deg = phi + k * step
            hits, room = [], 99.0
            for r, both in zip(seen, near):
                got = ""
                if r is not None:
                    by = {}
                    for name, centre in (("purple", r[0] + r[1]), ("red", r[0] - r[1])):
                        inside = r[2] - abs((deg - centre + 180.0) % 360.0 - 180.0)
                        if inside >= GUARD:
                            by[name] = inside - r[3]
                    if by:
                        got = "both" if len(by) == 2 and both else next(iter(by))
                        room = min(room, *by.values())
                hits.append(got)
            if not hits[0]:
                continue
            shot = Shot(skill, deg, "cross" if hits[0] == "both" else "arc", round(k * step, 1), round(room, 1), hits)
            # ties go to the sword asked for, then to the aim nearest the middle of what it needs
            key = (*shot.worth, room, turn * k * step if shot.kind == "arc" else 0.0)
            if best is None or key > best[0]:
                best = (key, shot)
        if best is not None:
            out.append(best[1])
    return sorted(out, key=lambda o: (*o.worth, o.room), reverse=True)


def wave_ways(foes: list[tuple[float, float]], only: str | None = None, step: float = 1.0, guard: float = 2.0) -> list[Shot]:
    """Every direction in which a skill's swords reach somebody of a crowd, and what it lands on whom."""
    out = []
    for skill in PASS:
        if only and skill != only:
            continue
        seen = [reach(skill, x, y) for x, y in foes]
        who = [i for i, r in enumerate(seen) if r is not None]
        if not who:
            continue
        phi, off, half, err = (np.array([seen[i][k] for i in who]) for k in range(4))
        near = np.array([math.hypot(*foes[i]) <= BOTH_END[skill] for i in who])  # beyond it the swords have passed each other
        degs = -180.0 + step * np.arange(int(round(360.0 / step)))
        purple, red = (half - np.abs((degs[:, None] - phi - sign * off + 180.0) % 360.0 - 180.0) for sign in (1.0, -1.0))  # how far inside its turns each sword is
        p, r = purple >= guard, red >= guard
        r, p = r & ~(p & r & ~near & (purple >= red)), p & ~(p & r & ~near & (purple < red))  # one of the two lands out there: count one
        room = np.minimum(np.where(p, purple - err, 99.0), np.where(r, red - err, 99.0)).min(axis=1)
        for k in np.flatnonzero((p | r).any(axis=1)):
            hits = [""] * len(foes)
            for n, i in enumerate(who):
                hits[i] = "both" if p[k, n] and r[k, n] else "purple" if p[k, n] else "red" if r[k, n] else ""
            out.append(Shot(skill, float(degs[k]), "wave", 0.0, round(float(room[k]), 1), hits))
    return out


SWORDS = {"": 0, "purple": 1, "red": 1, "both": 2}
AHEAD = 3  # casts the wave is worked out ahead for


def casts_until_gone(first: np.ndarray, then: np.ndarray, need: np.ndarray) -> np.ndarray:
    """For each way to cast (a row of `first`: the swords it lands on each minion), how many casts it takes in all until
    every minion has had the swords it `need`s to die: that way first, then the best of `then`. Exact up to `AHEAD`
    casts, beyond them the least it can be."""
    out = []
    for left in np.maximum(need - first, 0):
        casts, may = 1, left[None]  # what may be left after so many casts, one row for each way they may have gone
        while may.any(axis=1).all() and casts < AHEAD:
            may = np.maximum(may[:, None] - then[None], 0).reshape(-1, len(need))
            casts += 1
        if may.any(axis=1).all():
            casts += int(np.ceil(may.max(axis=1) / 2.0).min())
        out.append(casts)
    return np.array(out)


def _outdone(takes: np.ndarray) -> np.ndarray:
    """Which of these distinct rows are nowhere more than another row and somewhere less: casts that are never the one to make."""
    return (takes[None] >= takes[:, None]).all(axis=2).sum(axis=1) > 1


def solve_wave(foes: list[tuple[float, float]], only: str | None = None, step: float = 1.0, guard: float = 2.0, need: list[int] | None = None) -> list[Shot]:
    """The casts that do the most to a crowd (a minion wave), the best first: one a skill.

    `need`: how many swords each of them still takes until it is dead. The user's goal (2026-12-22): "用越少技能清空越好",
    so the wave is worked out ahead (`casts_until_gone`) and the best cast is the one after which the fewest more are
    needed; of those the one whose swords are wasted least on minions that die without them. So a minion with little
    health left gets a sword's side, not the cross, and a siege cart that needs six swords the cross every time.

    With no `need` every sword counts alike: a direction is worth the swords it lands, two for each minion in the cross
    (both arcs pass him, and he is no further than `BOTH_END`, beyond which one sword alone lands), one for each on an
    arc. Equal in that, either way, the user's rule decides (2026-12-21 and 22: "cross叉应该是更多小兵汇聚的点 然后边是个别
    分开小兵的点"): the cross on a clump comes before the cross on a loner with the clump on the sides; with no clump to
    cross, the one that reaches more of them; then the room for error. `Shot.wave_worth` is that order.

    Every direction is tried: none of them matters more than another, so not only the directions about a first enemy, as
    `solve_many` does. `guard` is smaller than a hero's: a minion missed costs little.
    """
    ways = wave_ways(foes, only, step, guard)
    out = []
    if need is not None and ways:
        takes = np.array([[SWORDS[h] for h in w.hits] for w in ways], np.int8)
        owed = np.where((takes > 0).any(axis=0), np.maximum(1, np.asarray(need, int)), 0).astype(np.int8)  # whom no sword reaches from here is left out
        takes = np.minimum(takes, owed)
        then = np.unique(takes, axis=0)
        then = then[~_outdone(then)]
    for skill in PASS:
        mine = [i for i, w in enumerate(ways) if w.skill == skill]
        if not mine:
            continue
        if need is not None:
            rows, which = np.unique(takes[mine], axis=0, return_inverse=True)
            good = np.flatnonzero(~_outdone(rows))
            casts = dict(zip(good.tolist(), casts_until_gone(rows[good], then, owed).tolist()))
            for i, k in zip(mine, which.ravel().tolist()):
                ways[i].casts, ways[i].use = casts.get(k, 0), float(rows[k].sum())
            mine = [i for i in mine if ways[i].casts]
        out.append(max((ways[i] for i in mine), key=lambda o: (*o.wave_worth, o.room)))
    return sorted(out, key=lambda o: (*o.wave_worth, o.room), reverse=True)


def wave_gold(shots: list[Shot], seen: int) -> bool:
    """Whether the wave button is gold: from where the hero stands, the best cast puts the cross on a clump.

    That is both swords on two or more minions -- or on the one minion there is, when only one is in sight.
    The swords meet at one distance a skill (`cross_band`), so which way the finger goes cannot bring the
    cross to a clump that stands nearer or further: only the player's own step can, and this is what tells
    him he stands right. As with Kill's gold, whether the skill has a charge is not asked: the game's own
    button shows that. `shots` is `solve_wave`'s answer, `seen` the minions read in the picture.
    """
    return bool(shots) and (shots[0].both >= 2 or (shots[0].both == 1 and seen == 1))


def cross_band(skill: str) -> tuple[float, float] | None:
    """The distances (reaches) at which the finger straight at an enemy lands both of this skill's swords on him."""
    lo, hi = PASS[skill][0][0], min(PASS[skill][-1][0], BOTH_END[skill])
    ds = [d for d in np.minimum(np.arange(lo, hi + 0.005, 0.005), hi) if pass_deg(skill, float(d)) <= half_deg(skill, float(d)) - GUARD]
    return (round(float(ds[0]), 2), round(float(ds[-1]), 2)) if ds else None


def to_cross(d: float, only: str | None = None) -> tuple[str, float] | None:
    """How far to walk for both swords: (skill, reaches to move -- minus nearer, plus further), the least walk first; None if he is there already.

    (Both land on an enemy on top of the hero too, `FACE`; nobody is told to walk there.)"""
    if d <= FACE:
        return None
    best = None
    for skill in PASS:
        band = cross_band(skill)
        if band is None or (only and skill != only):
            continue
        if band[0] <= d <= band[1]:
            return None
        move = band[0] - d if d < band[0] else band[1] - d
        if best is None or abs(move) < abs(best[1]):
            best = (skill, round(move, 2))
    return best


REACH_PAD = 144.0  # px of a 1920 px wide picture kept clear beyond the swords' reach: 2 cm of the Tab S8+'s glass (2800 px wide, 266 px an inch), the player's own margin


def reach_window(origin: tuple[float, float], shape: tuple, pad: float = REACH_PAD) -> tuple[int, int, int, int]:
    """The part of a picture (x0, y0, x1, y1) in which whatever a sword can reach shows its bar, and `pad` more.

    The swords end at skill 3's far end (`PASS`); on the screen that is an oval about the point under the
    hero's feet (`origin`), wider than tall and reaching further down than up (`Ground`). An enemy's bar lies
    above the point he stands on and to both sides of it (a post's: 114 px each side and 100 px up, beside a
    206 px hero bar), so the window is that much larger, and `pad` larger again. What lies outside cannot be
    hit and is not read: the colour readers then scan two thirds of the picture. The player's idea, with his
    margin ("range + maybe 2 centimeter just in case", 2026-12-21).
    """
    fh, fw = int(shape[0]), int(shape[1])
    k = fw / 1920.0
    far = PASS["3"][-1][0]
    xs, ys = zip(*(GROUND.to_screen(far * np.cos(a), far * np.sin(a), origin, fw) for a in np.radians(np.arange(0.0, 360.0, 5.0))))
    side, up, down = 138.0 * k + pad * k, 120.0 * k + pad * k, 20.0 * k + pad * k
    x0, x1 = int(np.floor(min(xs) - side)), int(np.ceil(max(xs) + side))
    y0, y1 = int(np.floor(min(ys) - up)), int(np.ceil(max(ys) + down))
    return max(0, x0), max(0, y0), min(fw, x1), min(fh, y1)


def _part(frame: np.ndarray, window: tuple | None) -> tuple[np.ndarray, int, int]:
    """The picture's part inside a window, and where its corner is in the whole (0, 0 with no window)."""
    if window is None:
        return frame, 0, 0
    x0, y0, x1, y1 = (int(v) for v in window)
    x0, y0 = max(0, x0), max(0, y0)
    return frame[y0 : max(y0, y1), x0 : max(x0, x1)], x0, y0


def _hued(hsv: np.ndarray, hues: tuple, s_min: int, v_min: int) -> np.ndarray:
    """Where a picture (HSV) has one of these hues (each a first and a last, both counted) at this saturation
    and brightness or more: 1 there, 0 elsewhere. One pass of OpenCV's for each range of hue -- the same
    answer as comparing the three channels one by one, in a third of the time on a whole picture."""
    out = None
    for lo, hi in hues:
        m = cv2.inRange(hsv, (lo, s_min, v_min), (hi, 255, 255))
        out = m if out is None else cv2.bitwise_or(out, m)
    return cv2.threshold(out, 0, 1, cv2.THRESH_BINARY)[1]


# The red of a post's bar is as full as a hero's, a tower's is paler: on 1302 bars that pass for a post's by their
# shape in 6380 stored pictures, 1292 had a median saturation of 190 to 204, and 10, each of them a tower's 13 px
# bar, 165 to 172 (2026-12-22, after the Kill button had an enemy tower for a target).
TOWER_SAT = 182.0


def post_bars(frame: np.ndarray, bar_w: float, pads: list[tuple[float, float, float]] | tuple = (), window: tuple | None = None) -> list[tuple[float, float, float, float]]:
    """The health bars of the training camp's wooden-post dummies in a picture, as (x0, y0, x1, y1), whole.

    The trained detector finds heroes by their bars' level badge and ticks; the camp's post dummies (the ones
    that follow the player about) carry a plain red bar it leaves alone. Read off the tablet: that bar is
    1.10 of a hero's bar wide and 0.068 of it tall (228 x 14 px beside a 206 px hero bar), red from its left
    end for the health that is left and pure black from there to its right end (a hero's lost health is dark
    grey, with ticks). A tower's has the same frame, the same width and nearly the same height (10 to 13 px, by how
    far off it stands: 13 passes), but its red is paler: `TOWER_SAT`. The gold statue's (the one with a shield
    beside its bar) is 12 px and as pale, a jungle monster's half as wide. `bar_w` is the width of the player's own
    bar in this picture, which sets the scale. A bar with less red left than a fortieth of its width is not
    returned, nor one partly under something else -- unless that something is one of the tablet's own floating
    buttons (`pads`: discs (x, y, r) in this picture's px, painted on the very screen that is read here). A
    button over a bar's end leaves the other end in sight, and the bar is as long as every post's: it is
    returned whole, measured from the end that shows. (2026-12-21: the user's 反打 button lay over the right
    half of the puppet's bar and every press answered that no enemy was seen.) `window` (x0, y0, x1, y1)
    reads that part of the picture only (`reach_window`); the answer is in the whole picture's px all the same.
    """
    frame, ox, oy = _part(frame, window)
    pads = [(cx - ox, cy - oy, r) for cx, cy, r in pads]
    if frame.size == 0:
        return []
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2]
    seen = _hued(hsv, ((0, 6), (174, 180)), 151, 171)  # red, vivid and bright
    red, hide = seen, np.zeros(seen.shape, np.uint8)
    if pads:  # a button's own red edge must not run into a bar's red: what lies under a button is not looked at
        for cx, cy, r in pads:
            cv2.circle(hide, (int(round(cx)), int(round(cy))), int(round(r + 0.03 * bar_w)), 1, -1)
        red = seen & (1 - hide)
    runs = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((1, max(5, int(0.03 * bar_w) | 1)), np.uint8))  # odd, or the runs shift a pixel
    n, _, stats, _ = cv2.connectedComponentsWithStats(runs, 8)
    lo, hi, usual = 1.06 * bar_w, 1.15 * bar_w, 1.107 * bar_w
    fw = frame.shape[1]
    whole, mended = [], []
    for i in range(1, n):
        x, y, w, hh, area = (int(t) for t in stats[i])
        if not 0.063 * bar_w <= hh <= 0.085 * bar_w or w > hi or area < 0.9 * w * hh:
            continue
        if np.median(hsv[y + 2 : y + hh - 2, x + 2 : x + w - 2, 1]) < TOWER_SAT:
            continue  # a tower's
        if w >= lo:
            whole.append((float(x), float(y), float(x + w), float(y + hh)))
            continue
        # hurt: the red stops short and the rest of the bar is black
        rest = v[y + 2 : y + hh - 2, x + w : x + int(hi) + 4]
        dark = rest.mean(axis=0) < 25 if rest.size else np.zeros(0, bool)
        start = next((k for k in range(min(4, len(dark))) if dark[k]), None)  # a column or two of blend at the seam
        end = 0
        if start is not None:
            end = start
            while end < len(dark) and dark[end]:
                end += 1
            if lo <= w + end <= hi:
                whole.append((float(x), float(y), float(x + w + end), float(y + hh)))
                continue
        if not pads or w + end < 0.15 * bar_w:
            continue
        # What shows of it stops at a button? Then the bar runs on under the button for its usual length --
        # and wherever that stretch comes out from under the button again, it must look like a bar there.
        mid, x1 = y + hh // 2, x + w + end

        def under(c: int) -> bool:
            return 0 <= c < fw and bool(hide[mid, c])

        def like_a_bar(c0: int, c1: int) -> bool:
            cols = [c for c in range(max(0, c0), min(fw, c1)) if not hide[mid, c]]
            return all(seen[y + 2 : y + hh - 2, c].mean() > 0.6 or v[y + 2 : y + hh - 2, c].mean() < 25 for c in cols)

        if under(x1 + 1) and like_a_bar(x1, int(x + usual)):  # its right end is hidden: the left end is its own
            mended.append((float(x), float(y), float(x + usual), float(y + hh)))
        elif under(x - 2) and like_a_bar(int(x1 - usual), x):  # its left end is hidden: the right end is its own
            mended.append((float(x1 - usual), float(y), float(x1), float(y + hh)))
    out = list(whole)
    for bar in mended:  # a button over a bar's middle leaves two ends that both mend to the same bar: once
        cx, cy = (bar[0] + bar[2]) / 2.0, (bar[1] + bar[3]) / 2.0
        if not any(abs((o[0] + o[2]) / 2.0 - cx) < 0.3 * bar_w and abs((o[1] + o[3]) / 2.0 - cy) < 0.06 * bar_w for o in out):
            out.append(bar)
    return [(a + ox, b + oy, c + ox, d + oy) for a, b, c, d in out] if (ox or oy) else out


# The ring under the locked target's feet. Whoever the game has locked -- a hero, a post, a minion, a monster -- has
# a thin orange ellipse on the ground about the point he stands on, and it is drawn whatever lies over his bar: an
# enemy right beside the hero has his bar under the player's own, no reader of bars finds him, and the ring still says
# where he is, to a pixel. On the hero's own row it is 53 px wide and 36 high (its middle line: `a` and `b`, half of
# each), 3 px thick, a little smaller farther up the picture. Read off the camp on 2026-12-22; on 1500 stored pictures
# every ring found near the hero was one (under monsters, posts, minions, heroes), and beside an enemy whose bar shows
# it lay 0.7 +- 5 px across and -0.8 +- 5 px down from where the bar puts him.
RING = {"a": 25.0, "b": 17.2, "thick": 3.0, "low": (7, 105, 140), "high": (21, 255, 255)}
RING_MIN = 0.52  # the share of the ellipse that is orange, less 1.5 times the share of its surroundings that is: under a hero 0.82 to 0.87, half hidden by a monster 0.45 and up; the corner of a locked bar's own orange glow gets to 0.50
RING_WEAK = 0.42  # from here to RING_MIN it may be half a ring or no ring: something else has to say that a hero stands there (his bar, or its outline)
RING_NEAR = 0.6  # reaches: how far about the hero it is looked for
RING_BY = 14.0  # px about the place his bar gives, when that is known, and what of the ring must show there
RING_PART = 0.28


@lru_cache(maxsize=16)
def _ring_mask(s: float) -> np.ndarray:
    """What a ring drawn at scale `s` looks like, as weights: its line adds up to 1, and orange anywhere else about it
    costs 1.5 times its share."""
    a, b, half = RING["a"] * s, RING["b"] * s, RING["thick"] * max(s, 0.6) / 2.0
    h, w = int(np.ceil(b + 5 * s)), int(np.ceil(a + 5 * s))
    y, x = np.mgrid[-h : h + 1, -w : w + 1].astype(np.float32)
    r = np.hypot(x / a, y / b)
    off = np.abs(r - 1.0) * np.hypot(x, y) / np.maximum(r, 1e-6)  # px from the ellipse, along the ray through its middle
    on, clear = (off <= half + 0.3).astype(np.float32), (off > half + 2.0).astype(np.float32)
    return on / on.sum() - 1.5 * clear / clear.sum()


def lock_ring(frame: np.ndarray, origin: tuple[float, float], near: float = RING_NEAR, at: tuple[float, float] | None = None, least: float | None = None) -> tuple[float, float, float] | None:
    """The ground point of the target the game has locked, by the ring under his feet, if he stands within `near`
    reaches of the hero (`origin`: the hero's own ground point): (x, y, how sure, 0 to 1), or None. About 2 ms:
    looked for at half the size, then placed to a pixel at the full one.

    `at`: where his bar puts him. The ring is then looked for within `RING_BY` px of there only, and a part of it will
    do (`RING_PART`): behind the hero, half of it lies under his own figure."""
    k = frame.shape[1] / GROUND.width
    m = (RING["a"] + 6.0) * k
    if at is None:
        top, low = GROUND.to_screen(0.0, -near, origin, frame.shape[1]), GROUND.to_screen(0.0, near, origin, frame.shape[1])
        side = GROUND.to_screen(near, near, origin, frame.shape[1])[0] - origin[0]
        x0, y0, x1, y1 = origin[0] - side - m, top[1] - m, origin[0] + side + m, low[1] + m
    else:
        x0, y0, x1, y1 = at[0] - RING_BY * k - m, at[1] - RING_BY * k - m, at[0] + RING_BY * k + m, at[1] + RING_BY * k + m
    x0, y0, x1, y1 = int(max(0, x0)), int(max(0, y0)), int(min(frame.shape[1], x1)), int(min(frame.shape[0], y1))
    if x1 - x0 < 2 * m or y1 - y0 < 2 * m:
        return None
    seen = cv2.inRange(cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV), RING["low"], RING["high"])
    if cv2.countNonZero(seen) < (100 if at is None else 50) * k * k:  # a whole ring has some 300
        return None
    thick = cv2.dilate(seen, np.ones((3, 3), np.uint8)).astype(np.float32) / 255.0  # a pixel's grace either side of the line
    if at is None:
        # the best three places at half the size: the corner of a locked bar's glow can look the better one there
        small = cv2.resize(thick, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        fit = np.max([cv2.filter2D(small, -1, _ring_mask(round(s * k / 2.0, 4)), borderType=cv2.BORDER_CONSTANT) for s in (0.88, 0.96, 1.04)], axis=0)
        tops, clear = [], int(round(12 * k))
        for _ in range(3):
            _, _, _, (cx, cy) = cv2.minMaxLoc(fit)
            tops.append((2 * cx, 2 * cy))
            fit[max(0, cy - clear) : cy + clear + 1, max(0, cx - clear) : cx + clear + 1] = -9.0
        play, least = 4, RING_MIN if least is None else least
    else:
        tops, play, least = [(int(round(at[0] - x0)), int(round(at[1] - y0)))], int(RING_BY * k), RING_PART if least is None else least
    best = None
    for s in (0.88, 0.92, 0.96, 1.0, 1.04):
        mask = _ring_mask(round(s * k, 4))
        h, w = mask.shape[0] // 2 + play, mask.shape[1] // 2 + play
        wide = cv2.copyMakeBorder(thick, h, h, w, w, cv2.BORDER_CONSTANT)
        for cx, cy in tops:
            part = wide[cy : cy + 2 * h + 1, cx : cx + 2 * w + 1]
            if part.shape[0] < mask.shape[0] or part.shape[1] < mask.shape[1]:
                continue
            _, score, _, top = cv2.minMaxLoc(cv2.matchTemplate(part, mask, cv2.TM_CCORR))
            if best is None or score > best[2]:
                best = (float(x0 + cx + top[0] - play), float(y0 + cy + top[1] - play), float(score))
    return best if best is not None and best[2] >= least else None


# The tablet's gold aura: when both swords would land (`BOTH_END`) the app paints a gold crescent either side
# of the hero, on the very screen these readers read. Device px (a 2800 px wide screen), about the middle of
# the hero's body, which is `up` above the point under his feet: each crescent lies between `near` and `far`
# to the side and `half` above and below, glow included. The level badge at the left end of the hero's own
# bar reaches 217 px to the side, so `near` stays outside it.
AURA = {"up": 85.0, "near": 225.0, "far": 325.0, "half": 175.0}


def aura_sides(me: tuple[float, float], keep: list[tuple[float, float, float, float]], k: float, margin: float = 0.0) -> str:
    """Which of the aura's crescents may be painted without covering something that is read: "lr", "l", "r" or "".

    A crescent over an enemy's health bar cuts the bar in two and the enemy is no longer found; over his body
    it changes what the mark judge counts. `me` is the point under the hero's feet and `keep` the boxes to
    stay off (enemy bars, their bodies, minion bars), all in picture px; `k` is picture px per device px;
    `margin` (picture px) is kept clear around each box -- more while the hero walks, since the answer is
    painted a moment later.
    """
    cx, cy = me[0], me[1] - AURA["up"] * k
    out = ""
    for name, side in (("l", -1.0), ("r", 1.0)):
        xa, xb = cx + side * AURA["near"] * k, cx + side * AURA["far"] * k
        x0, x1, y0, y1 = min(xa, xb) - margin, max(xa, xb) + margin, cy - AURA["half"] * k - margin, cy + AURA["half"] * k + margin
        if not any(b[0] < x1 and b[2] > x0 and b[1] < y1 and b[3] > y0 for b in keep):
            out += name
    return out


def post_left(frame: np.ndarray, bar: tuple[float, float, float, float]) -> float:
    """The share of a post dummy's health that is left: how much of its bar (`post_bars`) is red, from the left."""
    x0, y0, x1, y1 = (int(round(v)) for v in bar[:4])
    cut = frame[y0 + 2 : max(y0 + 3, y1 - 2), max(0, x0) : x1]
    if cut.size == 0:
        return 0.0
    hsv = cv2.cvtColor(cut, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = (((h <= 6) | (h >= 174)) & (s > 150) & (v > 170)).mean(axis=0) > 0.5
    return round(float(red.sum()) / max(1, len(red)), 3)


def health_verdict(before: np.ndarray, after: np.ndarray, bar: tuple[float, float, float, float], burst: bool) -> str:
    """What a post dummy's own bar says a cast did, where the swords' mark cannot: "hurt", "killed", "moved" or "".

    A dummy that is not kept invincible loses health when a sword lands, and dies of it: then it carries
    no mark at the end of the watch, and a judge that reads only the mark calls the cast that killed it a
    miss (seen 2026-12-21: the one "miss" of 23 far shots was the cast that emptied the puppet's bar).
    `before` is the picture the cast was aimed in, `after` the last one of the watch, `bar` his bar in the
    first. "hurt": his bar stands where it stood and has less red in it. "killed": no post's bar is anywhere
    near where his was, and the swords were seen to arrive on him (`burst`). "moved": a post's bar is found
    a little way off -- the player walked and the picture went with him, so the place watched for the mark
    was no longer the dummy, and neither a mark nor the lack of one says anything. "": nothing to add.
    """
    bw = float(bar[2] - bar[0])
    was = post_left(before, bar)
    if was < 0.03:
        return ""
    now = post_bars(after, bw / 1.10)
    same = [b for b in now if abs(b[0] - bar[0]) <= 5 and abs(b[1] - bar[1]) <= 5]
    if same:
        return "hurt" if was - post_left(after, same[0]) >= 0.02 else ""
    if any(abs(b[0] - bar[0]) <= 1.5 * bw and abs(b[1] - bar[1]) <= 1.5 * bw for b in now):
        return "moved"
    return "killed" if burst else ""


MINION_W = (0.364, 0.480)  # a lane minion's bar and a siege cart's, in the player's own bar widths (75 and 99 px beside 206)


def on_monster_bar(frame: np.ndarray, bar: tuple, bar_w: float) -> bool:
    """Whether what `minion_bars` took for a minion's bar is a piece of a jungle monster's: a teammate's name, damage
    figures or another bar lie across it, and the red up to there is as long as a minion's."""
    window = (bar[0] - 0.95 * bar_w, bar[1] - 0.25 * bar_w, bar[2] + 0.95 * bar_w, bar[3] + 0.22 * bar_w)
    return any(m[0] - 0.04 * bar_w <= bar[0] <= m[2] and abs(m[1] - bar[1]) <= 0.06 * bar_w for m in monster_bars(frame, bar_w, window=window))


def over_monster(bar: tuple, box: tuple[float, float, float, float], bar_w: float) -> bool:
    """Whether a bar hangs where a monster's own would: about the middle of its body's box, or a little above."""
    x0, y0, x1, y1 = box
    return x0 - 0.45 * bar_w <= (bar[0] + bar[2]) / 2.0 <= x1 + 0.45 * bar_w and y0 - 0.55 * bar_w <= bar[1] <= y0 + 0.75 * (y1 - y0)


def minion_bars(frame: np.ndarray, bar_w: float, window: tuple | None = None, own: bool = False) -> list[tuple[float, float, float, float, float]]:
    """The health bars of enemy lane minions in a picture, as (x0, y0, x1, y1, share of health left).

    Read off the tablet in the training camp with its minion waves on: an enemy minion's bar is a small
    block, pink-red from the left for the health that is left (paler than a hero's or a post's red) and
    black to its right end, 8 px tall beside a 206 px hero bar; a foot minion's is 75 px wide, a siege
    cart's 99 (the dragon's lane minions carry the same bar). Friendly ones are green (`own`: those). Minions crowd, and
    their bars lie over one another and under the game's own buttons: a bar cut short on its right is still
    taken when black follows its red, and is given the width of the kind it is nearest (so its middle may be
    a dozen px off); a red block with no black after it is only taken at a whole bar's width.
    """
    frame, ox, oy = _part(frame, window)  # `window`: that part of the picture only (`reach_window`); the answer is in the whole picture's px
    if frame.size == 0:
        return []
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2]
    pink = _hued(hsv, ((38, 80),) if own else ((168, 180), (0, 5)), 90, 110 if own else 140)
    runs = cv2.morphologyEx(pink, cv2.MORPH_OPEN, np.ones((1, 5), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(runs, 8)
    small, big = (m * bar_w for m in MINION_W)
    tol = 0.03 * bar_w
    out = []
    for i in range(1, n):
        x, y, w, hh, area = (int(t) for t in stats[i])
        if not 0.024 * bar_w <= hh <= 0.05 * bar_w or w < 6 or w > big + tol or area < 0.8 * w * hh:
            continue
        rest = v[y + 1 : y + hh - 1, x + w : x + int(big + tol) + 4]
        dark = rest.mean(axis=0) < 50 if rest.size else np.zeros(0, bool)
        k = 0
        while k < len(dark) and (dark[k] or k < 2):  # a column or two of blend at the seam
            k += 1
        black = k if k > 2 else 0
        total = w + black
        if not any(abs(total - m) <= tol for m in (small, big)) and (black < 4 or total < 0.2 * bar_w):
            continue
        if y == 0 and oy > 0 or _underlined(hsv, x, y + hh, w, bar_w) or _long_bar(v, x, y, w, hh, bar_w):
            continue  # cut by the window's edge (a tower's), or a jungle monster's: longer than any minion's, or with a line under it
        # A bar may be cut by a tick: a minion's near its left end, a big monster's every fifth of it. The red before
        # the tick belongs to the bar, which then begins there -- and is no minion's if that makes it too long.
        before = pink[y + 1 : y + hh - 1, max(0, x - int(0.2 * bar_w)) : x].mean(axis=0)[::-1] > 0.6
        gap = int(np.argmax(before[:5])) if before[:5].any() else -1
        ahead = 0
        if gap >= 0:
            ahead = gap + (int(np.argmin(before[gap:])) if not before[gap:].all() else len(before) - gap)
        if total + ahead > 0.68 * bar_w:
            continue
        if ahead <= 0.07 * bar_w:  # more than that is another minion's bar, under this one
            x, w, total = x - ahead, w + ahead, total + ahead
        width = small if total <= small + tol else big
        out.append((float(x + ox), float(y + oy), float(x + ox + width), float(y + oy + hh), round(min(1.0, w / width), 3)))
    return out


def spent_bar(frame: np.ndarray, ground: tuple[float, float], bar_w: float, cart: bool = False) -> tuple | None:
    """The bar of a minion that stands here and has next to no health left, or None: all black, or with a few px of red
    that `minion_bars` does not take for a bar. Without this look it would be a minion with no bar, which is one with
    all its health. A bar is a dark strip as long as a minion's with the lit ground above and below it."""
    k, w = bar_w / 206.0, int(round(MINION_W[1 if cart else 0] * bar_w))
    h, slack = max(4, int(round(8 * k))), int(round(9 * k))
    x0, y1 = int(round(ground[0] - w / 2.0)), int(round(ground[1] - 0.19 * bar_w))
    top, left = y1 - h - slack - 5, x0 - slack
    if top < 0 or left < 0 or y1 + slack + 5 > frame.shape[0] or left + w + 2 * slack > frame.shape[1]:
        return None
    v = frame[top : y1 + slack + 5, left : left + w + 2 * slack].max(axis=2).astype(np.float32)
    dark = cv2.boxFilter((v < 46).astype(np.float32), -1, (w - 12, h - 2), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    lit = cv2.boxFilter(v, -1, (w - 12, 2), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    best = None
    for y in range(5, 5 + 2 * slack + 1):
        for x in range(0, 2 * slack + 1):
            if y + h + 5 > v.shape[0] or x + w > v.shape[1] or dark[y + 1, x + 9] < 0.9:
                continue
            if min(lit[y - 4, x + 9], lit[y + h + 2, x + 9]) >= 62 and (best is None or dark[y + 1, x + 9] > best[0]):
                best = (float(dark[y + 1, x + 9]), x + left, y + top)
    return None if best is None else (float(best[1]), float(best[2]), float(best[1] + w), float(best[2] + h), 0.04)


def _grey(hsv: np.ndarray) -> np.ndarray:
    """The light grey line under a jungle monster's health."""
    return (hsv[..., 1] < 75) & (hsv[..., 2] >= 118) & (hsv[..., 2] <= 175)


def _underlined(hsv: np.ndarray, x: int, foot: int, w: int, bar_w: float) -> bool:
    """Whether a light grey line runs under a red bar (its lower edge at `foot`), black above it and black
    below, as under a jungle monster's health. Under a minion's there is one black edge and then the ground,
    which may well be light grey itself (the lanes' paving): the black below the line is what tells them apart."""
    k = bar_w / 206.0
    under = hsv[max(0, foot - 1) : foot + round(11 * k), x : x + w]
    if under.shape[0] < round(8 * k):
        return False
    grey, dark = _grey(under), under[..., 2] < 78
    rows = np.arange(under.shape[0])[:, None]
    many = grey.sum(axis=0)
    first = np.where(many > 0, grey.argmax(axis=0), 0)
    last = np.where(many > 0, under.shape[0] - 1 - grey[::-1].argmax(axis=0), 0)
    line = (many >= max(2, round(3 * k))) & (last - first < round(6 * k)) & (first <= round(5 * k))
    above = (dark & (rows < first)).any(axis=0)
    below = (dark & (rows > last) & (rows <= last + round(3 * k))).any(axis=0)
    return bool((line & above & below).mean() >= 0.6)


# A jungle monster that has been hurt carries a bar (an unhurt one has none, `mainview.jungle` finds it by its
# looks): red from the left for the health that is left, black after it, and right under both a light grey line
# the whole width of the bar, in a black frame, the health in figures above. How wide, in the player's own bar
# widths: the small camps' 149.5 px and the buffs' 188.5 beside 206. How far under the red's upper edge the
# monster stands, in the same measure: the middle of the ring the game draws round a locked target's feet.
MONSTER_W = {"camp": 149.5 / 206.0, "buff": 188.5 / 206.0}
# Measured on 165 pictures of monsters being fought (2026-12-21): never more than 1 px off, wherever on the screen.
MONSTER_DROP = {"camp": 80.0 / 206.0, "buff": 99.5 / 206.0, "parrot": 47.0 / 206.0}


def _long_bar(v: np.ndarray, x: int, y: int, w: int, h: int, bar_w: float) -> str:
    """Whether a red block (its brightness `v`) begins a jungle monster's bar: "camp", "buff" or "".

    By the whole length of the bar, red and black together (white letters may lie over the black: the player's
    name), and by the white figures of its health over it. The length alone does not do: the dark disc of a hero's
    level right behind a minion's bar makes that as long, and so does a button over a tower's.
    """
    rows = slice(y + 2, max(y + 3, y + h - 2))
    for kind, share in MONSTER_W.items():
        whole = int(round(share * bar_w))
        if w > whole + 4:
            continue
        rest, after = v[rows, x + w + 2 : x + whole - 1], v[rows, x + whole + 4 : x + whole + 10]
        if after.shape[1] < 6 or (after.mean(axis=0) < 75).mean() > 0.4:
            continue
        over = v[max(0, y - round(0.11 * bar_w)) : max(1, y - round(0.02 * bar_w)), x + int(0.3 * whole) : x + int(0.7 * whole)]
        if over.size == 0 or not 0.04 <= float((over > 205).mean()) <= 0.6:
            continue
        if rest.shape[1] < 4 or ((rest.min(axis=0) < 60).mean() >= 0.9 and (rest.mean(axis=0) < 75).mean() >= 0.4):
            return kind
    return ""


def monster_bars(frame: np.ndarray, bar_w: float, window: tuple | None = None) -> list[tuple[float, float, float, float, float, str]]:
    """The health bars of hurt jungle monsters, as (x0, y0, x1, y1, share of health left, "camp" or "buff").

    Found by the grey line, which is as long as the bar however little health is left; and by the red and black
    of the bar itself, which are as long as it too, where the line is hidden under the player's own bar or is
    not grey: it is the monster's patience, and turns dark red when the monster has lost it and goes home. The
    player's own bar and name are drawn over a monster's that stands beside him, and a bar whose beginning they
    cover is not found: that near the basic attack needs no aim. The river's bosses carry another bar and are not
    looked for here.
    """
    part, ox, oy = _part(frame, window)
    if part.size == 0:
        return []
    hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2]
    runs = cv2.morphologyEx(_grey(hsv).astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, int(0.62 * bar_w)), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(runs, 8)
    red = _hued(hsv, ((168, 180), (0, 8)), 110, 130)
    out = []
    for i in range(1, n):
        x, y, w, h, _ = (int(t) for t in stats[i])
        kind = next((k for k, m in MONSTER_W.items() if abs(w - m * bar_w) <= 0.03 * bar_w), None)
        if kind is None or not 3 <= h <= 0.05 * bar_w:
            continue
        gap = v[max(0, y - 3) : y, x + 4 : x + w - 4]  # black between the red and the line
        if gap.size == 0 or float(np.median(gap.min(axis=0))) > 75:
            continue
        top = max(0, y - int(0.07 * bar_w))
        band = slice(top, max(top + 1, y - int(0.02 * bar_w)))
        reds, black = red[band, x : x + w].mean(axis=0) > 0.5, v[band, x : x + w].mean(axis=0) < 70
        left = int(np.flatnonzero(reds)[-1]) + 1 if reds.any() else 0
        if left == 0 and black.mean() <= 0.8:
            continue
        if left < w - 6 and black[left:].mean() < 0.55 or left and reds[:left].mean() < 0.75:
            continue
        out.append((float(x + ox), float(top + oy), float(x + w + ox), float(y + h + oy), round(left / w, 3), kind))
    # ... and by the bar itself
    k = bar_w / 206.0
    solid = cv2.morphologyEx(cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8)), cv2.MORPH_OPEN, np.ones((max(3, round(6 * k)), 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(solid, 8)
    for i in range(1, n):
        x, y, w, h, area = (int(t) for t in stats[i])
        if not 7 * k <= h <= 13 * k or area < 0.85 * w * h or y == 0 and oy > 0:
            continue
        frame_over = v[max(0, y - 4) : y, x : x + w]  # the bar's black edge above the red
        if frame_over.size == 0 or float(np.median(frame_over.min(axis=0))) > 75:
            continue
        kind = _long_bar(v, x, y, w, h, bar_w)
        whole = round(MONSTER_W[kind] * bar_w) if kind else 0
        if kind and not any(abs(x + ox - b[0]) < 12 * k and abs(y + oy - b[1]) < 12 * k for b in out):
            out.append((float(x + ox), float(y + oy), float(x + ox + whole), float(y + oy + 20 * k), round(min(1.0, w / whole), 3), kind))
    return out


def monster_ground(bar: tuple, bar_w: float, kind: str = "") -> tuple[float, float]:
    """Where a hurt monster stands, from its bar (`MONSTER_DROP`). The bird's bar looks like every small camp's but
    hangs lower over it, so its `kind` has to be told."""
    return (bar[0] + bar[2]) / 2.0, bar[1] + MONSTER_DROP["parrot" if kind == "parrot" else bar[5]] * bar_w


BOSS_W, BOSS_H = 302.0 / 206.0, 18.0 / 206.0  # a river boss's bar (tyrant, overlord), in the player's own bar widths
BOSS_DROP = 196.0 / 206.0  # how far under its upper edge the boss stands, in the same measure


def boss_bars(frame: np.ndarray, bar_w: float, window: tuple | None = None) -> list[tuple[float, float, float, float, float]]:
    """The bars of the river's bosses, as (x0, y0, x1, y1, share of health left): shown whether hurt or not,
    half as long again as a hero's and nothing else is that long -- red from the left with darker ticks, black
    after it. A bar whose left end is covered (the player's own bar lies on top) is not found."""
    part, ox, oy = _part(frame, window)
    if part.size == 0:
        return []
    hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2]
    red = _hued(hsv, ((168, 180), (0, 8)), 105, 110).astype(np.uint8)
    high = max(5, int(0.6 * BOSS_H * bar_w))
    red = cv2.morphologyEx(cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8)), cv2.MORPH_OPEN, np.ones((high, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(red, 8)
    whole, out = BOSS_W * bar_w, []
    for i in range(1, n):
        x, y, w, h, area = (int(t) for t in stats[i])
        if not 0.75 * BOSS_H * bar_w <= h <= 1.3 * BOSS_H * bar_w or w > whole + 6 or w < 6 or area < 0.85 * w * h:
            continue
        rest = v[y + 3 : y + h - 3, x + w : x + int(whole) - 3]
        if w < whole - 8 and (rest.size == 0 or rest.shape[1] < whole - w - 6 or (rest.mean(axis=0) < 75).mean() < 0.9):
            continue
        end = v[y + 3 : y + h - 3, x + int(whole) : x + int(whole) + 7]  # the light frame closes the bar at its right end
        if end.size == 0 or end.mean(axis=0).max() < 110:
            continue
        out.append((float(x + ox), float(y + oy), float(x + ox + whole), float(y + oy + h), round(min(1.0, w / whole), 3)))
    return out


def boss_ground(bar: tuple, bar_w: float) -> tuple[float, float]:
    """Where a river boss stands, from its bar."""
    return (bar[0] + bar[2]) / 2.0, bar[1] + BOSS_DROP * bar_w


def locked_digits(frame: np.ndarray) -> np.ndarray | None:
    """The health figures of the target the hero has locked, as a small mask; None with no target locked.

    The game shows them at the top of the screen, white on the target's red bar, as soon as a basic attack
    picks somebody. Two of these that differ mean the target lost health in between: how the attack, which the
    game aims itself, is known to have landed.
    """
    k = frame.shape[1] / 1920.0
    cut = frame[int(8 * k) : int(42 * k), int(1030 * k) : int(1225 * k)]
    if cut.size == 0:
        return None
    edge = frame[int(14 * k) : int(36 * k), int(992 * k) : int(1010 * k)].astype(int)
    if ((edge[..., 2] > 120) & (edge[..., 2] - edge[..., 1] > 60)).mean() < 0.6:
        return None
    return cv2.GaussianBlur((cut.min(axis=2) > 170).astype(np.float32), (0, 0), 1.0)


def locked_left(frame: np.ndarray) -> float | None:
    """The share of the locked target's health that is left, by his bar at the top of the screen; None with no target
    locked. Its last twentieth lies under his portrait: from 0.95 on it is 1."""
    if locked_digits(frame) is None:
        return None
    k = frame.shape[1] / 1920.0
    b = frame[int(12 * k) : int(36 * k), int(988 * k) : int(1262 * k)].astype(int)
    red = ((b[..., 2] > 110) & (b[..., 2] - b[..., 1] > 55)).mean(axis=0) > 0.2  # the figures cover the middle of it
    end = max((x + 1 for x in np.flatnonzero(red) if red[: x + 1].mean() > 0.85), default=0) / k  # what is red beyond a gap is the field's
    return 1.0 if end >= 268 else round(end / 287.0, 3)


def same_figures(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two `locked_digits` say the same health. On 1051 pairs of neighbouring pictures of fights the same
    figures differed by 0.007 at most and changed ones by 0.027 at least."""
    return bool(a.shape == b.shape and float(np.abs(a - b).mean()) < 0.015)


def minion_ground(bar: tuple, bar_w: float) -> tuple[float, float]:
    """Where a minion stands, from its bar: under the bar's middle, 0.19 of a hero bar's width below it
    (40 px beside a 206 px bar; put by eye on forty of them, not measured by hits)."""
    return (bar[0] + bar[2]) / 2.0, bar[3] + 0.19 * bar_w


READY_R = 0.024  # the middle of a skill button that is compared, as a share of the picture's width (46 px of 1920): inside its ring
READY_MIN = 0.5  # the share of that middle which must look as it does when the skill can be cast (ready 0.9-1.0; no charge left 0.12-0.17, cooling 0.03-0.11, barred under 0.07)
FLASH_V = 215.0  # red and green both brighter than on any ready button: the yellow-white flash of a skill cast or come back


# The number left of a skill's button, the casts it has in store: the game's own figures, 14 x 22, row by row, a bit a
# pixel. 干将莫邪's skills 2 and 3 share one store: in 1205 pictures with both numbers in sight they were never different.
# The number stays white and sharp while the buttons are dimmed by a cast under way, which is when it is wanted.
DIGITS = {
    0: 0x0FC1FFC7DFBC1FE03F807E01F807E01F807E01F807E01F807E01F807E01F80FF07DF3E3FF01E0,
    1: 0x001801F01FDFFF01FC03F007C01F007C01F007C01F007C01F007C01F007C01F007C01F007C01F,
    2: 0x1FE1FFC7FFBC1FE03F807E03C01F007803C00E00F007803C03C01F007803800E003C00FFFFFFF,
    3: 0x1FE1FFCF9FB81EE07C01F007C01E00700F807C00FC00F801E007F01FE07F81FF07DFFE3FF01E0,
}
DIGIT_AT = (-84, -84, -22, 84)  # where the number is looked for: px of a 1920 px wide picture from the button's centre (the game writes it at the lower left, or, with another setting, the upper)
DIGIT_MIN = 0.80  # the share of the figure's 308 cells that must agree (of 5400 numbers the worst had 0.81; two different figures agree in 0.71 at the most)


@lru_cache(maxsize=1)
def _digit_shapes() -> dict[int, np.ndarray]:
    return {n: np.array([int(b) for b in f"{bits:0308b}"], np.float32).reshape(22, 14) for n, bits in DIGITS.items()}


def charges(frame: np.ndarray, centre: tuple[float, float]) -> tuple[int, float] | None:
    """The number written beside a skill's button (its centre in picture px), and how well it matches (0 to 1); None
    when no number can be read there."""
    k = frame.shape[1] / 1920.0
    x0, y0, x1, y1 = (int(round(c + o * k)) for c, o in zip((centre[0], centre[1], centre[0], centre[1]), DIGIT_AT))
    part = frame[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)]
    if part.size == 0:
        return None
    hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 2] > 205) & (hsv[..., 1] < 60)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(white, 8)
    best = None
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        if not (21 * k <= h <= 32 * k and 6 * k <= w <= 20 * k and area > 60 * k * k):
            continue
        cell = (cv2.resize((lab[y : y + h, x : x + w] == i).astype(np.float32), (14, 22)) > 0.5).astype(np.float32)
        for digit, shape in _digit_shapes().items():
            if digit == 1 and w > 0.45 * h or digit != 1 and w < 0.38 * h:  # a 1 is narrow, no other figure is
                continue
            same = 1.0 - float(np.abs(shape - cell).mean())
            if same >= DIGIT_MIN and (best is None or same > best[1]):
                best = (digit, round(same, 3))
    return best


def button_cut(frame: np.ndarray, centre: tuple[float, float]) -> np.ndarray | None:
    """The middle of a skill button, cut square about its centre (picture px); None off the picture's edge."""
    r = int(round(READY_R * frame.shape[1]))
    x, y = int(round(centre[0])), int(round(centre[1]))
    if x - r < 0 or y - r < 0 or x + r + 1 > frame.shape[1] or y + r + 1 > frame.shape[0]:
        return None
    return frame[y - r : y + r + 1, x - r : x + r + 1]


def button_match(cut: np.ndarray | None, ready: np.ndarray | None) -> float:
    """How much of a skill button looks as it does when the skill can be cast, 0 to 1.

    The share of its middle disc that is within 45 levels, in every colour, of the picture kept of it ready
    (`ready`, the same cut). Read off the tablet: a ready button gives 0.9 to 1.0; one with no charge left is
    tinted indigo (0.12-0.17), one cooling shows digits on a dark disc (under 0.11), one barred is dark with
    a slash (under 0.07), one not learned is dim. The flash of a skill that has just come back counts as
    ready. A finger on the button (its wheel drawn over it) reads as not ready, which it is.
    """
    if cut is None or ready is None:
        return 0.0
    if cut.shape != ready.shape:
        ready = cv2.resize(ready, (cut.shape[1], cut.shape[0]), interpolation=cv2.INTER_AREA)
    r = cut.shape[0] // 2
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    disc = xx * xx + yy * yy <= r * r
    if float(cut[..., 1:].min(axis=2)[disc].mean()) >= FLASH_V:  # red and green both: the flash is yellow-white
        return 1.0
    near = np.abs(cut.astype(np.int16) - ready.astype(np.int16)).max(axis=2) < 45
    return float(near[disc].mean())


def post_ground(bar: tuple[float, float, float, float]) -> tuple[float, float]:
    """Where a post dummy stands, from its bar: under the bar's middle, 0.44 of the bar's width below its top."""
    x0, y0, x1, _ = bar
    return (x0 + x1) / 2.0, y0 + 0.44 * (x1 - x0)


def post_mark_at(bar: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """Where on a post dummy a sword's mark can show: the figure, from under its bar down to the post's foot."""
    gx, gy = post_ground(bar)
    w = bar[2] - bar[0]
    return int(gx - 0.16 * w), int(gy - 0.33 * w), int(gx + 0.16 * w), int(gy + 0.02 * w)


def mark_at(box: tuple[float, float, float, float], mine: tuple[float, float, float, float] | None = None) -> tuple[int, int, int, int]:
    """Where on an enemy the swords' mark is drawn, as (x0, y0, x1, y1), from his box (`mine` as in `his_ground`).

    The game draws it on his middle: on the dummy every mark seen sat 5 px left to 19 px right of the point he
    stands on and 5 to 31 px above it (his bar is 205 px wide). The place looked at is that and a margin, and no
    more: whatever else is purple or red near him (another dummy, its bar, the swords' flash) stays out.
    """
    gx, gy = his_ground(box, mine)
    w = box[2] - box[0]
    return int(gx - 0.12 * w), int(gy - 0.22 * w), int(gx + 0.18 * w), int(gy + 0.03 * w)


def hidden(where: tuple[int, int, int, int], mine: tuple[float, float, float, float]) -> float:
    """How much of a place on the picture (0..1) is under the player's own level badge, name and health bar.

    The game draws those over everything, so an enemy standing just above or beside the hero's bar has his
    middle -- and the mark on it -- covered by them: a cast at him can hit and leave nothing to read. `mine`
    is the player's box, which is his bar: the badge is a circle off its left end, the name a line above it.
    """
    x0, y0, x1, y1 = (int(v) for v in where)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    mx0, my0, mx1, _ = mine
    w = mx1 - mx0
    over = np.zeros((y1 - y0, x1 - x0), bool)
    for bx0, by0, bx1, by1 in (
        (mx0 - 0.28 * w, my0 - 0.10 * w, mx0 + 0.01 * w, my0 + 0.20 * w),  # the level badge
        (mx0 - 0.06 * w, my0 - 0.20 * w, mx1 + 0.06 * w, my0 - 0.01 * w),  # the name
        (mx0, my0 - 0.01 * w, mx1 + 0.01 * w, my0 + 0.13 * w),  # the bar
    ):
        ax0, ay0 = max(0, int(bx0) - x0), max(0, int(by0) - y0)
        ax1, ay1 = min(x1 - x0, int(np.ceil(bx1)) - x0), min(y1 - y0, int(np.ceil(by1)) - y0)
        if ax1 > ax0 and ay1 > ay0:
            over[ay0:ay1, ax0:ax1] = True
    return float(over.mean())


def _cut(frame: np.ndarray, where: tuple[int, int, int, int]) -> np.ndarray:
    """That part of a picture in hue, saturation and value; empty when none of it is on the picture (an enemy
    whose bar touches the bottom edge has his body below it: every press failed while one stood there)."""
    x0, y0, x1, y1 = (max(0, v) for v in where)
    part = frame[y0:y1, x0:x1]
    return cv2.cvtColor(part, cv2.COLOR_BGR2HSV) if part.size else np.zeros((0, 0, 3), np.uint8)


# The purple sword's mark is magenta: hue 145 to 172, most of it 148 to 155, and full (saturation over 150). A
# puppet may wear purple himself: 安琪拉's dress of 2026-12-22 lies at hue 128 to 144 and sways, and under the
# wider rule used until then (135 to 172, saturation over 90) it had 64 such pixels in the middle picture and up
# to 114 -- as many as a mark. Measured with this rule on 196 pictures of her marked and 540 unmarked: 128 and
# more against 4 at most; on the red-cloaked puppet of the day before, struck by the purple sword alone, 89 to
# 154 against 2; and of 362 casts kept as misses, four that the wider rule would now call hits on somebody's own
# purple are none.
PURPLE_HUE, PURPLE_SAT, PURPLE_VAL = (145, 172), 150, 130


def _purple(frame: np.ndarray, where: tuple[int, int, int, int]) -> np.ndarray:
    hsv = _cut(frame, where)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (h >= PURPLE_HUE[0]) & (h <= PURPLE_HUE[1]) & (s > PURPLE_SAT) & (v > PURPLE_VAL)


def purple(frame: np.ndarray, where: tuple[int, int, int, int]) -> int:
    """How many pixels on an enemy's body are the purple of the purple sword's mark (in one picture, nothing learned)."""
    return int(_purple(frame, where).sum())


def _red(frame: np.ndarray, where: tuple[int, int, int, int]) -> np.ndarray:
    hsv = _cut(frame, where)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((h <= 6) | (h >= 173)) & (s > 150) & (v > 170)


class Marks:
    """Reads the swords' marks on one enemy through a cast.

    The marks are purple and red, and so may be what is on him already: the dummy wears a red cloak that
    sways, and the player's own hero, who is dressed in both, stands half over a near enemy. So what is
    there before the swords arrive is learned first (`learn`, every picture from the press until a moment
    after the release), and only purple and red where none was then is counted after (`see`).
    """

    def __init__(self, where: tuple[int, int, int, int]):
        self.where = where
        self.known: list[np.ndarray] | None = None  # the purple and the red seen on him before the swords
        self._grown: list[np.ndarray] | None = None

    def learn(self, frame: np.ndarray) -> None:
        now = [_purple(frame, self.where), _red(frame, self.where)]
        if self.known is None or self.known[0].shape != now[0].shape:
            self.known = now
        else:
            self.known = [k | n for k, n in zip(self.known, now)]
        self._grown = None

    def see(self, frame: np.ndarray) -> tuple[int, int]:
        """(purple pixels, red pixels) on his body in this picture that were not there before the swords."""
        now = [_purple(frame, self.where), _red(frame, self.where)]
        if not now[0].size:
            return 0, 0  # his body is off the picture: no mark to be seen
        if self.known is not None and self.known[0].shape == now[0].shape:
            if self._grown is None:
                self._grown = [cv2.dilate(k.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 for k in self.known]
            now = [n & ~g for n, g in zip(now, self._grown)]
        return int(now[0].sum()), int(now[1].sum())


PURPLE_MIN = 18  # new purple pixels that are the purple sword's mark (a miss leaves 0-4; the mark 89-160, 20-50 half hidden by the hero's own bar)
RED_MIN = 15  # new red pixels that are the red sword's mark (a miss leaves 0-1, the mark 25-140)
RED_MAX = 400  # more red than any mark has: something red came to stand there (another dummy's bar), not a mark
RED_BOTH = 28  # beside a purple mark the red sword's own mark is at least this (the purple slash alone has a red fringe of up to 22)
BURST = 700  # more purple than this is the burst where the swords meet, not the mark it leaves
MARK_S = 4.8  # a mark is gone this long after the cast that made it was released (it shows from about 1.0 to 4.3 s)


def judge(seen: list[tuple[float, int, int]], tail_s: float = 0.6) -> dict:
    """Did the cast hit? `seen` is (seconds since the release, purple, new red) for every picture after it.

    The swords need up to 1.4 s to arrive and their flash lasts a few pictures; a mark then stays about
    three seconds. So the last `tail_s` of the watch is looked at: a mark still on the body there is a hit,
    purple for the purple sword, red for the red one, both for both.
    """
    if not seen:
        return {"hit": False, "double": False, "purple": 0, "red": 0, "n": 0}
    end = seen[-1][0]
    tail = [(m, r) for t, m, r in seen if t >= end - tail_s]
    calm = [(m, r) for m, r in tail if m < BURST]
    if len(calm) < 3:
        return {"hit": False, "double": False, "purple": 0, "red": 0, "n": len(tail)}
    p = float(np.median([m for m, _ in calm]))
    r = float(np.median([r for _, r in calm]))
    by_purple, by_red = p >= PURPLE_MIN, RED_MIN <= r <= RED_MAX
    return {"hit": bool(by_purple or by_red), "double": bool(by_purple and by_red and r >= RED_BOTH), "purple": round(p), "red": round(r), "n": len(tail)}


# -- the movement stick and skill 1 (the fight-back button) --
# While the player pulls the movement stick the game paints a bright cyan arc with an arrowhead on the stick's
# ring, on the side it is pulled to -- the same arc for a pull of 25 device px and one of 170. Measured on
# 2026-12-21 on 14 pictures of 12 directions (1920 px wide): the arc is the largest bright cyan patch in the
# lower left of the picture, 1360 to 1460 px of it, on a circle of 165 to 172 px, 2.4 px off that circle on
# average; from the circle's middle to the patch's middle is the pull's direction to within 1.5 degrees.
# At rest there is no arc, and the largest cyan patch there (a puppet's shield, 300 px, a circle of 15 px)
# fails every test below.
STICK_ARC = {"r": 0.0875, "area": 0.00038, "off": 0.004}  # the circle's radius, the patch's area (of width squared), the most it may lie off the circle: shares of the picture's width
# Skill 1 (位移) of 干将莫邪, measured the same day with six casts: the hero jumps 0.27 to 0.32 reaches
# *against* the drag (the sword tomb goes where the finger went, and pushed the puppet 0.42 reaches that way);
# the picture moves from 0.35 to 0.72 s after the finger lifts, and a pushed puppet slides on until 1.15 s
# after it (a cast pressed at 1.0 s aimed at 0.77 reaches a puppet that came to rest at 0.95). "still" is
# when both have stopped. The skill has a cooldown of its own in the camp (4 s) whatever the panel says.
DASH = {"reach": 0.30, "push": 0.42, "still": 1.2}
HUG = 0.45  # reaches: an enemy this near is on top of the hero (most of it nearer than the swords can turn in)


def stick_dir(frame: np.ndarray) -> tuple[float, float] | None:
    """Which way the player pulls the movement stick, read off the picture: (degrees, confidence), None at rest.

    0 = right, 90 = down, like every direction here. The arc is looked for in the lower left of the picture
    by its colour and then tested as an arc: big enough, on a circle of the ring's size, and spanning a part
    of that circle. The confidence (0 to 1) is how well the worst of those fits.
    """
    h, w = frame.shape[:2]
    x1, y0 = int(0.45 * w), int(0.42 * h)
    hsv = cv2.cvtColor(frame[y0:, :x1], cv2.COLOR_BGR2HSV)
    mask = _hued(hsv, ((80, 105),), 60, 225)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    area0, r0, off0 = STICK_ARC["area"] * w * w, STICK_ARC["r"] * w, STICK_ARC["off"] * w
    for k in sorted(range(1, n), key=lambda i: -int(st[i, cv2.CC_STAT_AREA]))[:3]:
        area = float(st[k, cv2.CC_STAT_AREA])
        if area < 0.5 * area0 or area > 2.5 * area0:
            continue
        ys, xs = np.nonzero(lab == k)
        xs, ys = xs.astype(float), ys.astype(float) + y0
        # the circle through the patch (least squares on x^2 + y^2 = 2ax + 2by + c)
        (cx, cy, c), *_ = np.linalg.lstsq(np.c_[2 * xs, 2 * ys, np.ones_like(xs)], xs**2 + ys**2, rcond=None)
        r = math.sqrt(max(float(c + cx * cx + cy * cy), 0.0))
        off = float(np.std(np.hypot(xs - cx, ys - cy) - r))
        deg = math.degrees(math.atan2(float(ys.mean() - cy), float(xs.mean() - cx)))
        turn = np.abs((np.degrees(np.arctan2(ys - cy, xs - cx)) - deg + 180.0) % 360.0 - 180.0)
        span = 2.0 * float(np.percentile(turn, 98))
        if abs(r - r0) > 0.15 * r0 or off > off0 or not 30.0 <= span <= 110.0:
            continue
        conf = min(min(1.0, area / area0), 1.0 - abs(r - r0) / (0.15 * r0), 1.0 - off / off0)
        return deg, round(float(conf), 2)
    return None


def dash_plan(stick: float | None, near: tuple[float, float] | None) -> tuple[str, float | None] | None:
    """How the fight-back button casts skill 1: ("drag", degrees), ("tap", None), or None for not at all.

    `stick` is where the player pulls the movement stick (degrees) or None at rest; `near` the nearest
    enemy's (distance in reaches, bearing in degrees) or None when none is seen. The hero jumps against the
    drag, so to jump the way the stick is pulled (the user's rule) the drag goes the opposite way. With the
    stick at rest the jump is for an enemy on top of the hero only: the drag goes at him, which throws the
    tomb at him and the hero away; farther off there is nothing to get away from and no jump. With no enemy
    seen -- one on top of the hero has his bar under the hero's own -- the button is tapped and the game
    aims it itself.
    """
    if stick is not None:
        return "drag", (stick + 360.0) % 360.0 - 180.0
    if near is None:
        return "tap", None
    return ("drag", near[1]) if near[0] <= HUG else None
