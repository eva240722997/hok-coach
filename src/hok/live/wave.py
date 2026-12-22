"""A minion wave as the wave button sees it: who is in it, what health each has left, and how many swords that takes.

Four things a picture alone does not say:

- A minion at full health has no bar over it (seen 2026-12-22), so the wave is counted by its bodies
  (`mainview.lane.LaneDetector`) and the bars only say who is hurt. `muster` puts the two together.
- How much one sword takes from each kind of minion changes with the hero's level, what they carry and how old the game
  is. It is not looked up but learnt from the casts themselves (`Toll`).
- A dead minion lies there for another 1.3 s, without a bar, and looks like one that has all its health. Health never
  comes back: one that had a bar and has none is dead (`Fallen`).
- The swords of a cast take most of a second to arrive. Whoever presses quickly presses again before the health bars show
  the first cast, and a second cast at minions that are about to die is wasted. What is on its way is counted (`Flight`).

The player's goal is "用越少技能清空越好" (2026-12-22); `sight.solve_wave` works out the casts from the needs given here.

Pure: no picture and no device in here (`hok.live.aim` reads the one and presses on the other).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from statistics import median

from . import sight as SI

NAMES = {"melee": "近战兵", "ranged": "远程兵", "cart": "炮车", "": "小兵"}


@dataclass
class Minion:
    """One of the enemy's minions in a picture."""

    ground: tuple[float, float]  # where it stands on the glass, px
    left: float = 1.0  # the share of its health that is left; no bar: all of it
    kind: str = ""  # "melee", "ranged", "cart"; "" when only its bar is seen
    bar: tuple | None = None  # its health bar (x0, y0, x1, y1, share left), if it has one
    box: tuple | None = None  # its body, if the detector has it


def muster(bodies: list, bars: list[tuple], bar_w: float) -> list[Minion]:
    """The enemy's minions, each once, from the bodies the detector saw (theirs only) and the bars that were read.

    A bar belongs to the body it hangs over: the nearest one within a third of a bar sideways and a quarter of one in
    height. A bar with no body is a minion all the same (a sword's flash lies over it, or a button); so is a body with no
    bar, with all its health."""
    out = [Minion(ground=b.ground, kind=b.what, box=(b.x0, b.y0, b.x1, b.y1)) for b in bodies]
    pairs = []
    for i, bar in enumerate(bars):
        x, y = SI.minion_ground(bar, bar_w)
        for j, m in enumerate(out):
            dx, dy = abs(m.ground[0] - x), abs(m.ground[1] - y)
            if dx <= 0.17 * bar_w and dy <= 0.16 * bar_w:
                pairs.append((math.hypot(dx, dy), i, j))
    done_bars, done = set(), set()
    for _, i, j in sorted(pairs):
        if i not in done_bars and j not in done:
            done_bars.add(i)
            done.add(j)
            out[j].bar, out[j].left = bars[i], float(bars[i][4])
    for i, bar in enumerate(bars):
        if i not in done_bars:
            wide = bar[2] - bar[0] > sum(SI.MINION_W) / 2.0 * bar_w  # a cart's bar is longer than a foot minion's
            out.append(Minion(ground=SI.minion_ground(bar, bar_w), left=float(bar[4]), kind="cart" if wide else "", bar=bar))
    return out


class Toll:
    """What one sword takes from each kind of minion, as a share of its whole health, learnt from the casts.

    A cast after which a minion lives says it exactly; one that killed says only "at least so much". The middle value of
    the last few counts, so it follows the hero's level within a few casts."""

    START = {"melee": 0.34, "ranged": 0.34, "cart": 0.12, "": 0.34}
    KEEP = 12
    SPARE = 0.06  # a sword that would leave a minion this little is taken to kill it: bars are read to a few hundredths

    def __init__(self) -> None:
        self.seen: dict[str, deque] = {k: deque(maxlen=self.KEEP) for k in ("melee", "ranged", "cart")}

    def note(self, kind: str, swords: int, before: float, after: float | None) -> None:
        """A minion of this kind had `before` of its health, `swords` reached it, and then it had `after` (None: dead)."""
        if kind not in self.seen or swords < 1:
            return
        if after is None:
            self.seen[kind].append((before / swords, False))
        elif before - after >= 0.02:
            self.seen[kind].append(((before - after) / swords, True))

    def share(self, kind: str) -> float:
        got = self.seen.get(kind) or ()
        exact = [v for v, sure in got if sure]
        start = median(exact) if exact else self.START.get(kind, self.START[""])
        more = [v for v, sure in got if not sure and v > start]  # killed by fewer swords than that says
        return median(exact + more) if exact or more else start

    def need(self, kind: str, left: float) -> int:
        """How many swords it takes until a minion with so much health left is dead."""
        return max(1, math.ceil(left / max(0.02, self.share(kind)) - self.SPARE / max(0.02, self.share(kind))))


def nearest(places: list[tuple[float, float]], to: tuple[float, float], within: float, taken: set) -> int | None:
    """Which of the places is nearest to this one, within so many reaches and not taken yet."""
    d = sorted((math.hypot(p[0] - to[0], p[1] - to[1]), i) for i, p in enumerate(places) if i not in taken)
    return d[0][1] if d and d[0][0] <= within else None


NEAR = 0.10  # reaches: two looks at one minion put it no further apart than this
LIES_S = 1.6  # how long a dead minion's body is still to be seen (1.2 to 1.5 s in the camp, 2026-12-22)


@dataclass
class Sword:
    at: float  # when the cast was let go (time.monotonic)
    place: tuple[float, float]  # where the minion stands it is meant for, in reaches
    n: int  # how many swords of it go to that minion


class Flight:
    """The swords that have been let go: whom they will reach, and whom they have just reached."""

    LAND_S = 1.0  # from the finger's lift until the health bars show it

    def __init__(self) -> None:
        self.out: list[Sword] = []
        self.last = -1e9  # when a cast was last let go

    def cast(self, at: float, minions: list[tuple[tuple[float, float], int]]) -> None:
        self.out = [s for s in self.out if at - s.at < self.LAND_S + LIES_S] + [Sword(at, p, n) for p, n in minions if n > 0]
        self.last = at

    def lands_in(self, now: float) -> float:
        """Seconds until the last of them has arrived."""
        return max(0.0, self.last + self.LAND_S - now)

    def _count(self, swords: list[Sword], places: list[tuple[float, float]]) -> list[int]:
        """How many of the swords are meant for each place; those of one cast go to different minions."""
        got, taken = [0] * len(places), {}
        for s in swords:
            i = nearest(places, s.place, NEAR, taken.setdefault(s.at, set()))
            if i is not None:
                taken[s.at].add(i)
                got[i] += s.n
        return got

    def due(self, now: float, places: list[tuple[float, float]]) -> list[int]:
        """The swords still on their way to a minion at each of these places."""
        return self._count([s for s in self.out if now - s.at < self.LAND_S], places)

    def landed(self, now: float, places: list[tuple[float, float]]) -> list[int]:
        """The swords that have reached a minion at each of these places while its body, if they killed it, still lies there."""
        return self._count([s for s in self.out if self.LAND_S <= now - s.at < self.LAND_S + LIES_S], places)


class Fallen:
    """Which of the bodies without a bar are dead: where one with a bar stood a moment ago there is no minion with all
    its health now."""

    def __init__(self) -> None:
        self.hurt: list[tuple[float, tuple[float, float]]] = []  # when and where one with a bar was last seen

    def look(self, now: float, places: list[tuple[float, float]], barred: list[bool]) -> list[bool]:
        """For everybody in a picture (where they stand, whether a bar hangs over them): dead or not."""
        old, taken, dead = sorted((h for h in self.hurt if now - h[0] < LIES_S), reverse=True), set(), [False] * len(places)
        with_bar = {i for i, b in enumerate(barred) if b}
        kept = []
        for t, p in old:  # those seen hurt before: still there with their bar, or dead where they stood
            i = nearest(places, p, NEAR, taken | {j for j in range(len(places)) if j not in with_bar})
            if i is None:
                i = nearest(places, p, NEAR, taken | with_bar)
                if i is not None:
                    dead[i] = True
                kept.append((t, p))
            if i is not None:
                taken.add(i)
        self.hurt = kept + [(now, places[i]) for i in with_bar]
        return dead
