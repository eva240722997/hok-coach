"""One game state a tick, put together from what the readers wrote (fusion).

    uv run hok state <video_id>              # writes state.jsonl beside the video, one GameState a line
    uv run hok state <video_id> --at 6:40    # print the state at that game time

It reads `hud.json` (clock, score, K/D/A, gold), `minimap.json` (heroes, towers, camps,
river monsters, minion dots), `timers.json` (the player's respawns, cooldowns),
`deaths.json` when there is one (the portraits of the dead beside the minimap) and the
roster, and reads no picture itself.

An enemy who is not on the minimap is either out of sight or dead, and the two call for
opposite things. The game says which: `Roll` follows the portraits of the dead, so a dead
hero is dead with the seconds to his return, and every other hero is alive.

What the player has earned is not on the screen in play, but his unspent gold is:
`Income` adds up its rises, so a state says what he has made so far, a minute's worth of
it over the game, and what the last minute brought.

Some things a coach needs are worked out here because a reader of the JSON would have to
do sums over coordinates to get them: when a camp taken a while ago is due back (the
game's rule, measured in the sample games), when the next minion wave leaves the bases,
who is within a fight's reach of the player, and which sources of gold he could be at
soonest (`farm`: the longer of the walk there and the wait for it).

The state at a moment is built only from readings made at that moment or before it, the
way a coach watching live would have it: a hero not on the minimap keeps the place it
was last seen with the age of that sighting, a tower counts as fallen once `FALL_N`
readings in a row say so, a camp's state changes once `TAKEN_N` agree. Two things still
carry hindsight from the readers and would differ live: the clock, score, K/D/A and gold
are the cleaned values of `hud.json`, and the game clock comes from a timeline fitted to
the whole video.

Lanes and river pits are named the way the player's minimap draws them (top, mid, bot):
which of top and bot is the clash lane depends on the side, which no reader reports yet.
"""

from __future__ import annotations

import functools
import itertools
import json
import math
import statistics
from collections import Counter, deque
from pathlib import Path

from . import heroes as H
from . import library
from .schema.state import (
    Camp,
    Event,
    EventType,
    GameState,
    HeroState,
    Lane,
    LaneState,
    MapState,
    Objective,
    Obs,
    Pos,
    Pov,
    Score,
    SelfState,
    Team,
    Tower,
    Vis,
)

STORE = "state.jsonl"
FRESH_S = 3.0  # a reading this recent counts as seen now; older, it is remembered
MISSING_S = 10.0  # an enemy off the minimap this long is reported missing
RECENT_S = 60.0  # how far back `recent_events` reaches, in game seconds
FALL_N = 5  # "down" readings in a row before a tower counts as fallen (the reader's own rule)
TAKEN_N = 2  # readings in a row before a camp, buff or river monster changes state
LANE_S = 3.0  # minion dots older than this say nothing about a lane
NEAR = 0.07  # a hero this close to a tower, camp or pit (fractions of the minimap) is "near" it
MINION_CONF = 0.6  # the minion reader misses about a third of the dots it should mark
SAME_KILL_S = 2.0  # the score and the player's own K/D/A change this close together for one kill
BASE_R = 0.2  # this close to a base's corner of the map is "at the base"
RIVER_HALF = 0.1  # x + y this close to 1 is the river: it runs corner to corner between the two halves
# Which buff a place holds, in the player's view. The minimap draws the four markers alike; the main view shows the
# monster (looked at in three games: the ten of twelve that could be seen all fit). The view is turned with the team,
# so a player of either side sees his own red buff on the bottom side
BUFFS = {"ally_buff_top": "ally_blue_buff", "ally_buff_bot": "ally_red_buff", "enemy_buff_top": "enemy_red_buff", "enemy_buff_bot": "enemy_blue_buff"}
RIVER = {"beast": "小龙", "dragon": "大龙"}  # the gold icon is the Tyrant (暴君), the purple one the Overlord (主宰), in the words players use
LANE_NAMES = ("发育路", "对抗路")  # the side lane on the Tyrant's side of the river, and the one on the Overlord's. The player's word, 2026-12-17: "发育路是金色小龙那一边 对抗路是紫色大龙那一边". Which side that is on the map differs from game to game and is read off the two icons, never taken as the upper or the lower. Five games: the gold icon was read on the same side all game, and each of the nine marksmen, of both teams, was seen during laning on that side's lane only. Four have it on the upper side; the player's own game of that day has it on the lower, checked by eye on two frames
CAMP_BACK_S = 70.0  # a small camp is back this long after it was taken (three games: 69 to 73 s from the reading that it went to the reading that it is back)
BUFF_BACK_S = 90.0  # a buff (87 to 94 s)
CAMPS_FIRST_S = 30.0  # every camp and buff first comes at this game time
TOWERS_PROTECTED_S = 240.0  # until this game time the towers are protected. The player's word (2026-12-17: "before minute 4, tower has protection"), not a reading: neither the minimap nor the HUD draws it. In the three sample games no tower fell before 4:08, and two had lost some health before 4:00
BACK_LATE_S = 6.0  # a camp still away this long after it was due was taken again unseen, or its marker is covered: the guess is dropped
BACK_SURE_S = 6.0  # a camp must have stayed away this long before its return is reckoned: a marker read as gone for a few seconds comes back by itself
WAVE_FIRST_S = 15.0  # a minion wave walks out of each base at this game time and every WAVE_EVERY_S after it (three games, all three lanes, within a second or two)
WAVE_EVERY_S = 33.0
WAVE_WALK_S = 18.0  # and is at the middle of its lane this long after (17 to 18 s on all three lanes, three games)
ROLES_FROM_S = WAVE_FIRST_S + WAVE_WALK_S  # the first waves meet (0:33): from here an enemy seen on a lane is counted as on it
ROLES_UNTIL_S = 240.0  # ...and until here: the coaches' cards call the first four minutes the laning phase ("前四分钟是抢线和支援阶段")
ROLES_LEAD_S = 10  # a role is named when the best fit explains this many more seconds of sightings than the best fit that gives it to another hero. In three games every lead tried from 6 to 20 named the right two and never a wrong one; at 10 the mid laner was named by 0:52, 1:38 and 0:45 and the jungler by 1:42, 2:13 and 0:49
WALK = 0.04  # fractions of the minimap a hero walks in a second (the player's median while moving, three games: 0.039 to 0.041)
AROUND = 0.15  # a hero this close to the player is with him, or on him
AT_SOURCE = 0.12  # a hero this close to a camp or a wave is at it
FIGHT = 0.2  # heroes this close to the player are in the fight he is in: wider than AROUND, because where to stand is settled before the two sides meet
FIGHT_SIDE, FIGHT_ALL = 2, 5  # ...and it is a team fight from two a side and five heroes in all, the player counted: a lane's two against two is not one. Four games: such moments are 6% to 18% of a game in 11 to 23 spells, and 14 to 24 of a game's 32 to 48 kills (which are anywhere on the map) came within 10 s after one
AHEAD = 0.02  # an ally this much nearer the enemies than the player stands before him: under it, the minimap cannot tell
FARM_N = 6  # sources of gold listed for the player, soonest first
GOLD_STEP = 800  # unspent gold rising by more than this between two readings is a misread coming or going, not income (the most real income in one step, in three games: 420; one misread: 88 618)
GOLD_AWAY = 30  # ...and by this much more for each second the reading was away
GOLD_LAST_S = 60.0  # the stretch "the last minute" of income is counted over
GOLD_START_S = 30.0  # a first gold reading this early is the game's start: what was earned since is all the game's
TRACK_S = 3.0  # a sighting this recent says where to look for the hero next
JUMP = 0.15  # further than this from a sighting up to TRACK_S old is a jump: believed once it is seen twice
CONFIRM = 0.08  # a second sighting this close to the first one after a jump confirms it
COUNT_GAP_S = 4.0  # readings of a countdown this far apart are compared with each other
COUNT_TOL_S = 1.0  # how far a countdown may be off the clock and still be the same countdown
ROLL_HOLD = 2  # readings in a row (one second) before a portrait that came or went counts
ROLL_LONG = 5  # readings before a portrait on which no number was ever read counts as a death
ROLL_SURE = 4  # readings of one countdown that make it certain enough to end a death by
SURE = 0.9  # a dead hero named with less confidence than this is passed on as not sure (the names checked by hand: all 23 at 0.9 right, 2 of the 7 below it wrong)
ALIGN_S = 3.0  # the numbers must fit this many seconds better, for each place out of the row's order, before they overrule it
NUMBERS_OK = 0.7  # a video in which the reader got a number off fewer of the dead enemies' portraits than this share reads them too badly to go by
ROLL_TOL_S = 2.0  # how far a number on a portrait may be off its countdown and still be a reading of it
BACK_S = 1.5  # a countdown this far past zero is over, whether or not its portrait was seen to go
ON_MAP_AFTER = (2.0, 3)  # on the map this long after a portrait came up, this many times: the portrait is not his
LEFT_MAP = ((3.0, 2.0), (8.0, 1.0), (20.0, 0.3))  # last on the map within this many seconds before a portrait came up: this much in favour of its being his


def _obs(v, conf: float, age: float, src: str) -> Obs:
    return Obs(v=v, conf=round(conf, 2), state=Vis.SEEN if age <= FRESH_S else Vis.INFERRED, age_s=round(age, 1), src=src)


def _plain(hero: str) -> str:
    """A hero's name without the form it is in: 元流之子(辅助) is 元流之子."""
    return hero.split("(")[0].strip()


def _tower(name: str) -> tuple[Team, Lane | None, int]:
    team, *rest = name.split("_")
    if rest == ["base"]:
        return Team(team), None, 4
    return Team(team), Lane(rest[0]), int(rest[1])


def _lane_of(zone: str | None) -> str | None:
    """The lane a zone is on: the lane itself, or one of its towers."""
    parts = (zone or "").split("_")
    if len(parts) == 2 and parts[1] == "lane":
        return parts[0]
    if len(parts) == 4 and parts[0] == "near" and parts[2] in ("top", "mid", "bot") and parts[3].isdigit():
        return parts[2]
    return None


def _roles(on_lane: dict[str, Counter], lead: float = ROLES_LEAD_S) -> dict[str, str]:
    """Which of a side's five heroes is its mid laner and which its jungler, from the seconds each was seen on each lane.

    A side holds its lanes one way: one hero in the middle, one alone on a side lane, two on the other, and the fifth,
    who holds none, in the jungle. Every such fit is tried, and a fit explains the seconds its four laners were seen
    on their own lanes. A role is named when the best fit explains `lead` more seconds than the best fit that gives
    the role to someone else: an enemy is only seen where the player's side can see, so a quiet lane's holder and a
    jungler who ganks a lot look alike for a while."""
    heroes = list(on_lane)
    if len(heroes) != 5:
        return {}
    best: dict[tuple[str, str], float] = {}  # (role, hero) -> the most seconds a fit with him in that role explains
    for mid, jungle in itertools.permutations(heroes, 2):
        rest = [h for h in heroes if h not in (mid, jungle)]
        for alone in rest:
            for one, two in (("top", "bot"), ("bot", "top")):
                total = on_lane[mid]["mid"] + on_lane[alone][one] + sum(on_lane[h][two] for h in rest if h != alone)
                for key in (("mid", mid), ("jungle", jungle)):
                    best[key] = max(best.get(key, 0.0), total)
    out = {}
    for role in ("mid", "jungle"):
        ranked = sorted(((v, h) for (r, h), v in best.items() if r == role), reverse=True)
        if ranked[0][0] - ranked[1][0] >= lead:
            out[role] = ranked[0][1]
    return out


def _zone(x: float, y: float, sites: dict[str, tuple[float, float]]) -> str | None:
    """A name for a place on the minimap: the nearest tower, camp or pit when close, else the lane."""
    from .minimap.layers import on_lane  # here: it loads the picture libraries

    near = min(sites, key=lambda n: (sites[n][0] - x) ** 2 + (sites[n][1] - y) ** 2) if sites else None
    if near and ((sites[near][0] - x) ** 2 + (sites[near][1] - y) ** 2) ** 0.5 <= NEAR:
        return f"near_{near}"
    lane = on_lane(x, y)
    return f"{lane[0]}_lane" if lane else None


def area(x: float, y: float) -> str:
    """A coarse name for a place in the player's frame (own base at (0, 0), enemy base at (1, 1)):
    a base, a half of the river, or the top or bottom side of one team's half. From the shape of
    the map alone, so it is rough at the edges."""
    if x * x + y * y <= BASE_R**2:
        return "own_base"
    if (1 - x) ** 2 + (1 - y) ** 2 <= BASE_R**2:
        return "enemy_base"
    side = "top" if y > x else "bot"
    d = x + y - 1
    if abs(d) <= RIVER_HALF:
        return f"river_{side}"
    return f"{'own' if d < 0 else 'enemy'}_side_{side}"


def label(name: str) -> str:
    """A place, or a zone beside one, under the name a player knows it by: which buff it is."""
    for site, known in BUFFS.items():
        if site in name:
            return name.replace(site, known)
    return name


def sites_pov() -> dict[str, dict]:
    """Every tower, camp and pit of the minimap in the player's frame, for drawing a state."""
    from .minimap.layers import SITES  # here: it loads the picture libraries

    return {s.name: {"x": round(s.x, 3), "y": round(1 - s.y, 3), "kind": s.kind, "label": label(s.name)} for s in SITES}


def lanes_pov() -> dict[str, list[list[float]]]:
    """The three lanes' paths in the player's frame, own base first, for drawing a state."""
    from .minimap.layers import LANES  # here: it loads the picture libraries

    return {name: [[round(x, 3), round(1 - y, 3)] for x, y in path] for name, path in LANES.items()}


class Countdown:
    """A countdown read beside a camp or a pit, believed once it ticks down with the clock.

    The digits are small: a number is sometimes read without its first digit, and a mark
    that is no countdown is sometimes read as the same number for seconds on end. So one
    reading is not believed. Two that fall by as much as the clock moved are; and while
    a believed countdown is running, it takes three such readings to replace it.
    """

    def __init__(self) -> None:
        self.line: tuple[int, float] | None = None  # the believed countdown: a value and the game time it was read at
        self.seen: list[tuple[int, float]] = []  # recent readings that are not on it

    def left(self, g: float) -> float | None:
        return self.line[0] - (g - self.line[1]) if self.line else None

    def read(self, n: int, g: float) -> None:
        left = self.left(g)
        if left is not None and abs(left - n) <= COUNT_TOL_S + 0.5:
            self.line, self.seen = (n, g), []
            return
        self.seen = [(m, at) for m, at in self.seen if g - at <= COUNT_GAP_S]
        agree = [(m, at) for m, at in self.seen if m > n and abs((m - n) - (g - at)) <= COUNT_TOL_S]
        self.seen.append((n, g))
        if len(agree) >= (2 if left is not None and left > 0 else 1):
            self.line, self.seen = (n, g), []


class Income:
    """What the player has earned so far, from the counter of his unspent gold: a rise is income, a fall is a purchase.

    The game shows a player's whole income only in the scoreboard and on the end screen;
    the counter is on screen all game. What he holds when first seen (300 as a game
    begins) counts as earned, the way the end screen counts it. Income that arrives in the
    same half second as a purchase is lost to the fall, so the sum runs a little under.
    """

    def __init__(self) -> None:
        self.first: float | None = None  # game time of the first reading
        self.last: tuple[float, int] | None = None  # game time and value of the latest one
        self.earned = 0
        self.rises: deque[tuple[float, int]] = deque()  # the rises of the last GOLD_LAST_S

    def read(self, g: float, gold: int | None) -> None:
        if gold is None:
            return
        if self.last is None:
            self.first, self.earned = g, gold
        else:
            rise = gold - self.last[1]
            if 0 < rise <= GOLD_STEP + GOLD_AWAY * max(0.0, g - self.last[0]):
                self.earned += rise
                self.rises.append((g, rise))
        self.last = (g, gold)

    def at(self, g: float) -> dict | None:
        """Earned so far; a minute's worth of it over the whole game (once a minute has passed, and only when the game was seen from its start); and what the last minute brought."""
        if self.first is None:
            return None
        while self.rises and self.rises[0][0] <= g - GOLD_LAST_S:
            self.rises.popleft()
        out: dict = {"earned": self.earned}
        if self.first > GOLD_START_S:
            out["since_s"] = round(self.first, 1)  # the video joins the game late: the sum is from here, not from the start
        elif g >= 60:
            out["per_min"] = round(self.earned * 60 / g)
        if g - self.first >= GOLD_LAST_S:
            out["last_min"] = sum(r for _, r in self.rises)
        return out


class Down:
    """One death the portraits show."""

    def __init__(self, g: float, t: float, who: str | None = None, numbers: bool = True):
        self.g, self.t = g, t  # first seen: game s, video s
        self.numbers = numbers  # whether the numbers read on his portrait are to be used
        self.who = who  # the hero: a teammate's by his place in the row, an enemy's worked out in `Roll.name`
        self.conf = 0.9 if who else 0.0
        self.frames = self.looks = 0
        self.due: tuple[float, float, int] | None = None  # a countdown of his that ran out with his portrait still up: when (game s, video s), and the readings since of a later one
        self.zeros: list[float] = []  # each reading of the number, as the game time at which it reaches zero
        self.like: dict[str, float] = {}  # enemy -> sum of the log of the share the identifier gave him

    def countdown(self) -> tuple[float | None, int]:
        """The game time the readings put his return at, and how many of them say so.

        Readings of one countdown share it. A number read without its first digit gives an
        earlier moment, and such readings agree with each other too; so of the groups of
        readings that hold a fair share of them, the latest is the countdown.
        """
        groups: list[list[float]] = []
        for z in sorted(self.zeros):
            if groups and z - groups[-1][0] <= ROLL_TOL_S:
                groups[-1].append(z)
            else:
                groups.append([z])
        most = max((len(x) for x in groups), default=0)
        fair = [x for x in groups if len(x) >= max(2, 0.3 * most)]
        return (statistics.median(fair[-1]), len(fair[-1])) if fair else (None, 0)

    @property
    def zero(self) -> float | None:
        """The game time he is back, once it is sure: several readings agree on it, and they are at least half of all there are."""
        zero, readings = self.countdown()
        return zero if readings >= max(ROLL_SURE, 0.5 * len(self.zeros)) else None

    def read(self, g: float, s: float | None, who: dict | None = None) -> None:
        self.frames += 1
        self.zeros = [z for z in ([*self.zeros, g + s] if s is not None and self.numbers else self.zeros) if z >= g - BACK_S][-40:]  # his portrait is up: no countdown of his has ended
        for name, share in (who or {}).items():
            self.like[name] = self.like.get(name, 0.0) + math.log(max(share, 0.02))
        self.looks += bool(who)

    def shown(self) -> bool:
        """Whether this is a death to report: it has lasted a second and shown a number, or has lasted long enough without one."""
        return self.frames >= ROLL_HOLD and (bool(self.zeros) or self.frames >= ROLL_LONG)


class Roll:
    """Who is dead, from the portraits beside the minimap: one frame of `deaths.json` at a time.

    How many enemies are dead is the number of portraits in their row, and that is the
    reading to trust: the numbers on them are misread now and then, and the grey faces are
    hard to tell apart. So the deaths are kept as a list in the order of the row, and the
    list changes only when the row has had more or fewer portraits for a second. A
    portrait is not at a fixed place (the row is packed from the left in the order of
    return), so which death came or went is settled by the numbers: each death keeps the
    portrait whose countdown ends when its own does. Which enemy a death is: the dead are
    named together, no hero twice, by what the identifier made of every frame of each
    portrait, set against what it makes of any dead portrait, and by who left the map as
    the portrait came up; a hero seen on the map since is not the one.

    A teammate's portrait has a fixed place, and is grey while he is dead.
    """

    def __init__(self, enemies: list[str], allies: list[str], allies_sure: bool = True, numbers: bool = True):
        self.enemies, self.allies = enemies, allies
        self.numbers = numbers  # whether the reader read the numbers on the enemies' portraits well enough in this video to go by them
        self.mates_conf = 0.9 if allies_sure else 0.4  # whose portrait each place holds was read off the portraits, or is the loading screen's order taken on trust
        self.down: list[Down] = []  # dead enemies
        self.mates: dict[int, Down] = {}  # place in the teammates' row -> his death
        self.grey: dict[int, int] = {}  # place -> readings in a row its portrait has been grey (below zero: in colour)
        self.back: dict[str, tuple[float, float]] = {}  # hero -> when his last death was over (game s, video s)
        self.died: Counter = Counter()  # hero -> deaths that are over
        self.read_g: float | None = None  # game time of the last frame taken in
        self.change = (0, 0, 0.0, 0.0)  # a number of portraits that differs from the number of deaths, for how many readings in a row, and since when (game s, video s)
        self.usual: dict[str, float] = {}  # enemy -> sum of the log of his share over every dead portrait so far: what the identifier says of a grey face whoever it is
        self.looks = 0

    def _over(self, d: Down, g: float, t: float) -> None:
        if d.who and d.shown():
            at = min(g, d.zero) if d.zero is not None else g
            self.back[d.who] = (at, t - (g - at))
            self.died[d.who] += 1

    def feed(self, f: dict, shown: bool, on_map: dict[str, list[float]]) -> None:
        """Take in a frame. `shown`: the minimap, and so the portraits, are on screen. `on_map`: enemy -> video times he was lately seen on the map."""
        g, t = f["g"], f["t"]
        if not shown:  # a panel is over the portraits: a death whose countdown runs out meanwhile is over
            for d in [d for d in self.down if d.zero is not None and g >= d.zero + BACK_S]:
                self.down.remove(d)
                self._over(d, g, t)
            for j in [j for j, d in self.mates.items() if d.zero is not None and g >= d.zero + BACK_S]:
                self._over(self.mates.pop(j), g, t)
            return
        self.read_g = g
        rings = (f.get("enemy") or [])[: len(self.enemies)]
        if len(rings) != len(self.down):  # more or fewer portraits than deaths: believed once it has lasted a second, and dated from when it began
            self.change = (len(rings), self.change[1] + 1, *self.change[2:]) if self.change[0] == len(rings) and self.change[1] else (len(rings), 1, g, t)
            if self.change[1] >= ROLL_HOLD:
                self.align(rings, *self.change[2:])
        if len(rings) == len(self.down):
            self.change = (len(rings), 0, g, t)
            for i, o in enumerate(rings):
                d = self.down[i]
                zero = d.zero
                if d.due is None and zero is not None and g >= zero + BACK_S:
                    d.due = (zero, t - (g - zero), 0)  # his countdown has run out, and a portrait is still in his place
                elif d.due is not None and o.get("s") is not None and g + o["s"] >= d.due[0] + 2 * ROLL_TOL_S:
                    d.due = (*d.due[:2], d.due[2] + 1)
                    if d.due[2] >= ROLL_SURE:  # and it counts down to a later moment: the next to die took the place as he left it
                        self._over(d, *d.due[:2])
                        late = [z for z in d.zeros if z >= d.due[0] + 2 * ROLL_TOL_S]  # the readings since are of the new death
                        d = self.down[i] = Down(*d.due[:2], numbers=self.numbers)
                        d.zeros, d.frames = late, len(late)
                d.read(g, o.get("s"), o.get("who"))
                for name, share in (o.get("who") or {}).items():
                    self.usual[name] = self.usual.get(name, 0.0) + math.log(max(share, 0.02))
                self.looks += bool(o.get("who"))
            self.name(on_map)
        for j, o in enumerate((f.get("ally") or [])[: len(self.allies)]):
            n = self.grey.get(j, 0)
            self.grey[j] = n = (max(n, 0) + 1) if o.get("grey") else (min(n, 0) - 1)
            d = self.mates.get(j)
            zero = d.zero if d else None
            sure = zero is not None
            if d and (n <= -(ROLL_LONG if sure and g < zero - ROLL_TOL_S else ROLL_HOLD) or (sure and g >= zero + BACK_S)):
                # in colour again (for longer, when his countdown says he is not back yet), or the countdown has run out
                self._over(self.mates.pop(j), g, t)
                d = None
            if d is None and n >= ROLL_HOLD:
                d = self.mates[j] = Down(g, t, self.allies[j])
                d.conf = self.mates_conf
            if d and o.get("grey"):
                d.read(g, o.get("s"))

    def align(self, rings: list[dict], g: float, t: float) -> None:
        """Make the deaths match a row that has gained or lost portraits, keeping its order.

        `self.down` is kept in the order of the row, which is the order of return. So the
        portrait that goes is the first, and one that comes is the last, unless the numbers
        say otherwise by a clear margin (a hero who dies with a shorter wait than one already
        dead comes in before him): a death whose countdown is sure keeps the portrait that
        counts down to the same moment.
        """
        now = self.read_g if self.read_g is not None else g  # `g` is when the row changed; the numbers on it were read now

        def off(i: int, d: Down) -> float:
            s, at = rings[i].get("s"), d.zero
            return min(abs(now + s - at), 10.0) if s is not None and at is not None else 0.0

        n, m = len(rings), len(self.down)
        if n > m:  # which portraits are deaths already followed: the first m, by the order
            keep = min(itertools.combinations(range(n), m), key=lambda keep: sum(off(i, d) for i, d in zip(keep, self.down)) + ALIGN_S * (sum(keep) - sum(range(m))))
            old = dict(zip(keep, self.down))
            self.down = [old.get(i) or Down(g, t, numbers=self.numbers) for i in range(n)]
        else:  # which deaths still have a portrait: the last n, by the order
            keep = min(itertools.combinations(range(m), n), key=lambda keep: sum(off(i, self.down[j]) for i, j in enumerate(keep)) + ALIGN_S * (sum(range(m - n, m)) - sum(keep)))
            for j in set(range(m)) - set(keep):
                self._over(self.down[j], g, t)
            self.down = [self.down[j] for j in keep]

    def name(self, on_map: dict[str, list[float]]) -> None:
        """Say which enemy each death is, all of them together."""
        named = [d for d in self.down if d.frames >= ROLL_HOLD][: len(self.enemies)]
        if not named:
            return

        def fit(d: Down, hero: str) -> float:
            # how much more this portrait looks like him than a dead portrait usually does
            score = d.like.get(hero, 0.0) / d.looks - self.usual.get(hero, 0.0) / self.looks if d.looks else 0.0
            times = on_map.get(hero) or []
            if sum(at > d.t + ON_MAP_AFTER[0] for at in times) >= ON_MAP_AFTER[1]:
                return score - 20.0
            before = [at for at in times if at <= d.t + ON_MAP_AFTER[0]]
            gap = d.t - max(before) if before else math.inf
            return score + next((gain for within, gain in LEFT_MAP if gap <= within), 0.0)

        table = [[fit(d, h) for h in self.enemies] for d in named]
        best: dict[tuple[int, int], float] = {}  # (death, hero) -> the best total of any way of naming them all that pairs these two
        for pick in itertools.permutations(range(len(self.enemies)), len(named)):
            total = sum(table[i][h] for i, h in enumerate(pick))
            for i, h in enumerate(pick):
                best[i, h] = max(best.get((i, h), -math.inf), total)
        for i, d in enumerate(named):
            ranked = sorted(((best[i, h], h) for h in range(len(self.enemies))), reverse=True)
            d.who = self.enemies[ranked[0][1]]
            lead = ranked[0][0] - ranked[1][0] if len(ranked) > 1 else 9.0
            d.conf = 0.9 if lead >= 1.5 else 0.7 if lead >= 0.5 else 0.5

    def dead(self) -> dict[str, Down]:
        """Hero -> his death, for each death worth reporting."""
        return {d.who: d for d in [*self.down, *self.mates.values()] if d.who and d.shown()}


class Fuser:
    """Carries what is known from tick to tick of one match."""

    def __init__(self, video_id: str, match: int, roster: dict, sites: dict[str, tuple[float, float]], kinds: dict[str, str] | None = None):
        self.video_id, self.match, self.sites = video_id, match, sites
        self.kinds = kinds or {}  # place -> tower, base, camp, buff, river
        names = [(Team.ALLY, h) for h in roster.get("ally") or []] + [(Team.ENEMY, h) for h in roster.get("enemy") or []]
        self.slots = {(team, hero): i if team is Team.ALLY else 5 + i - len(roster.get("ally") or []) for i, (team, hero) in enumerate(names)}
        self.by_name = {(team, _plain(hero)): slot for (team, hero), slot in self.slots.items()}
        self.me = self.by_name.get((Team.ALLY, _plain(roster.get("me") or "")))
        self.seen: dict[int, tuple[float, float, float, float]] = {}  # slot -> (video t, x, y, conf)
        self.pending: dict[int, tuple[float, float, float, float]] = {}  # a sighting far from the last one, waiting to be seen again
        self.missing: set[int] = set()
        self.on_lane: dict[str, Counter] = {hero: Counter() for (team, hero) in self.slots if team is Team.ENEMY}  # enemy -> lane -> whole seconds of the laning phase he was seen on it
        self.counted = -1  # the last whole game second counted into `on_lane`
        self.sightings: dict[int, deque[float]] = {}  # slot -> the video times of its last sightings on the map
        self.roll: Roll | None = None  # who is dead, when the video has a deaths.json
        self.site: dict[str, tuple[str, float]] = {}  # last reading of a place and when
        self.icons: dict[str, Counter] = {}  # river pit -> how often each of the two icons was read there
        self.run: dict[str, tuple[str, int, float]] = {}  # a place's current run of equal readings: value, length, start (game s)
        self.stable: dict[str, str] = {}  # the state a place has settled in
        self.fallen: dict[str, float] = {}  # tower -> game time it fell
        self.taken: dict[str, float] = {}  # camp or buff -> game time it was taken, while it stays away
        self.count: dict[str, Countdown] = {}  # the countdown beside a camp or a pit
        self.lanes: dict[str, tuple[float, list[float], list[float]]] = {}
        self.events: list[Event] = []
        self.income = Income()  # fed every HUD reading, not only the ones a state is made at
        self.unknown = 0  # heroes the minimap reader named that are not in the roster
        self.shown = False

    def event(self, kind: EventType, g: float, t: float, **kw) -> None:
        self.events.append(Event(type=kind, game_time_s=round(g, 2), video_time_s=t, **kw))

    def minimap(self, f: dict) -> None:
        """Take in one frame of minimap.json."""
        t, g = f["t"], f["g"]
        self.shown = bool(f.get("ok"))
        if not self.shown:
            return
        marks: dict[int, list[tuple[float, float, float]]] = {}  # the reader can name one hero at several places in a frame
        for h in f.get("heroes") or []:
            slot = self.me if h["team"] == "self" else self.by_name.get((Team(h["team"]), _plain(h["hero"])))
            if slot is None:
                self.unknown += 1
                continue
            marks.setdefault(slot, []).append((h["x"], h["y"], min(h.get("conf", 0.5), h.get("hero_conf", 0.5))))
        for slot, at in marks.items():
            last = self.seen.get(slot)
            tracked = last is not None and t - last[0] <= TRACK_S
            x, y, conf = min(at, key=lambda m: math.dist(m[:2], last[1:3])) if tracked else max(at, key=lambda m: m[2])
            if tracked and math.dist((x, y), last[1:3]) > JUMP:  # across the map in a second or two: a recall, or the reader's mistake
                held = self.pending.get(slot)
                if not (held and t - held[0] <= TRACK_S and math.dist((x, y), held[1:3]) <= CONFIRM):
                    self.pending[slot] = (t, x, y, conf)
                    continue
            self.pending.pop(slot, None)
            self.seen[slot] = (t, x, y, conf)
            self.sightings.setdefault(slot, deque(maxlen=12)).append(t)
            if slot in self.missing:
                self.missing.discard(slot)
                self.event(EventType.ENEMY_SPOTTED, g, t, team=Team.ENEMY, actors=[slot], pos=self.pos(slot), sources=["minimap"])
        for name, v in (f.get("sites") or {}).items():
            if v is None:
                continue
            self.site[name] = (v, t)
            if ":" in v:
                self.icons.setdefault(name, Counter())[v.split(":")[0]] += 1
            was = self.run.get(name)
            self.run[name] = (v, was[1] + 1, was[2]) if was and was[0] == v else (v, 1, g)
            value, n, since = self.run[name]
            kind = self.kinds.get(name, "tower")
            if kind in ("tower", "base"):
                if value == "down" and n >= FALL_N and name not in self.fallen:
                    self.fallen[name] = since
                    self.event(EventType.TOWER_DESTROYED, since, t, team=Team(name.split("_")[0]), detail={"tower": name}, sources=["minimap"])
            elif n >= TAKEN_N and self.stable.get(name) != value:
                before, self.stable[name] = self.stable.get(name), value
                if kind in ("camp", "buff"):
                    self.taken.pop(name, None)
                    if value == "down" and before is not None:
                        self.taken[name] = since
                if before is None:
                    continue
                if kind == "river":
                    gone = value.endswith(":away")
                    self.event(EventType.OBJECTIVE_TAKEN if gone else EventType.OBJECTIVE_SPAWNED, since, t, detail={"pit": name, "icon": self.icon(name)}, sources=["minimap"])
                elif value == "down":
                    self.event(EventType.CAMP_TAKEN, since, t, detail={"camp": name}, sources=["minimap"])
        for name, v in (f.get("count") or {}).items():
            self.count.setdefault(name, Countdown()).read(int(v), g)
        for lane, dots in (f.get("lanes") or {}).items():
            if dots["ally"] or dots["enemy"]:
                self.lanes[lane] = (t, dots["ally"], dots["enemy"])

    def icon(self, pit: str) -> str:
        """Which river monster a pit holds: what most readings so far say. One odd reading in a game does not move the monster."""
        return self.icons[pit].most_common(1)[0][0]

    def kill(self, team: Team, g: float, t: float, source: str, actor: int | None = None, victim: int | None = None) -> None:
        """A kill for `team`. The score and the player's own K/D/A both show the player's kills and deaths:
        the two readings of one kill, at most `SAME_KILL_S` apart, make one event."""
        for e in reversed(self.events):
            if g - e.game_time_s > SAME_KILL_S:
                break
            if e.type is EventType.KILL and e.team is team and source not in e.sources and abs(e.game_time_s - g) <= SAME_KILL_S:
                e.sources.append(source)
                e.actors = e.actors or ([actor] if actor is not None else [])
                e.victim = e.victim if e.victim is not None else victim
                return
        self.event(EventType.KILL, g, t, team=team, actors=[actor] if actor is not None else [], victim=victim, sources=[source])

    def portraits(self, f: dict) -> None:
        """Take in one frame of deaths.json: who the game shows as dead."""
        if self.roll is not None:
            on_map = {hero: list(self.sightings.get(slot, ())) for (team, hero), slot in self.slots.items() if team is Team.ENEMY}
            self.roll.feed(f | {"g": f["g"] % 1e5}, self.shown and f.get("on", True), on_map)  # read only while the minimap is up and nothing covers the portraits

    def hud_change(self, c: dict) -> None:
        """Take in one entry of hud.json's `changes`: a kill somewhere, or the player's own kill, death or assist."""
        g, t = c["game_s"], c["t"]
        a, b = c["from"], c["to"]
        if c["field"] == "score":
            for team, i in ((Team.ALLY, 0), (Team.ENEMY, 1)):
                for _ in range(max(0, b[i] - a[i])):
                    self.kill(team, g, t, "hud.score")
        elif c["field"] == "kda" and self.me is not None:
            for _ in range(max(0, b[0] - a[0])):
                self.kill(Team.ALLY, g, t, "hud.kda", actor=self.me)
            for _ in range(max(0, b[1] - a[1])):
                self.kill(Team.ENEMY, g, t, "hud.kda", victim=self.me)
            for _ in range(max(0, b[2] - a[2])):
                self.event(EventType.ASSIST, g, t, team=Team.ALLY, actors=[self.me], sources=["hud.kda"])

    def pos(self, slot: int, now: float | None = None) -> Pos | None:
        if slot not in self.seen:
            return None
        _, x, y, _ = self.seen[slot]
        return Pos(x=min(1.0, max(0.0, round(x, 3))), y=min(1.0, max(0.0, round(1 - y, 3))), zone=_zone(x, y, self.sites))

    def state(self, t: float, clean: dict, respawn: tuple[float, float | None] | None, cooldowns: dict[str, float]) -> GameState:
        """The state at video time `t`, from what has been taken in so far. `respawn`: the player is dead, since this video time and for this many seconds (None: for how long was not read)."""
        g = clean["game_s"]
        heroes = []
        dead = self.roll.dead() if self.roll else {}
        rolled = self.roll is not None and self.roll.read_g is not None and 0 <= g - self.roll.read_g <= FRESH_S  # the portraits were read just now
        back_for: dict[str, float] = {}
        for (team, hero), slot in sorted(self.slots.items(), key=lambda kv: kv[1]):
            h = HeroState(slot=slot, team=team, hero=hero, is_self=slot == self.me)
            down = dead.get(hero) if slot != self.me else None
            back = self.roll.back.get(hero) if self.roll else None
            if down is not None:
                h.alive = Obs(v=False, conf=down.conf, state=Vis.SEEN, age_s=round(max(0.0, g - down.g), 1), src="hud.portraits")
                if down.zero is not None:
                    h.respawn_in_s = Obs(v=round(max(0.0, down.zero - g), 1), conf=0.8, state=Vis.INFERRED, age_s=0, src="hud.portraits")
            elif rolled and slot != self.me:
                h.alive = Obs(v=True, conf=0.8, state=Vis.SEEN, age_s=round(g - self.roll.read_g, 1), src="hud.portraits")
                if back and (slot not in self.seen or self.seen[slot][0] < back[1]) and 0 <= g - back[0] <= RECENT_S:
                    back_for[str(slot)] = round(g - back[0], 1)  # back from the dead and not seen since: he set out from his base
            if slot in self.seen:
                at, _, _, conf = self.seen[slot]
                h.pos = _obs(self.pos(slot), conf, t - at, "minimap")
                if team is Team.ENEMY and down is None and t - max(at, back[1] if back else at) >= MISSING_S and slot not in self.missing:
                    self.missing.add(slot)
                    self.event(EventType.ENEMY_MISSING, g, t, team=Team.ENEMY, actors=[slot], pos=self.pos(slot), detail={"unseen_s": round(t - at, 1)}, sources=["minimap"])
            if slot == self.me:
                if clean.get("kda"):
                    h.kda = Obs(v=tuple(clean["kda"]), conf=0.9, state=Vis.SEEN, age_s=0, src="hud")
                if clean.get("gold") is not None:
                    h.gold = Obs(v=clean["gold"], conf=0.9, state=Vis.SEEN, age_s=0, src="hud")
                h.alive = Obs(v=respawn is None, conf=0.9, state=Vis.SEEN, age_s=0, src="timers")
                if respawn and respawn[1] is not None:
                    h.respawn_in_s = Obs(v=round(max(0.0, respawn[1] - (t - respawn[0])), 1), conf=0.8, state=Vis.INFERRED, age_s=round(t - respawn[0], 1), src="timers")
            heroes.append(h)

        towers, camps, objectives, low = [], [], [], []
        for name, (v, at) in self.site.items():
            age = t - at
            left = self.count[name].left(g) if name in self.count else None
            read = round(g - self.count[name].line[1], 1) if left is not None else 0.0
            kind = self.kinds.get(name, "tower")
            if kind == "river":
                stable = self.stable.get(name, v).endswith(":alive")
                o = Objective(kind=f"{name}:{self.icon(name)}", alive=_obs(stable, 0.8, age, "minimap"))
                if left is not None and left > 0 and not stable:
                    o.spawn_in_s = Obs(v=round(left, 1), conf=0.8, state=Vis.INFERRED, age_s=read, src="minimap.countdown")
                objectives.append(o)
            elif kind in ("camp", "buff"):
                up = self.stable.get(name, v) == "up"
                c = Camp(id=name, alive=_obs(up, 0.8, age, "minimap"))
                if left is not None and left > 0 and not up:
                    c.respawn_in_s = Obs(v=round(left, 1), conf=0.8, state=Vis.INFERRED, age_s=read, src="minimap.countdown")
                elif not up:  # no countdown on the map: when the game's own rule has it back
                    due = None
                    if g < CAMPS_FIRST_S:
                        due = CAMPS_FIRST_S
                    elif name in self.taken and name.startswith("ally"):  # only on the player's side: the map shows an enemy camp gone when someone next looks, not when it went
                        due = self.taken[name] + (BUFF_BACK_S if kind == "buff" else CAMP_BACK_S)
                    if due is not None and due - g > -BACK_LATE_S and g - self.taken.get(name, -BACK_SURE_S) >= BACK_SURE_S:
                        c.respawn_in_s = Obs(v=round(max(0.0, due - g), 1), conf=0.6, state=Vis.INFERRED, age_s=round(g - self.taken.get(name, 0.0), 1), src="rule.respawn")
                camps.append(c)
            else:
                team, lane, tier = _tower(name)
                towers.append(Tower(team=team, lane=lane, tier=tier, alive=_obs(name not in self.fallen, 0.9, age, "minimap")))
                if v == "low" and name not in self.fallen:
                    low.append(name)
        lanes = []
        for lane, (at, ally, enemy) in self.lanes.items():
            if t - at > LANE_S:
                continue
            ends = ([max(ally)] if ally else []) + ([min(enemy)] if enemy else [])
            lanes.append(
                LaneState(
                    lane=Lane(lane),
                    front=_obs(round(sum(ends) / len(ends), 3), MINION_CONF, t - at, "minimap.minions"),
                    ally_minions=_obs(len(ally), MINION_CONF, t - at, "minimap.minions"),
                    enemy_minions=_obs(len(enemy), MINION_CONF, t - at, "minimap.minions"),
                )
            )
        derived: dict = {"minimap_shown": self.shown}
        if ROLES_FROM_S <= g < ROLES_UNTIL_S and int(g) != self.counted:
            self.counted = int(g)
            for h in heroes:
                lane = _lane_of(h.pos.v.zone) if h.team is Team.ENEMY and h.alive.v is not False and h.pos.v and h.pos.state is Vis.SEEN else None
                if lane:
                    self.on_lane[h.hero][lane] += 1
        roles = _roles(self.on_lane)
        if roles:
            derived["enemy_roles"] = roles  # worked out, not read: which enemy holds the middle lane and which the jungle
        gone = [{"hero": hero, "unseen_s": round(t - self.seen[s][0], 1)} for (team, hero), s in self.slots.items() if s in self.missing and hero not in dead]
        if back_for:
            derived["back_for_s"] = back_for
        if self.roll:
            died = {str(slot): n for (team, hero), slot in self.slots.items() if slot != self.me and (n := self.roll.died[hero] + (hero in dead))}
            if died:
                derived["died"] = died  # the deaths followed so far, the one he is in included. The player's own are in his K/D/A
        if rolled:
            ours = sum(team is Team.ALLY for (team, hero) in self.slots if hero in dead) + (respawn is not None)
            derived["alive_count"] = {"ally": 5 - ours, "enemy": 5 - sum(team is Team.ENEMY for (team, hero) in self.slots if hero in dead)}
        if gone:
            derived["enemies_missing"] = gone
        if low:
            derived["towers_low"] = low
        if cooldowns:
            derived["cooldowns_s"] = cooldowns
        income = self.income.at(g)
        if income:
            derived["income"] = income
        score = clean.get("score")
        return GameState(
            video_id=self.video_id,
            match_id=str(self.match),
            video_time_s=t,
            game_time_s=Obs(v=g, conf=0.95, state=Vis.SEEN, age_s=0, src="hud.clock"),
            pov=Pov(layout="player", self_slot=self.me),
            score=Score(ally_kills=Obs(v=score[0], conf=0.9, state=Vis.SEEN, age_s=0, src="hud"), enemy_kills=Obs(v=score[1], conf=0.9, state=Vis.SEEN, age_s=0, src="hud")) if score else Score(),
            heroes=heroes,
            me=SelfState(gold=Obs(v=clean["gold"], conf=0.9, state=Vis.SEEN, age_s=0, src="hud")) if clean.get("gold") is not None else None,
            map=MapState(towers=towers, lanes=lanes, camps=camps, objectives=objectives),
            recent_events=sorted((e.model_copy(deep=True) for e in self.events if g - RECENT_S <= e.game_time_s <= g), key=lambda e: e.game_time_s),
            derived=derived,
        )


def _read(folder: Path, name: str) -> dict | None:
    p = folder / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _cooldowns(timers: dict | None, t: float) -> dict[str, float]:
    """Seconds left on each cooldown the HUD shows at video time `t`. Zones are numbered left to right:
    which button is which skill is not established."""
    out = {}
    zones = sorted((z for z in (timers or {}).get("zones") or [] if z.get("kind") == "cooldown"), key=lambda z: z["x"])
    for i, z in enumerate(zones):
        for c in z["countdowns"]:
            if c["video_first"] <= t <= c["video_last"]:
                out[f"zone{i + 1}"] = round(max(0.0, c["v_first"] - (t - c["video_first"])), 1)
                break
    return out


def build(video_id: str, every: float = 1.0) -> list[GameState]:
    """Every state of a video, `every` seconds of video apart, in time order."""
    return fuse(video_id, every)[0]


def fuse(video_id: str, every: float = 1.0) -> tuple[list[GameState], list[Event]]:
    """The states of a video and every event found in it, as it stood at the end."""
    from .minimap.layers import SITES  # here: it loads the picture libraries

    folder = library.video_dir(video_id)
    hud, mm, timers, deaths = _read(folder, "hud.json"), _read(folder, "minimap.json"), _read(folder, "timers.json"), _read(folder, "deaths.json")
    looks = sorted((deaths or {}).get("frames") or [], key=lambda f: f["t"])
    d = 0
    if hud is None:
        raise FileNotFoundError(f"{video_id}: no hud.json; run `hok hud {video_id}` first")
    roster = (library.load(video_id).stages.get("roster") and library.load(video_id).stages["roster"].outputs) or {}
    sites = {s.name: (s.x, s.y) for s in SITES}
    kinds = {s.name: s.kind for s in SITES}
    frames = sorted((mm or {}).get("frames") or [], key=lambda f: f["t"])
    changes = sorted(hud.get("changes") or [], key=lambda c: c["t"])
    respawns = [(r["first_seen_t"], r["back_at_t"], r["seconds"]) for r in ((timers or {}).get("own_respawn") or {}).get("respawns") or []]
    out: list[GameState] = []
    fusers: dict[int, Fuser] = {}
    i = j = 0
    step = max(1, round(every * hud["fps"]))
    for k, f in enumerate(hud["frames"]):
        clean = f.get("clean") or {}
        m = clean.get("match")
        if m is None or clean.get("game_s") is None:
            continue
        if m not in fusers:
            fusers[m] = Fuser(video_id, m, roster, sites, kinds)
            if deaths:
                read_share = max(((deaths.get("rows") or {}).get("found") or {}).get("number_read") or [1.0])
                fusers[m].roll = Roll(deaths["enemies"], deaths["allies"], (deaths.get("allies_from") or {}).get("from") == "the portraits", read_share >= NUMBERS_OK)
        fu = fusers[m]
        t = f["t"]
        fu.income.read(clean["game_s"], clean.get("gold"))
        while i < len(frames) and frames[i]["t"] <= t:
            if frames[i].get("m") == m:
                fu.minimap(frames[i])
            i += 1
        while d < len(looks) and looks[d]["t"] <= t:  # after the minimap of the moment: it says whether the portraits are on screen
            if int(looks[d]["g"] // 1e5) + 1 == m:
                fu.portraits(looks[d])
            d += 1
        while j < len(changes) and changes[j]["t"] <= t:
            if changes[j].get("match") == m:
                fu.hud_change(changes[j])
            j += 1
        if k % step:
            continue
        dead = next(((first, secs) for first, back, secs in respawns if first <= t < back), None)
        out.append(fu.state(t, clean, dead, _cooldowns(timers, t)))
    return out, sorted((e for fu in fusers.values() for e in fu.events), key=lambda e: e.video_time_s)


def run(video_id: str, every: float = 1.0) -> dict:
    """Write state.jsonl and say what is in it."""
    states, found = fuse(video_id, every)
    path = library.video_dir(video_id) / STORE
    with path.open("w", encoding="utf-8") as f:
        for s in states:
            f.write(s.model_dump_json(exclude_defaults=True) + "\n")  # reads back as the same state: a field left out is at its default
    events = Counter(e.type.value for e in found)
    out = {"file": STORE, "states": len(states), "every_s": every, "matches": len({s.match_id for s in states}), "events": dict(events), "bytes": path.stat().st_size}
    out["deaths_read"] = sum("alive_count" in s.derived for s in states)  # states that say who is dead: none when `hok dead` was not run
    library.mark_stage(library.load(video_id), "state", {"every": every}, out)
    return out


def _clock(g: float) -> str:
    return f"{int(g // 60)}:{int(g % 60):02d}"


def brief(s: GameState) -> dict:
    """The same state in a few lines, for a reader that pays for every word: what is known, and how old it is."""

    back_for = s.derived.get("back_for_s") or {}
    died = s.derived.get("died") or {}
    role = {hero: r for r, hero in (s.derived.get("enemy_roles") or {}).items()}  # read: who was seen holding which lane
    guessed = set()  # ...and until that is clear, who usually plays there by the game's own hero list: there from the first second
    for r, name in H.usual(tuple(h.hero for h in s.heroes if h.team is Team.ENEMY)).items():
        if r not in role.values() and name not in role:
            role[name] = r
            guessed.add(name)

    def hero(h: HeroState) -> dict:
        d: dict = {"hero": h.hero}
        if h.team is Team.ENEMY and h.hero in role:
            d["role"] = role[h.hero]
            if h.hero in guessed:
                d["role_by"] = "usual"
        if str(h.slot) in died:
            d["died"] = died[str(h.slot)]
        if h.alive.v is False and not h.is_self:  # dead: where he was last seen no longer says anything
            d["dead"] = True
            if h.respawn_in_s.v is not None:
                d["respawn_in_s"] = h.respawn_in_s.v
            if h.alive.conf < SURE:
                d["sure"] = False  # that one of his side is dead is read off the row; that it is he is the weaker part
        elif str(h.slot) in back_for:
            d |= {"pos": None, "revived_s": back_for[str(h.slot)]}
        elif h.pos.v:
            d["pos"] = [h.pos.v.x, h.pos.v.y]
            d["zone"] = label(h.pos.v.zone or area(h.pos.v.x, h.pos.v.y))
            if h.pos.state is not Vis.SEEN:
                d["unseen_s"] = h.pos.age_s
        else:
            d["pos"] = None
        return d

    me = next((h for h in s.heroes if h.is_self), None)
    out: dict = {"game_time": _clock(s.game_time_s.v or 0), "score": {"ally": s.score.ally_kills.v, "enemy": s.score.enemy_kills.v}}
    if s.derived.get("alive_count"):
        out["alive_count"] = s.derived["alive_count"]
    if me:
        out["me"] = hero(me) | {"kda": list(me.kda.v) if me.kda.v else None, "gold": me.gold.v, "alive": me.alive.v}
        income = s.derived.get("income") or {}
        if "since_s" not in income:  # a sum that does not start with the game would read as a poor game
            out["me"] |= {k: income[v] for k, v in (("earned", "earned"), ("gold_per_min", "per_min"), ("gold_last_min", "last_min")) if v in income}
        if me.respawn_in_s.v is not None:
            out["me"]["respawn_in_s"] = me.respawn_in_s.v
    out["allies"] = [hero(h) for h in s.heroes if h.team is Team.ALLY and not h.is_self]
    out["enemies"] = [hero(h) for h in s.heroes if h.team is Team.ENEMY]
    name = {(t.team, t.lane, t.tier): f"{t.team.value}_{t.lane.value if t.lane else 'base'}{'' if t.lane is None else '_' + str(t.tier)}" for t in s.map.towers}
    out["towers_down"] = [name[t.team, t.lane, t.tier] for t in s.map.towers if t.alive.v is False]
    if s.game_time_s.v is not None and s.game_time_s.v < TOWERS_PROTECTED_S:
        out["towers_protected_s"] = int(TOWERS_PROTECTED_S - s.game_time_s.v)  # hitting one now is not worth a call
    lead = {}
    if s.score.ally_kills.v is not None and s.score.enemy_kills.v is not None:
        lead["kills"] = s.score.ally_kills.v - s.score.enemy_kills.v
    if s.map.towers:
        lead["towers"] = sum(t.alive.v is False and t.lane is not None for t in s.map.towers if t.team is Team.ENEMY) - sum(t.alive.v is False and t.lane is not None for t in s.map.towers if t.team is Team.ALLY)
    if lead:
        out["lead"] = lead  # above zero: the player's side is ahead by that many
    if s.derived.get("towers_low"):
        out["towers_low"] = s.derived["towers_low"]
    out["camps_up"] = [label(c.id) for c in s.map.camps if c.alive.v]
    for key, src in (("camps_back_in_s", "minimap.countdown"), ("camps_back_est_s", "rule.respawn")):  # read off the map's own countdown; reckoned from when it was taken
        back = {label(c.id): c.respawn_in_s.v for c in s.map.camps if c.respawn_in_s.v is not None and c.respawn_in_s.src == src}
        if back:
            out[key] = back
    out["river"] = {}
    for o in s.map.objectives:
        pit, _, icon = o.kind.partition(":")
        known = RIVER.get(icon, pit)
        out["river"][pit if known in out["river"] else known] = {"pit": pit, "state": "alive" if o.alive.v else (f"in {o.spawn_in_s.v:g} s" if o.spawn_in_s.v is not None else "away")}
    tyrant = (out["river"].get(RIVER["beast"]) or {}).get("pit") or {"river_top": "river_bot", "river_bot": "river_top"}.get((out["river"].get(RIVER["dragon"]) or {}).get("pit"))
    if tyrant:  # the marksmen's lane is the one beside the Tyrant
        out["lane_names"] = dict(zip(("top", "bot") if tyrant == "river_top" else ("bot", "top"), LANE_NAMES))
    if s.map.lanes:
        out["lanes"] = {x.lane.value: {"front": x.front.v, "ally_groups": x.ally_minions.v, "enemy_groups": x.enemy_minions.v} for x in s.map.lanes}
    g = s.game_time_s.v or 0.0
    ago = (g - WAVE_FIRST_S) % WAVE_EVERY_S
    if g >= WAVE_FIRST_S:
        out["wave"] = {"left_s_ago": round(ago), "next_in_s": round(WAVE_EVERY_S - ago), "at_mid_lane_in_s": round(WAVE_WALK_S - ago if ago < WAVE_WALK_S else WAVE_EVERY_S - ago + WAVE_WALK_S)}
    else:
        out["wave"] = {"next_in_s": round(WAVE_FIRST_S - g), "at_mid_lane_in_s": round(WAVE_FIRST_S - g + WAVE_WALK_S)}
    if me and (me.pos.v or me.alive.v is False):
        mine = _places()["ally_base"] if me.alive.v is False else (me.pos.v.x, me.pos.v.y)  # a dead player sets out from his base
        others = [(h, (h.pos.v.x, h.pos.v.y)) for h in s.heroes if not h.is_self and h.alive.v is not False and h.pos.v and h.pos.age_s <= 5]

        def at(point, team, reach=AT_SOURCE) -> list[str]:
            return [h.hero for h, where in others if h.team is team and math.dist(where, point) <= reach]

        if me.alive.v is not False and me.pos.age_s <= FRESH_S:
            out["near_me"] = {"allies": at(mine, Team.ALLY, AROUND), "enemies": at(mine, Team.ENEMY, AROUND)}
        if "near_me" in out:
            friends, foes = ([(h, where) for h, where in others if h.team is team and math.dist(where, mine) <= FIGHT] for team in (Team.ALLY, Team.ENEMY))
            if min(len(friends) + 1, len(foes)) >= FIGHT_SIDE and len(friends) + 1 + len(foes) >= FIGHT_ALL:
                centre = tuple(statistics.fmean(where[k] for _, where in foes) for k in (0, 1))  # where the enemies stand, taken together
                who = lambda h: {"hero": h.hero} | ({"class": H.classes(h.hero)} if H.classes(h.hero) else {})  # noqa: E731
                out["fight"] = {
                    "allies": len(friends) + 1,
                    "enemies": len(foes),
                    "front": [who(h) for h, where in sorted(friends, key=lambda x: math.dist(x[1], centre)) if math.dist(where, centre) < math.dist(mine, centre) - AHEAD],  # the allies between him and them, the foremost first; none, and he is the foremost himself
                    "enemies_near": [who(h) | {"walk_s": round(math.dist(where, mine) / WALK)} for h, where in sorted(foes, key=lambda x: math.dist(x[1], mine))],  # the nearest to him first
                    "unseen": [who(h) | ({"unseen_s": h.pos.age_s} if h.pos.v else {}) for h in s.heroes if h.team is Team.ENEMY and h.alive.v is not False and not (h.pos.v and h.pos.age_s <= 5)],  # alive and out of sight: they can come from any side
                }
        watch = []
        for h in sorted((h for h in s.heroes if h.team is Team.ENEMY and h.hero in role), key=lambda h: role[h.hero]):  # the jungler first
            d = {k: v for k, v in hero(h).items() if k != "pos" or v is None}
            if H.classes(h.hero):
                d["class"] = H.classes(h.hero)  # the game's own list: a 刺客 is the one who comes for the back line
            if me.alive.v is not False and h.alive.v is not False and h.pos.v and str(h.slot) not in back_for:
                d["walk_to_me_s"] = round(math.dist(mine, (h.pos.v.x, h.pos.v.y)) / WALK)  # from where he was last seen
            watch.append(d)
        if watch:
            out["watch"] = watch
        found = []
        for c in s.map.camps:
            wait = 0.0 if c.alive.v else c.respawn_in_s.v
            if wait is not None and c.id in _places():
                found.append((label(c.id), _places()[c.id], wait))
        for x in s.map.lanes:
            if x.front.v is not None:
                found.append((f"wave_{x.lane.value}", _along(x.lane.value, x.front.v), 0.0))
        farm = []
        for what, where, wait in found:
            walk = math.dist(mine, where) / WALK
            d: dict = {"what": what, "walk_s": round(walk)}
            if wait > 0:
                d["back_in_s"] = round(wait)
            d |= {k: v for k, v in (("allies", at(where, Team.ALLY)), ("enemies", at(where, Team.ENEMY))) if v}
            farm.append((max(walk, wait), d))
        if farm:
            out["farm"] = [d for _, d in sorted(farm, key=lambda x: x[0])[:FARM_N]]  # soonest first: the longer of the walk and the wait
    if s.derived.get("cooldowns_s"):
        out["cooldowns_s"] = s.derived["cooldowns_s"]
    by_slot = {h.slot: h.hero for h in s.heroes}
    events = []
    for e in sorted(s.recent_events, key=lambda e: e.game_time_s):
        who = ", ".join(str(by_slot.get(a)) for a in e.actors)
        if e.type in (EventType.ENEMY_MISSING, EventType.ENEMY_SPOTTED):
            said = f"{who} {'off the map' if e.type is EventType.ENEMY_MISSING else 'back on the map'}"
        elif e.type in (EventType.KILL, EventType.ASSIST):
            said = f"{e.team.value} {e.type.value}" + (f" by {who}" if who else "") + (f", {by_slot.get(e.victim)} died" if e.victim is not None else "")
        else:
            what = RIVER.get(e.detail.get("icon")) or label(e.detail.get("tower") or e.detail.get("camp") or e.detail.get("pit") or "")
            said = f"{what} {e.type.value.split('_')[-1]}"
        events.append(f"{_clock(e.game_time_s)} {said}")
    out["last_minute"] = events
    out["minimap_shown"] = s.derived.get("minimap_shown", False)
    return out


@functools.cache
def _places() -> dict[str, tuple[float, float]]:
    return {name: (x["x"], x["y"]) for name, x in sites_pov().items()}


@functools.cache
def _paths() -> dict[str, list[list[float]]]:
    return lanes_pov()


def _along(lane: str, part: float) -> tuple[float, float]:
    """The place on the map that lies `part` of the way along a lane, 0 at the player's base and 1 at the enemy's."""
    path = _paths()[lane]
    legs = [math.dist(a, b) for a, b in itertools.pairwise(path)]
    left = max(0.0, min(1.0, part)) * sum(legs)
    for (a, b), leg in zip(itertools.pairwise(path), legs, strict=True):
        if left <= leg and leg > 0:
            return (a[0] + (b[0] - a[0]) * left / leg, a[1] + (b[1] - a[1]) * left / leg)
        left -= leg
    return (path[-1][0], path[-1][1])


def at(states: list[GameState], game_s: float, match: str | None = None) -> GameState | None:
    """The state nearest a game time."""
    pool = [s for s in states if match is None or s.match_id == match]
    return min(pool, key=lambda s: abs((s.game_time_s.v or 0) - game_s)) if pool else None
