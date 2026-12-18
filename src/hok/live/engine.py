"""The readers, a picture at a time: live use's engine.

The recorded pipeline reads a whole file and settles some things with hindsight. Here the
same readers get one picture of the screen twice a second, and a state comes out once a
second, made from that picture and the ones before it and from nothing later:

    engine = Engine(Profile.of_video("mine_1a2b3c4d"))
    state = engine.feed(seconds, picture)      # None, or {"t", "g", "m", "s": the short form}

Where the HUD sits is not searched for as the game runs. It comes from a `Profile`: the
places the recorded pipeline found in a recording of the same screen. The first game on a
new device is therefore recorded and read the usual way, and coached from the second on.

What the recorded pipeline does with hindsight, and what is done here instead:

- Game time is fitted to the whole video there. Here it is the clock on screen plus the
  part of a second since it last stepped, kept from reading to reading (`Clock`); a live
  game runs at the speed of the wall clock.
- Kills and K/D/A are cleaned over the whole game there. Here a new value counts once it
  has been read twice running (`Rising`).
- A gold reading that is a digit slip is dropped by its neighbours on both sides. Here a
  reading waits a second and a half for the ones after it (`Gold`), so the gold of a
  state is that much old.
- The clean map the places are compared with is the median of the whole game there. Here
  it is the median of the game so far, and until twenty seconds of it have been seen no
  place is read (`MapStream`).
- A tower's reading counts only between two frames that showed its place. Here the
  towers are read a second late for that.
- Whether a panel covers the portraits, and whether a teammate's portrait has gone grey,
  is judged against the usual look of the portraits over the whole game there, and over
  the game so far here (`PortraitStream`).
- Whose portrait each place of the teammates' row holds is settled once forty pictures
  have shown the row with nobody dead; until then nobody's death is followed.
- The ten heroes are read off the loading screen as it is shown (`Engine._lobby`), each
  seat by the vote of every look at it: one look got a hero wrong in 1 of 48 on the first
  sample game (as the screen faded), and left one unread in 10. A game joined after its
  loading screen has no heroes.

Not read live: the player's own respawn countdown and the cooldowns (the recorded pipeline
finds them by sweeping the whole video with text recognition). The player counts as dead
from the moment his deaths in the K/D/A step up until his own marker is on the minimap
again (in the three sample games it was read in 3 of 159 pictures taken while he was dead,
never twice running, and within 1.5 s of his return in all eight deaths).

    uv run python -m hok.live.engine <video_id> [--from 1:00 --to 4:00]    # a recorded game read this way, beside its state.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, deque
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .. import library
from .. import state as S
from ..frames import Box, read_frames
from ..hud import deaths as D
from ..hud import read as R
from ..hud.layout import Layout

EVERY_S = 0.5  # a picture is taken this often
STATE_EVERY = 2  # and a state made from every second one
CLOCK_SLACK_S = 0.5  # how far a clock reading may be off the others' second and still be the same clock (a picture arrives late by a varying part of a second)
CLOCK_MIN = 3  # readings that agree before the game's time is believed
CLOCK_KEEP = 120  # readings the game's start is reckoned from: the last minute
CLOCK_GAP_S = 10.0  # the clock unread this long: the game is not on screen
NEW_MATCH_S = 5  # a clock this far back is another match
RISE_N = 2  # readings in a row before a new score or K/D/A counts
RISE_MAX = 6  # kills that can come between two readings; more is a misread, or a long gap
FALL_N = 8  # readings in a row of a lower value before the accepted one is given up as a misread
GOLD_LAG = 3  # readings a gold reading waits for, to be judged by the ones after it
GOLD_KEEP = 12
REF_MIN = 20  # minimap pictures before the clean map is made from them
REF_EVERY = 20  # and after how many more it is made again
REF_KEEP = 150  # pictures it is the median of, spread over the game so far
USUAL_MIN = 20  # looks at the portraits before their usual look is known
USUAL_EVERY = 10
USUAL_KEEP = 400
ORDER_N = 40  # looks with nobody dead before the teammates are dealt to their places
LOBBY_S = 1.0  # the loading screen is looked for this often while no game is on screen
LOBBY_OTHER = 5  # seats of a look that differ from the vote so far before it is taken for another game's loading screen
BACK_N = 2  # readings in a row of the player's own marker on the map before he is back
BACK_AFTER_S = 2.0  # the marker is still drawn for a moment as he dies
DOWN_MAX_S = 90.0  # a guard, not a rule of the game: a death is not believed for longer than this without its end being seen


def _scale(box: Box | None, k: float) -> Box | None:
    return tuple(round(v * k) for v in box) if box else None


@dataclass
class Profile:
    """Where the HUD sits on one screen: found in a recording of it by the recorded pipeline, used for every later picture of that screen."""

    size: tuple[int, int]  # the pictures the places were found in
    layout: Layout
    minimap: Box
    rows: D.Rows | None  # the portraits beside the minimap; None when the recording never showed a dead enemy
    numbers: bool  # whether the numbers on the enemies' portraits read well enough there to go by
    source: str  # the recording

    @classmethod
    def of_video(cls, video_id: str) -> Profile:
        from ..hud.layout import layout_for
        from ..minimap.locate import box_for

        meta = library.load(video_id)
        if "hud_layout" not in meta.stages or "minimap_locate" not in meta.stages:
            raise FileNotFoundError(f"{video_id}: its HUD has not been found; run `hok hud {video_id}` and `hok map {video_id}` first")
        deaths = S._read(library.video_dir(video_id), D.STORE)
        rows, numbers = None, True
        if deaths:
            r = deaths["rows"]
            rows = D.Rows([tuple(p) for p in r["enemy"]], r["r_enemy"], [tuple(p) for p in r["ally"]], r["r_ally"], tuple(r["number"]), r.get("found") or {})
            numbers = max((r.get("found") or {}).get("number_read") or [1.0]) >= S.NUMBERS_OK
        return cls((meta.probe.width, meta.probe.height), layout_for(video_id), tuple(box_for(video_id)), rows, numbers, video_id)

    def fit(self, w: int, h: int) -> Profile | None:
        """This profile for pictures of another size: scaled when they have the same shape, None when they do not."""
        if (w, h) == self.size:
            return self
        k = w / self.size[0]
        if abs(h - self.size[1] * k) > 2:
            return None
        lay = self.layout
        rows = self.rows and replace(self.rows, enemy=[(x * k, y * k) for x, y in self.rows.enemy], r_enemy=self.rows.r_enemy * k, ally=[(x * k, y * k) for x, y in self.rows.ally], r_ally=self.rows.r_ally * k)
        return Profile((w, h), replace(lay, clock=_scale(lay.clock, k), score=_scale(lay.score, k), kda=_scale(lay.kda, k), gold=_scale(lay.gold, k)), _scale(self.minimap, k), rows, self.numbers, self.source)


class Readers:
    """The models, loaded once for every game read in this process."""

    def __init__(self) -> None:
        from ..hud.digits import DigitReader
        from ..minimap.reader import MinimapReader

        self.digits, self.minimap = DigitReader(), MinimapReader()
        self.ident = self.minimap.ident


class Clock:
    """Game time from the clock's readings as they come.

    The clock shows whole seconds, so `t - clock` of the readings of one game runs from
    the moment its 0:00 was to a second after it, and their mean less half a second is
    that moment. It is taken over the last minute of readings: one reading a second out
    moves it by little, and a screen that runs a little off the wall clock is followed.
    A reading outside that is a misread, unless the next two agree with it: then the
    picture was cut (the stream stalled, or another match began).
    """

    def __init__(self) -> None:
        self.match = 0
        self.ds: deque[float] = deque(maxlen=CLOCK_KEEP)  # `t - clock` of the readings believed
        self.last: tuple[float, int] | None = None
        self.strays: list[tuple[float, int]] = []

    @staticmethod
    def _follows(a: tuple[float, int], b: tuple[float, int]) -> bool:
        """Can reading `b` come after reading `a` on one clock that runs at the speed of the wall clock?"""
        return b[1] >= a[1] and abs((b[1] - a[1]) - (b[0] - a[0])) <= 1 + CLOCK_SLACK_S

    def _began(self) -> float:
        """Where on `t` this game's 0:00 is."""
        ds = np.array(self.ds)
        return float(ds[np.abs(ds - np.median(ds)) <= 0.75].mean()) - 0.5

    def read(self, t: float, clock: int | None) -> None:
        if clock is None:
            return
        d = t - clock
        if self.ds and abs(d - self._began() - 0.5) <= 0.5 + CLOCK_SLACK_S and self._follows(self.last, (t, clock)):
            self.ds.append(d)
            self.last, self.strays = (t, clock), []
            return
        self.strays = [*self.strays[-2:], (t, clock)]
        if len(self.strays) == 3 and self._follows(self.strays[0], self.strays[1]) and self._follows(self.strays[1], self.strays[2]):
            if self.last is None or self.strays[0][1] < self.last[1] - NEW_MATCH_S:
                self.match += 1  # the first game seen, or a clock that went back: another match
            self.ds = deque((x[0] - x[1] for x in self.strays), maxlen=CLOCK_KEEP)
            self.last, self.strays = self.strays[-1], []

    def at(self, t: float) -> tuple[int, float] | None:
        """(match, game seconds) at `t`; None while no game's clock is being read."""
        if len(self.ds) < CLOCK_MIN or t - self.last[0] > CLOCK_GAP_S:
            return None
        return self.match, max(0.0, t - self._began())


class Rising:
    """A count that only grows (the kills, the K/D/A), cleaned as it comes: a new value counts once it has been read `RISE_N` times running, and one that goes down only when it stays."""

    def __init__(self) -> None:
        self.value: tuple[int, ...] | None = None
        self.before: tuple[int, ...] | None = None
        self.cand: tuple[int, ...] | None = None
        self.n = 0
        self.low: tuple[int, ...] | None = None
        self.low_n = 0

    def read(self, v: tuple[int, ...] | None) -> tuple[int, ...] | None:
        if v is None:
            return self.value
        if v == self.value:
            self.cand, self.n, self.low, self.low_n = None, 0, None, 0
            return self.value
        if self.value is None or (all(a <= b for a, b in zip(self.value, v)) and sum(v) - sum(self.value) <= RISE_MAX):
            self.cand, self.n = (v, self.n + 1) if v == self.cand else (v, 1)
            if self.n >= RISE_N:
                self.before, self.value, self.cand, self.n = self.value, v, None, 0
            return self.value
        self.low, self.low_n = (v, self.low_n + 1) if v == self.low else (v, 1)  # lower than what was accepted, or a leap
        if self.low_n >= FALL_N and (self.before is None or all(a <= b for a, b in zip(self.before, v))):
            self.value, self.low, self.low_n = v, None, 0  # it stayed: what was accepted was the misread
        return self.value


class Gold:
    """The player's unspent gold, each reading judged by the `GOLD_LAG` after it (`hud.read._no_spikes`, on the last few readings)."""

    def __init__(self) -> None:
        self.window: deque[tuple[float, int | None]] = deque(maxlen=GOLD_KEEP)
        self.value: int | None = None  # the newest reading that has been judged and kept

    def read(self, g: float, v: int | None) -> tuple[float, int | None] | None:
        """Take in a reading; gives the reading that has now waited long enough, as (game seconds, value or None when it was dropped)."""
        self.window.append((g, v))
        if len(self.window) <= GOLD_LAG:
            return None
        at, kept = self.window[-1 - GOLD_LAG][0], R._no_spikes([x for _, x in self.window])[-1 - GOLD_LAG]
        if kept is not None:
            self.value = kept
        return at, kept


class HudStream:
    """The clock, score, K/D/A and gold of each picture, cleaned as they come."""

    def __init__(self, layout: Layout, digits) -> None:
        self.layout, self.digits = layout, digits
        self.names = list(layout.boxes())
        self.boxes = [layout.boxes()[n] for n in self.names]
        self.clock = Clock()
        self.match = 0
        self.rise: dict[str, Rising] = {}
        self.gold = Gold()
        self.early: deque[tuple[float, int | None]] = deque(maxlen=CLOCK_MIN + 3)  # the gold read while the clock was not yet believed: the game's first seconds, with the 300 a player starts with
        self.pictures = self.clock_read = 0

    def read(self, t: float, frame: np.ndarray) -> dict | None:
        """What the HUD says at `t`, or None when no game's clock is on screen."""
        got = R.parse(dict(zip(self.names, self.digits.read([frame], self.boxes)[0])), self.layout, frame)
        self.pictures += 1
        self.clock_read += got["clock"].v is not None
        self.clock.read(t, got["clock"].v)
        where = self.clock.at(t)
        if where is None:
            self.early.append((t, got["gold"].v))
            return None
        m, g = where
        judged = []
        if m != self.match:
            self.match, self.rise, self.gold = m, {"score": Rising(), "kda": Rising()}, Gold()
            judged = [self.gold.read(max(0.0, at - (t - g)), v) for at, v in self.early if at - (t - g) >= -0.5]
        self.early.clear()
        changes, now = [], {}
        for k in ("score", "kda"):
            before = self.rise[k].value
            v = got[k].v
            now[k] = self.rise[k].read(tuple(v) if v is not None else None)
            if before is not None and now[k] != before:
                changes.append({"match": m, "t": round(t, 3), "game_s": round(g, 2), "field": k, "from": list(before), "to": list(now[k])})
        judged.append(self.gold.read(g, got["gold"].v))
        return {"t": t, "m": m, "g": g, "score": list(now["score"]) if now["score"] else None, "kda": list(now["kda"]) if now["kda"] else None, "gold": self.gold.value, "judged": [j for j in judged if j], "changes": changes}


class MapStream:
    """The minimap of each picture: avatars, places and minions, as `minimap.layers` reads them over a whole video."""

    def __init__(self, box: Box, readers: Readers, allowed: dict | None) -> None:
        from ..minimap import layers as L

        self.L, self.box, self.readers, self.allowed = L, box, readers, allowed
        self.ref: np.ndarray | None = None
        self.towers = None
        self.sites = L.SITES  # the table for the side this game is seen from, chosen with each clean map (`layers.sites_on`)
        self.kept: list[np.ndarray] = []
        self.stride, self.count, self.ref_at = 1, 0, 0
        self.tower_names = [s.name for s in L.SITES if s.kind == "tower"]
        self.digit_sites = [s for s in L.SITES if s.kind in L.DIGIT_BOX]
        self.digit_box = {s.name: (round((s.x - L.DIGIT_BOX[s.kind][0]) * L.SIDE), round((s.y - L.DIGIT_BOX[s.kind][1]) * L.SIDE), round(2 * L.DIGIT_BOX[s.kind][0] * L.SIDE), round(2 * L.DIGIT_BOX[s.kind][1] * L.SIDE)) for s in self.digit_sites}
        self.held: tuple[dict, set[str]] | None = None  # the towers of the picture before this one, and which of them it showed
        self.seen_before: set[str] = set()  # the towers the picture before that one showed

    def _keep(self, raw: np.ndarray) -> None:
        self.count += 1
        if self.count % self.stride == 0:
            self.kept.append(raw)
            if len(self.kept) > REF_KEEP:
                self.kept, self.stride = self.kept[::2], self.stride * 2
        if len(self.kept) >= REF_MIN and (self.ref is None or self.count - self.ref_at >= REF_EVERY * self.stride):
            self.ref = np.median(np.stack(self.kept), axis=0).astype(np.uint8)
            self.sites = self.L.sites_on(self.ref)
            self.towers, self.ref_at = self.L.TowerIcons(self.ref, self.sites), self.count

    def read(self, t: float, m: int, g: float, frame: np.ndarray) -> dict:
        L = self.L
        x, y, w, h = self.box
        crop = frame[y : y + h, x : x + w]
        raw = cv2.resize(crop, (L.SIDE, L.SIDE), interpolation=cv2.INTER_AREA if w > L.SIDE else cv2.INTER_CUBIC)
        avatars = self.readers.minimap.read([crop], self.allowed)[0]
        self._keep(raw)
        heroes = [{"team": a.team, "hero": a.hero, "x": round(a.cx, 3), "y": round(a.cy, 3), "conf": round(a.conf, 2), "hero_conf": round(a.hero_conf, 2)} for a in avatars]
        none = {s.name: None for s in L.SITES}
        empty = {lane: {"ally": [], "enemy": []} for lane in L.LANES}
        if self.ref is None:  # the clean map is not known yet: the avatars are read, the places are not
            return {"t": round(t, 2), "m": m, "g": round(g, 2), "ok": True, "fit": 0.0, "sites": none, "count": {}, "lanes": empty, "heroes": heroes}
        clean, share = L.untint(raw, self.ref)
        if clean is None:  # another picture where the minimap is
            late = self._towers({}, set())
            return {"t": round(t, 2), "m": m, "g": round(g, 2), "ok": False, "fit": round(share, 2), "sites": none | late, "count": {}, "lanes": empty, "heroes": []}
        circles = [(a.cx * L.SIDE, a.cy * L.SIDE, max(a.w, a.h) * L.SIDE / 2) for a in avatars]
        masks, tones = L.colours(clean), L.tower_tones(clean)
        open_ = {s.name: not L.covered(s, circles) and L.clear(s, clean, self.ref) for s in self.sites}
        states = {s.name: ((self.towers.read(s, tones) if s.kind in ("tower", "base") else L.read_site(s, masks)) if open_[s.name] else None) for s in self.sites}
        for side in ("ally", "enemy"):  # a team with every tower gone is another picture in the minimap's place, not a reading
            mine = [s.name for s in L.SITES if s.kind == "tower" and s.team == side]
            if sum(states[n] == "down" for n in mine) >= 7 and not any(states[n] in ("up", "low") for n in mine):
                states.update(dict.fromkeys(mine))
        icons = {s.name for s in L.SITES if s.kind in ("tower", "base") and states[s.name] != "down"}
        count = {}
        need = [s.name for s in self.digit_sites if states[s.name] == "down" or (states[s.name] and states[s.name].endswith(":away"))]  # a countdown is only looked for where the marker is away
        for i in range(0, len(need), 4):  # the digit reader takes four fields at a time
            part = need[i : i + 4]
            for name, ds in zip(part, self.readers.digits.read([clean], [self.digit_box[n] for n in part])[0]):
                if 1 <= len(ds) <= 2 and min(d.conf for d in ds) >= 0.4:
                    count[name] = int("".join(str(d.d) for d in ds))
        lanes = L.read_minions(masks, circles, icons, np.abs(clean.astype(np.int16) - self.ref).max(axis=2), self.sites)
        late = self._towers({n: states[n] for n in self.tower_names}, {n for n in self.tower_names if open_[n]})
        return {"t": round(t, 2), "m": m, "g": round(g, 2), "ok": True, "fit": round(share, 2), "sites": {n: v for n, v in states.items() if n not in self.tower_names} | late, "count": count, "lanes": lanes, "heroes": heroes}

    def _towers(self, now: dict, seen: set[str]) -> dict:
        """The towers of the picture before this one: a reading counts only between two pictures that showed its place too."""
        out = dict.fromkeys(self.tower_names)
        if self.held is not None:
            was, was_seen = self.held
            out = {n: was.get(n) if n in self.seen_before and n in seen else None for n in self.tower_names}
            self.seen_before = was_seen
        self.held = (now, seen)
        return out


class PortraitStream:
    """The portraits beside the minimap in each picture: `hud.deaths.read`, a picture at a time."""

    def __init__(self, rows: D.Rows, minimap: Box, readers: Readers, enemies: list[str], mates: list[str]) -> None:
        self.rows, self.minimap, self.readers = rows, minimap, readers
        ident = readers.ident
        self.known = [n for n in enemies if ident is not None and D._classes(ident, n)]
        self.e_boxes = [D._digit_box(x, y, rows.r_enemy, *rows.number) for x, y in rows.enemy]
        self.a_boxes = [D._digit_box(x, y, rows.r_ally, 0.8, 1.25) for x, y in rows.ally]
        self.tops: list[list[np.ndarray]] = []
        self.lit: list[float] = []
        self.colour: list[list[float]] = []
        self.stride, self.count, self.usual_at = 1, 0, 0
        self.usual: tuple | None = None  # the usual face, brightness and colour of each teammate's place, and the minimap's usual brightness
        self.mates = mates
        self.mates_known = [bool(ident is not None and D._classes(ident, m)) for m in mates]
        self.looks: list[list[list[float]]] = []
        self.order: tuple[list[str], dict] | None = None  # whose portrait each place holds, once it is settled
        if not rows.ally or len(mates) != len(rows.ally) or sum(self.mates_known) < len(mates) - 1:
            self.order = (mates, {"from": "the loading screen"})

    def read(self, t: float, g: float, frame: np.ndarray) -> dict:
        rows, digits, ident = self.rows, self.readers.digits, self.readers.ident
        boxes = self.e_boxes + self.a_boxes
        values: list[float | None] = []
        for i in range(0, len(boxes), 4):
            values += [D.number(ds) for ds in digits.read([frame], boxes[i : i + 4])[0]]
        red, _ = D.masks(frame[: int(max(y for _, y in rows.enemy) + 2 * rows.r_enemy)])
        there = [D.ring_share(red, x, y, rows.r_enemy)[0] >= D.RING for x, y in rows.enemy]
        n = next((i for i, on in enumerate(there) if not on), D.SLOTS)  # packed from the left: a ring after a gap is something else that is red
        f: dict = {"t": round(t, 2), "g": round(g, 2), "enemy": [{"s": values[i]} for i in range(n)]}
        if n and self.known:
            for e, p in zip(f["enemy"], D._shares(ident, [D._face(frame, *rows.enemy[i], rows.r_enemy) for i in range(n)], self.known)):
                e["who"] = {name: round(v, 3) for name, v in zip(self.known, p)}
        if not rows.ally:
            return f
        mx, my, mside, _ = self.minimap
        tops = [D._top(frame, x, y, rows.r_ally) for x, y in rows.ally]
        lit = float(frame[my : my + mside : 4, mx : mx + mside : 4].max(2).mean())
        colour = []
        for x, y in rows.ally:
            r = 0.6 * rows.r_ally
            face = frame[int(y - r) : int(y + r), int(x - r) : int(x + r)].astype(np.int16)
            colour.append(float((face.max(2) - face.min(2)).mean()))
        self._keep(tops, lit, colour)
        f["ally"] = [{"s": values[D.SLOTS + j]} for j in range(len(rows.ally))]
        if self.usual is None:  # their usual look is not known yet: taken as on screen and in colour
            f["on"] = True
            for a in f["ally"]:
                a["grey"] = False
        else:
            faces, bright, usual, map_lit = self.usual
            same = [D._alike(tops[j], faces[j]) >= D.SAME for j in range(len(rows.ally))]
            dimmed = max(tops[j].mean() / bright[j] for j in range(len(rows.ally))) < D.DIM and lit / map_lit < D.DIM
            f["on"] = bool(sum(same) >= len(same) - 1 and not dimmed)
            for j, a in enumerate(f["ally"]):
                a["grey"] = bool(f["on"] and same[j] and usual[j] > 0 and colour[j] < D.GREY * usual[j])
        if self.order is None and f["on"] and not any(a["grey"] for a in f["ally"]) and self.usual is not None:
            self.looks.append(D._shares(ident, [D._face(frame, x, y, rows.r_ally) for x, y in rows.ally], self.mates))
            if len(self.looks) >= ORDER_N:
                self.order = D.deal(self.looks, self.mates, self.mates_known)
        return f

    def _keep(self, tops: list[np.ndarray], lit: float, colour: list[float]) -> None:
        self.count += 1
        if self.count % self.stride == 0:
            self.tops.append(tops)
            self.lit.append(lit)
            self.colour.append(colour)
            if len(self.tops) > USUAL_KEEP:
                self.tops, self.lit, self.colour, self.stride = self.tops[::2], self.lit[::2], self.colour[::2], self.stride * 2
        if len(self.tops) >= USUAL_MIN and (self.usual is None or self.count - self.usual_at >= USUAL_EVERY * self.stride):
            k = range(len(self.rows.ally))
            self.usual = (
                [np.median([t[j] for t in self.tops], axis=0) for j in k],
                [float(np.median([t[j].mean() for t in self.tops])) or 1.0 for j in k],
                [float(np.median([c[j] for c in self.colour])) for j in k],
                float(np.median(self.lit)) or 1.0,
            )
            self.usual_at = self.count


def allowed(roster: dict) -> dict | None:
    """The heroes the minimap's identity model may answer with, by team (`minimap.layers._allowed`, for one match)."""
    from ..hud.roster import expand

    if not roster.get("ally") or not roster.get("enemy"):
        return None
    me = roster.get("me")
    return {"ally": expand([h for h in roster["ally"] if h != me]), "enemy": expand(roster["enemy"]), "self": expand([me] if me else roster["ally"])}


class Engine:
    """Pictures of one screen in, states out. One thread feeds it."""

    def __init__(self, profile: Profile | None, readers: Readers | None = None, roster: dict | None = None, name: str = "live") -> None:
        from ..minimap.layers import SITES

        self.base, self.readers, self.name = profile, readers or Readers(), name
        self.given = roster  # the ten heroes, when the caller knows them (a recorded game)
        self.roster: dict = roster or {}
        self.fresh = False  # a loading screen was read since the last match began
        self.sites = {s.name: (s.x, s.y) for s in SITES}
        self.kinds = {s.name: s.kind for s in SITES}
        self.shape: tuple[int, int] | None = None
        self.profile: Profile | None = None
        self.hud: HudStream | None = None
        self.map: MapStream | None = None
        self.portraits: PortraitStream | None = None
        self.fuser: S.Fuser | None = None
        self.match = 0
        self.tick = -10  # the half second of the last picture a state was made from
        self.down: tuple[float, int] | None = None  # the player is dead: since when (seconds), and readings of his marker on the map since
        self.why = "no-picture"  # what stands between the pictures and a state: no-profile, shape, no-game, or "" while states are made
        self.lobby_at = -1e9
        self.cards: list = []  # the looks at the loading screen now on show
        self.took_s = 0.0  # how long the last picture took to read

    def feed(self, t: float, frame: np.ndarray) -> dict | None:
        """A picture of the screen taken at `t` seconds. Gives a state, `{"t", "g", "m", "s"}`, when this picture is one a state is made from."""
        started = time.perf_counter()
        try:
            return self._feed(t, frame)
        finally:
            self.took_s = time.perf_counter() - started

    def _feed(self, t: float, frame: np.ndarray) -> dict | None:
        h, w = frame.shape[:2]
        if self.shape != (w, h):  # the first picture, or the device was turned
            self.shape = (w, h)
            self.profile = self.base.fit(w, h) if self.base else None
            self.hud = HudStream(self.profile.layout, self.readers.digits) if self.profile else None
            self.fuser, self.match = None, 0
        if self.profile is None:
            self.why = "no-profile" if self.base is None else "shape"
            return None
        rec = self.hud.read(t, frame)
        if rec is None:
            self.why = "no-game"
            self._lobby(t, frame)
            return None
        self.why = ""
        if self.fuser is None or rec["m"] != self.match:
            self._begin(rec["m"])
        fu, m, g = self.fuser, rec["m"], rec["g"]
        for at, gold in rec["judged"]:
            fu.income.read(at, gold)
        tick = round(t / EVERY_S)  # a state from the picture of each whole second, and from the next one when that picture did not come
        due = tick - self.tick >= STATE_EVERY or (tick % STATE_EVERY == 0 and tick != self.tick)
        if due:
            self.tick = tick
            f = self.map.read(t, m, g, frame)
            fu.minimap(f)
            self._marker(t, f)
        if self.portraits is not None:
            look = self.portraits.read(t, g, frame)
            if fu.roll is None and self.portraits.order is not None:
                mates, how = self.portraits.order
                fu.roll = S.Roll(list(self.roster["enemy"]), mates, how.get("from") == "the portraits", self.profile.numbers)
            fu.portraits(look)
        for c in rec["changes"]:
            fu.hud_change(c)
            if c["field"] == "kda" and c["to"][1] > c["from"][1]:
                self.down = (t, 0)
        if self.down and t - self.down[0] > DOWN_MAX_S:
            self.down = None
        out = None
        if due:
            state = fu.state(round(t, 2), {"game_s": round(g, 2), "score": rec["score"], "kda": rec["kda"], "gold": rec["gold"]}, (self.down[0], None) if self.down else None, {})
            out = {"t": state.video_time_s, "g": state.game_time_s.v or 0.0, "m": state.match_id, "s": S.brief(state)}
        return out

    def _begin(self, match: int) -> None:
        if self.given is None:
            self.roster, self.fresh = (self.roster if self.fresh else {}), False  # the heroes of the game before are not this game's
        self.match, self.tick, self.down, self.cards = match, -10, None, []
        self.fuser = S.Fuser(self.name, match, self.roster, self.sites, self.kinds)
        self.map = MapStream(self.profile.minimap, self.readers, allowed(self.roster))
        self.portraits = None
        if self.profile.rows is not None and self.roster.get("enemy"):
            me = self.roster.get("me")
            self.portraits = PortraitStream(self.profile.rows, self.profile.minimap, self.readers, list(self.roster["enemy"]), [h for h in self.roster.get("ally") or [] if h != me])

    def _marker(self, t: float, f: dict) -> None:
        """The player's own marker back on the map: he is alive again."""
        if not self.down or not f["ok"] or t - self.down[0] < BACK_AFTER_S:
            return
        seen = self.down[1] + 1 if any(h["team"] == "self" for h in f["heroes"]) else 0
        self.down = None if seen >= BACK_N else (self.down[0], seen)

    def _lobby(self, t: float, frame: np.ndarray) -> None:
        """No game on screen: the loading screen names the ten heroes of the next one. Every look at it votes, seat by seat."""
        if self.given is not None or t - self.lobby_at < LOBBY_S:
            return
        self.lobby_at = t
        from ..hud.roster import read_roster

        r = read_roster(frame, t)
        if r is None or len(r.ally) != 5 or len(r.enemy) != 5 or not any(c.is_self for c in r.ally):
            return  # not the loading screen, or one whose teams cannot be told apart yet
        now = [c.hero for c in r.ally + r.enemy]
        voted = self._vote()
        if voted and sum(a != b for a, b in zip(now, voted[0]) if a and b) >= LOBBY_OTHER:
            self.cards = []  # another game's loading screen
        self.cards.append((now, next(i for i, c in enumerate(r.ally) if c.is_self)))
        names, me = self._vote()
        if all(names):
            self.roster, self.fresh = {"source": "loading_screen", "video_t": t, "ally": names[:5], "enemy": names[5:], "me": names[me]}, True

    def _vote(self) -> tuple[list[str | None], int] | None:
        """The hero most looks gave each seat, and the player's seat."""
        if not self.cards:
            return None
        seats = [Counter(h for h in col if h).most_common(1) for col in zip(*(names for names, _ in self.cards))]
        return [s[0][0] if s else None for s in seats], Counter(me for _, me in self.cards).most_common(1)[0][0]

    def status(self) -> dict:
        hud = self.hud
        return {
            "why": self.why,
            "profile": self.base.source if self.base else None,
            "match": self.match,
            "heroes": bool(self.roster.get("enemy")),
            "me": self.roster.get("me"),
            "deaths": bool(self.fuser and self.fuser.roll),
            "clock_read": round(hud.clock_read / hud.pictures, 2) if hud and hud.pictures else None,
            "took_ms": round(1000 * self.took_s),
        }


def run(video_id: str, start_s: float = 0.0, end_s: float | None = None, readers: Readers | None = None) -> tuple[list[dict], Engine]:
    """A recorded game read the live way: its pictures fed to the engine twice a second, with the places and the heroes the recorded pipeline found."""
    meta = library.load(video_id)
    roster = meta.stages["roster"].outputs if "roster" in meta.stages else None
    engine = Engine(Profile.of_video(video_id), readers, roster or None, video_id)
    start = float(int(start_s))  # on a whole second: the states then fall on the recorded pipeline's own pictures
    out = []
    for t, frame in read_frames(library.source_path(video_id), 1 / EVERY_S, start, end_s):
        got = engine.feed(round(t, 3), frame)
        if got:
            out.append(got)
    return out, engine


def main() -> None:
    from ..fetch import parse_time

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_id")
    ap.add_argument("--from", dest="start", default="0:00", help="video time to start at")
    ap.add_argument("--to", dest="end", help="video time to stop at")
    ap.add_argument("--out", help="write the states here, a line each")
    args = ap.parse_args()
    began = time.perf_counter()
    states, engine = run(args.video_id, parse_time(args.start), parse_time(args.end) if args.end else None)
    print(f"{args.video_id}: {len(states)} states in {time.perf_counter() - began:.0f} s; {engine.status()}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for s in states:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
