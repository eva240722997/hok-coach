"""One game state a tick, put together from what the readers wrote (fusion).

    uv run hok state <video_id>              # writes state.jsonl beside the video, one GameState a line
    uv run hok state <video_id> --at 6:40    # print the state at that game time

It reads `hud.json` (clock, score, K/D/A, gold), `minimap.json` (heroes, towers, camps,
river monsters, minion dots), `timers.json` (the player's respawns, cooldowns) and the
roster, and reads no picture itself.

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

import json
import math
from collections import Counter
from pathlib import Path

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
TRACK_S = 3.0  # a sighting this recent says where to look for the hero next
JUMP = 0.15  # further than this from a sighting up to TRACK_S old is a jump: believed once it is seen twice
CONFIRM = 0.08  # a second sighting this close to the first one after a jump confirms it
COUNT_GAP_S = 4.0  # readings of a countdown this far apart are compared with each other
COUNT_TOL_S = 1.0  # how far a countdown may be off the clock and still be the same countdown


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


def sites_pov() -> dict[str, dict]:
    """Every tower, camp and pit of the minimap in the player's frame, for drawing a state."""
    from .minimap.layers import SITES  # here: it loads the picture libraries

    return {s.name: {"x": round(s.x, 3), "y": round(1 - s.y, 3), "kind": s.kind} for s in SITES}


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
        self.site: dict[str, tuple[str, float]] = {}  # last reading of a place and when
        self.run: dict[str, tuple[str, int, float]] = {}  # a place's current run of equal readings: value, length, start (game s)
        self.stable: dict[str, str] = {}  # the state a place has settled in
        self.fallen: dict[str, float] = {}  # tower -> game time it fell
        self.count: dict[str, Countdown] = {}  # the countdown beside a camp or a pit
        self.lanes: dict[str, tuple[float, list[float], list[float]]] = {}
        self.events: list[Event] = []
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
            if slot in self.missing:
                self.missing.discard(slot)
                self.event(EventType.ENEMY_SPOTTED, g, t, team=Team.ENEMY, actors=[slot], pos=self.pos(slot), sources=["minimap"])
        for name, v in (f.get("sites") or {}).items():
            if v is None:
                continue
            self.site[name] = (v, t)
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
                if before is None:
                    continue
                if kind == "river":
                    gone = value.endswith(":away")
                    self.event(EventType.OBJECTIVE_TAKEN if gone else EventType.OBJECTIVE_SPAWNED, since, t, detail={"pit": name, "icon": value.split(":")[0]}, sources=["minimap"])
                elif value == "down":
                    self.event(EventType.CAMP_TAKEN, since, t, detail={"camp": name}, sources=["minimap"])
        for name, v in (f.get("count") or {}).items():
            self.count.setdefault(name, Countdown()).read(int(v), g)
        for lane, dots in (f.get("lanes") or {}).items():
            if dots["ally"] or dots["enemy"]:
                self.lanes[lane] = (t, dots["ally"], dots["enemy"])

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

    def state(self, t: float, clean: dict, respawn: tuple[float, float] | None, cooldowns: dict[str, float]) -> GameState:
        """The state at video time `t`, from what has been taken in so far."""
        g = clean["game_s"]
        heroes = []
        for (team, hero), slot in sorted(self.slots.items(), key=lambda kv: kv[1]):
            h = HeroState(slot=slot, team=team, hero=hero, is_self=slot == self.me)
            if slot in self.seen:
                at, _, _, conf = self.seen[slot]
                h.pos = _obs(self.pos(slot), conf, t - at, "minimap")
                if team is Team.ENEMY and t - at >= MISSING_S and slot not in self.missing:
                    self.missing.add(slot)
                    self.event(EventType.ENEMY_MISSING, g, t, team=Team.ENEMY, actors=[slot], pos=self.pos(slot), detail={"unseen_s": round(t - at, 1)}, sources=["minimap"])
            if slot == self.me:
                if clean.get("kda"):
                    h.kda = Obs(v=tuple(clean["kda"]), conf=0.9, state=Vis.SEEN, age_s=0, src="hud")
                if clean.get("gold") is not None:
                    h.gold = Obs(v=clean["gold"], conf=0.9, state=Vis.SEEN, age_s=0, src="hud")
                h.alive = Obs(v=respawn is None, conf=0.9, state=Vis.SEEN, age_s=0, src="timers")
                if respawn:
                    h.respawn_in_s = Obs(v=round(max(0.0, respawn[1] - (t - respawn[0])), 1), conf=0.8, state=Vis.INFERRED, age_s=round(t - respawn[0], 1), src="timers")
            heroes.append(h)

        towers, camps, objectives, low = [], [], [], []
        for name, (v, at) in self.site.items():
            age = t - at
            left = self.count[name].left(g) if name in self.count else None
            read = round(g - self.count[name].line[1], 1) if left is not None else 0.0
            kind = self.kinds.get(name, "tower")
            if kind == "river":
                icon = v.split(":")[0]
                stable = self.stable.get(name, v).endswith(":alive")
                o = Objective(kind=f"{name}:{icon}", alive=_obs(stable, 0.8, age, "minimap"))
                if left is not None and left > 0 and not stable:
                    o.spawn_in_s = Obs(v=round(left, 1), conf=0.8, state=Vis.INFERRED, age_s=read, src="minimap.countdown")
                objectives.append(o)
            elif kind in ("camp", "buff"):
                up = self.stable.get(name, v) == "up"
                c = Camp(id=name, alive=_obs(up, 0.8, age, "minimap"))
                if left is not None and left > 0 and not up:
                    c.respawn_in_s = Obs(v=round(left, 1), conf=0.8, state=Vis.INFERRED, age_s=read, src="minimap.countdown")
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
        gone = [{"hero": hero, "unseen_s": round(t - self.seen[s][0], 1)} for (team, hero), s in self.slots.items() if s in self.missing]
        if gone:
            derived["enemies_missing"] = gone
        if low:
            derived["towers_low"] = low
        if cooldowns:
            derived["cooldowns_s"] = cooldowns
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
    hud, mm, timers = _read(folder, "hud.json"), _read(folder, "minimap.json"), _read(folder, "timers.json")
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
        fu = fusers[m]
        t = f["t"]
        while i < len(frames) and frames[i]["t"] <= t:
            if frames[i].get("m") == m:
                fu.minimap(frames[i])
            i += 1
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
    library.mark_stage(library.load(video_id), "state", {"every": every}, out)
    return out


def _clock(g: float) -> str:
    return f"{int(g // 60)}:{int(g % 60):02d}"


def brief(s: GameState) -> dict:
    """The same state in a few lines, for a reader that pays for every word: what is known, and how old it is."""

    def hero(h: HeroState) -> dict:
        d: dict = {"hero": h.hero}
        if h.pos.v:
            d["pos"] = [h.pos.v.x, h.pos.v.y]
            d["zone"] = h.pos.v.zone or area(h.pos.v.x, h.pos.v.y)
            if h.pos.state is not Vis.SEEN:
                d["unseen_s"] = h.pos.age_s
        else:
            d["pos"] = None
        return d

    me = next((h for h in s.heroes if h.is_self), None)
    out: dict = {"game_time": _clock(s.game_time_s.v or 0), "score": {"ally": s.score.ally_kills.v, "enemy": s.score.enemy_kills.v}}
    if me:
        out["me"] = hero(me) | {"kda": list(me.kda.v) if me.kda.v else None, "gold": me.gold.v, "alive": me.alive.v}
        if me.respawn_in_s.v is not None:
            out["me"]["respawn_in_s"] = me.respawn_in_s.v
    out["allies"] = [hero(h) for h in s.heroes if h.team is Team.ALLY and not h.is_self]
    out["enemies"] = [hero(h) for h in s.heroes if h.team is Team.ENEMY]
    name = {(t.team, t.lane, t.tier): f"{t.team.value}_{t.lane.value if t.lane else 'base'}{'' if t.lane is None else '_' + str(t.tier)}" for t in s.map.towers}
    out["towers_down"] = [name[t.team, t.lane, t.tier] for t in s.map.towers if t.alive.v is False]
    if s.derived.get("towers_low"):
        out["towers_low"] = s.derived["towers_low"]
    out["camps_up"] = [c.id for c in s.map.camps if c.alive.v]
    back = {c.id: c.respawn_in_s.v for c in s.map.camps if c.respawn_in_s.v is not None}
    if back:
        out["camps_back_in_s"] = back
    out["river"] = {o.kind: ("alive" if o.alive.v else (f"in {o.spawn_in_s.v:g} s" if o.spawn_in_s.v is not None else "away")) for o in s.map.objectives}
    if s.map.lanes:
        out["lanes"] = {x.lane.value: {"front": x.front.v, "ally_groups": x.ally_minions.v, "enemy_groups": x.enemy_minions.v} for x in s.map.lanes}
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
            what = e.detail.get("tower") or e.detail.get("camp") or e.detail.get("pit") or ""
            said = f"{what} {e.type.value.split('_')[-1]}"
        events.append(f"{_clock(e.game_time_s)} {said}")
    out["last_minute"] = events
    out["minimap_shown"] = s.derived.get("minimap_shown", False)
    return out


def at(states: list[GameState], game_s: float, match: str | None = None) -> GameState | None:
    """The state nearest a game time."""
    pool = [s for s in states if match is None or s.match_id == match]
    return min(pool, key=lambda s: abs((s.game_time_s.v or 0) - game_s)) if pool else None
