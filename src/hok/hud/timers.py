"""Countdowns on the screen: the player's own respawn, skill and spell cooldowns, respawn seconds.

Nothing here knows where a button sits. A countdown gives itself away: a number at a
fixed place whose value falls by one each second, so every reading of it shares the same
`time + value` (the moment it will reach zero). Time is game time (`timeline.json`), not
video time: a teaching video cuts ahead and stops the picture, and a countdown runs on the
game's clock through both. The once-a-second text sweep
(`hok.hud.screen_text`) is searched for places that do this, and what each place is
follows from what its countdowns line up with:

  own respawn     starts each time the player's deaths (K/D/A, `hud.json`) go up
  cooldown        starts again and again from about the same value
  ally respawn    starts when the enemy's kill count goes up, far more often than chance
  enemy respawn   starts when the player's team's kill count goes up, likewise

    uv run python -m hok.hud.timers <video_id>
    uv run python -m hok.hud.timers <video_id> --review    # a check sheet of the cooldown buttons
    uv run python -m hok.hud.timers --score                # against the hand-checked sheets

Writes `timers.json` beside the video. Text recognition finds the places; each place is
then read a second time, twice a second, by the digit reader (`hok.hud.digits`). Either
misses some readings; a countdown is pinned down by the ones it has.
"""

from __future__ import annotations

import argparse
import json
import re
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import library
from ..paths import DATA
from .read import game_time
from .screen_text import sweep

NUMBER = re.compile(r"^\d{1,3}([.,]\d)?$")
WORD = re.compile(r"^[A-Za-z][A-Za-z ]{2,}$")
DAMAGE = re.compile(r"^\d[.,]?\d{3}$")
# "View death replay", printed over the player's own respawn seconds for as long as they are dead: mainland
# client (often misread, its last two characters are the steady part), English and Indonesian global client.
REPLAY = re.compile(r"回放|死亡回|Death Recap|Rekap Death", re.IGNORECASE)
STORE = "timers.json"
GOLDEN = DATA / "golden" / "timers"


@dataclass
class Zone:
    cx: float
    cy: float
    w: float
    h: float
    points: list[tuple[float, float]] = field(default_factory=list)  # (video time, value)
    kind: str = "other"
    label: str | None = None
    evidence: str = ""
    runs: list[dict] = field(default_factory=list)


def game_axis(timeline: dict) -> Callable[[float], float | None]:
    """Video time -> one clock for the whole video: game seconds, plus 100,000 for each match before; None outside the matches."""

    def at(t: float) -> float | None:
        found = game_time(timeline, t)
        return None if found is None else (found[0] - 1) * 1e5 + found[1]

    return at


def video_time(timeline: dict, g: float) -> float | None:
    """The video time at which the clock of `game_axis` shows `g`; None when that moment was cut out."""
    match, clock = int(g // 1e5) + 1, g % 1e5
    for m in timeline["matches"]:
        for seg in m["segments"] if m["match"] == match else []:
            if seg.get("frozen"):
                continue
            if "knots" in seg:  # played at another speed: read the same line the other way
                if seg["knots"][0][1] - 1.0 <= clock <= seg["knots"][-1][1] + 1.0:
                    return float(np.interp(clock, [k[1] for k in seg["knots"]], [k[0] for k in seg["knots"]]))
            elif seg["video_start"] - 1.0 <= clock + seg["offset_s"] <= seg["video_end"] + 1.0:
                return clock + seg["offset_s"]
    return None


def cut_before(timeline: dict, t: float) -> float | None:
    """If video time `t` is in the first second after a cut, the clock value last shown before that cut.

    A death first seen there happened somewhere in the game time the cut left out, so the time
    from it to the respawn is only known to lie between two values.
    """
    for m in timeline["matches"]:
        for a, b in zip(m["segments"], m["segments"][1:]):
            if b["video_start"] <= t <= b["video_start"] + 1.0 and b["clock_start"] - a["clock_end"] > 2:
                return float(a["clock_end"])
    return None


def find_zones(frames: list[dict]) -> list[Zone]:
    """Group every short number of the sweep by where it sits."""
    zones: list[Zone] = []
    sizes: list[list[tuple[int, int]]] = []
    for f in frames:
        for s, _conf, x, y, w, h in f["texts"]:
            s = s.strip()
            if not NUMBER.match(s):
                continue
            cx, cy = x + w / 2, y + h / 2
            v = float(s.replace(",", "."))
            for z, sz in zip(zones, sizes):
                if abs(z.cx - cx) <= max(14, 0.5 * h) and abs(z.cy - cy) <= max(10, 0.4 * h):
                    n = len(z.points)
                    z.cx, z.cy = z.cx + (cx - z.cx) / (n + 1), z.cy + (cy - z.cy) / (n + 1)
                    z.points.append((f["t"], v))
                    sz.append((w, h))
                    break
            else:
                zones.append(Zone(cx, cy, w, h, [(f["t"], v)]))
                sizes.append([(w, h)])
    for z, sz in zip(zones, sizes):
        z.w, z.h = float(np.median([a for a, _ in sz])), float(np.median([b for _, b in sz]))
    # The same number is sometimes read together with a mark beside it, which moves its centre:
    # places less than a text height apart are one place.
    merged: list[Zone] = []
    for z in sorted(zones, key=lambda z: -len(z.points)):
        for m in merged:
            h = max(m.h, z.h)
            if abs(m.cx - z.cx) <= h and abs(m.cy - z.cy) <= 0.5 * h:
                m.points.extend(z.points)
                break
        else:
            merged.append(z)
    return merged


def countdowns(points: list[tuple[float, float]], tol: float = 0.75, max_gap: float = 30.0) -> list[dict]:
    """Runs of readings that share one `time + value`: each is one countdown.

    A number that stands still gains a second of `time + value` every second, so it drops
    out of a run within a second or two and has not fallen by then. A run is kept when it
    has three readings over at least two seconds, its value fell by 1.5 or more, and it
    holds at least half of the moments at which anything was read there in that time.
    """
    runs: list[list[tuple[float, float]]] = []
    at: dict[float, list[float]] = {}
    for t, v in sorted(set(points)):
        at.setdefault(t, []).append(v)
    for t, values in at.items():
        loose = []
        for v in values:
            # the latest run this reading continues; a misread in between starts a run of its own and is passed over
            for r in reversed(runs[-12:]):
                lt, lv = r[-1]
                if lt < t <= lt + max_gap and v <= lv and abs((t + v) - float(np.median([a + b for a, b in r]))) <= tol:
                    r.append((t, v))
                    break
            else:
                loose.append(v)
        # One place shows one number at a time: when the two readers disagree and one of them
        # continues a countdown, the other reading is a misread, not the start of another.
        if len(loose) == len(values):
            runs.extend([(t, v)] for v in loose)
    out = []
    times = sorted({t for t, _ in points})
    for r in runs:
        if len(r) >= 3 and r[-1][0] - r[0][0] >= 2.0 and r[0][1] - r[-1][1] >= 1.5:
            # A number that wanders (gold, a network delay) lines up by chance now and then, a few
            # readings among many others. A countdown is most of what was read there while it ran.
            if 2 * len(r) < bisect_right(times, r[-1][0]) - bisect_left(times, r[0][0]):
                continue
            zero = float(np.median([a + b for a, b in r]))
            out.append({"t_first": r[0][0], "v_first": r[0][1], "t_last": r[-1][0], "v_last": r[-1][1], "t_zero": round(zero, 2), "readings": len(r)})
    return out


def number(digits: list) -> float | None:
    """The value of a countdown from its digits: whole seconds, or 0.d in the last second."""
    s = "".join(str(d.d) for d in digits)
    if not s or len(s) > 3:
        return None
    if len(s) == 2 and s[0] == "0":
        return float(f"0.{s[1]}")
    return float(s)


def read_zones(video_id: str, zones: list[Zone], fps: float = 2.0) -> int:
    """Read each zone with the digit reader as well and add what it sees to the zone's points.

    Text recognition found the places but misses numbers under a button's slash and whole
    short cooldowns; the digit reader misses others. A countdown needs only a few readings
    from either to be pinned down.
    """
    from ..frames import read_frames
    from .digits import DigitReader

    reader = DigitReader()
    boxes = []
    for z in zones:
        h = 1.25 * z.h
        w = 2.6 * h
        boxes.append((int(z.cx - w / 2), int(z.cy - h / 2), int(w), int(h)))
    added = 0
    batch: list[tuple[float, np.ndarray]] = []

    def flush() -> None:
        nonlocal added
        frames = [f for _, f in batch]
        for g in range(0, len(zones), 4):
            for (t, _), fields in zip(batch, reader.read(frames, boxes[g : g + 4])):
                for z, ds in zip(zones[g : g + 4], fields):
                    v = number(ds)
                    if v is not None:
                        z.points.append((t, v))
                        added += 1
        batch.clear()

    for t, frame in read_frames(library.source_path(video_id), fps):
        batch.append((round(t * fps) / fps, frame))
        if len(batch) == 32:
            flush()
    if batch:
        flush()
    return added


def _following(runs: list[dict], events: list[float], lo: float = -1.5, hi: float = 8.0, gaps: list[tuple[float, float]] | None = None) -> list[tuple[dict, float]]:
    """Countdowns first seen just after one of the events, each with its event.

    With `gaps` (the stretches of game time a cut video leaves out), a countdown first seen
    later than that still follows the event when the video cut ahead in between: the event
    was the last thing shown before the cut, or the first thing after it.
    """
    out = []
    for r in runs:
        near = [e for e in events if lo <= r["t_first"] - e <= hi]
        if not near and gaps:
            near = [e for e in events if hi < r["t_first"] - e <= 90.0 and any(a < r["t_first"] and b > e for a, b in gaps)][-1:]
        if near:
            out.append((r, max(near)))
    return out


def label_under(zone: Zone, frames: list[dict]) -> str | None:
    """The word printed under a button, if the layout prints one.

    Smite prints its damage there instead (2,100 and up, seen in `pov_8a399c62`), so a
    button with a four-digit number under it is named Smite.
    """
    words: Counter = Counter()
    damage = 0
    for f in frames:
        for s, _conf, x, y, w, h in f["texts"]:
            dx, dy = x + w / 2 - zone.cx, y + h / 2 - zone.cy
            if abs(dx) <= 2.0 * zone.h and 0.6 * zone.h <= dy <= 2.5 * zone.h:
                words[s.strip()] += bool(WORD.match(s.strip()))
                damage += bool(DAMAGE.match(s.strip()))
    word, n = max(words.items(), key=lambda kv: kv[1], default=(None, 0))
    often = 0.3 * len(frames)  # a label is there all game; a watermark or a banner that passes under the button is not
    if n >= often and n >= damage:
        return word
    return "Smite" if damage >= often else None


def under_replay(zone: Zone, frames: list[dict]) -> int:
    """In how many frames of the sweep the death-replay label sits just above this place."""
    n = 0
    for f in frames:
        for s, _conf, x, y, w, h in f["texts"]:
            if REPLAY.search(s) and abs(x + w / 2 - zone.cx) <= w / 2 + 4 * h and 0.3 * h <= zone.cy - (y + h / 2) <= 3.5 * h:
                n += 1
                break
    return n


def classify(zones: list[Zone], frames: list[dict], deaths: list[float], ally_kills: list[float], enemy_kills: list[float], minimap: tuple | None, span: float | None = None, gaps: list[tuple[float, float]] | None = None) -> dict | None:
    """Name each zone that counts down; returns the zone of the player's own respawn, if one is found.

    Points and events share one clock (`game_axis` in `run`); `span` is how much of it the video shows.
    """
    for z in zones:
        # each stretch of a cut video has its own small error in game time, so readings either side of a cut agree less closely
        z.runs = countdowns(z.points, tol=1.25 if gaps else 0.75)
    live = [z for z in zones if z.runs]
    own = None
    if deaths:
        def matched(z: Zone) -> int:
            return len({e for _, e in _following(z.runs, deaths, gaps=gaps)})

        # Several places can count down after a death: a scoreboard left open shows other timers, a spell
        # pressed while dying starts its cooldown then, and the row of teammates to watch, shown only to
        # the dead, carries the respawn seconds of dead teammates. The client prints its death-replay
        # label over the player's own, so a place under that label is the one.
        labelled = {id(z): under_replay(z, frames) for z in live}
        named = [z for z in live if labelled[id(z)] and matched(z)]
        if named:
            own = max(named, key=lambda z: (labelled[id(z)], matched(z)))
            own.evidence = f"the death-replay label is printed above it in {labelled[id(own)]} frames; {matched(own)} of {len(deaths)} deaths are followed by a countdown here"
        else:
            # No label read (another language, or covered). The player's own respawn counts down after
            # deaths and at no other time, and of such places it is the one seen for longest. One death
            # is not enough to tell it from the other places above, so this needs two.
            fits = [z for z in live if matched(z) >= max(2, 0.6 * len(deaths)) and len(_following(z.runs, deaths, gaps=gaps)) >= 0.8 * len(z.runs)]
            own = max(fits, key=lambda z: (matched(z), sum(r["readings"] for r, _ in _following(z.runs, deaths, gaps=gaps))), default=None)
            if own is not None:
                own.evidence = f"{matched(own)} of {len(deaths)} deaths are followed by a countdown here; {len(own.runs)} countdowns in all"
        if own is not None:
            own.kind = "own_respawn"
    span = span or max(frames[-1]["t"] - frames[0]["t"], 1.0)
    window = 9.5  # the width of the "just after" window in `_following`

    def lift(z: Zone, events: list[float]) -> tuple[float, float]:
        """Share of the zone's countdowns that start just after an event, and how many times chance that is."""
        share = len(_following(z.runs, events)) / len(z.runs)
        return share, share / max(min(1.0, len(events) * window / span), 1e-6)

    for z in live:
        if z is own:
            continue
        firsts = [r["v_first"] for r in z.runs]
        top = float(np.percentile(firsts, 90))
        again = sum(v >= 0.8 * top for v in firsts)
        (after_enemy, lift_enemy), (after_team, lift_team) = lift(z, enemy_kills), lift(z, ally_kills)
        if minimap and minimap[0] <= z.cx <= minimap[0] + minimap[2] and minimap[1] <= z.cy <= minimap[1] + minimap[3]:
            z.kind, z.evidence = "map_timer", f"{len(z.runs)} countdowns inside the minimap"
        elif len(z.runs) >= 2 and after_enemy >= 0.6 and lift_enemy >= 2.5 and lift_enemy > lift_team:
            # skills are used in fights too, so a cooldown follows kills at about the chance rate; a respawn far above it
            z.kind, z.evidence = "ally_respawn", f"{after_enemy:.0%} of {len(z.runs)} countdowns start when the enemy's kills go up ({lift_enemy:.1f} times chance)"
        elif len(z.runs) >= 2 and after_team >= 0.6 and lift_team >= 2.5:
            z.kind, z.evidence = "enemy_respawn", f"{after_team:.0%} of {len(z.runs)} countdowns start when the team's kills go up ({lift_team:.1f} times chance)"
        elif len(z.runs) >= 4 and again >= 3:
            z.kind = "cooldown"
            z.label = label_under(z, frames)
            z.evidence = f"{len(z.runs)} countdowns, {again} of them first seen near {top:g}"
        else:
            z.kind, z.evidence = "countdown", f"{len(z.runs)} countdowns; after enemy kills {after_enemy:.0%}, after team kills {after_team:.0%}"
    if own is None:
        return None
    return {"zone": [round(own.cx), round(own.cy)], "respawns": [{"death_t": e, "first_seen_t": r["t_first"], "back_at_t": r["t_zero"], "seconds": round(r["t_zero"] - e, 1)} for r, e in _following(own.runs, deaths, gaps=gaps)]}


def run(video_id: str, languages: tuple[str, ...] = ("en-US",), digit_reader: bool = True) -> dict:
    vdir = library.video_dir(video_id)
    hud = json.loads((vdir / "hud.json").read_text(encoding="utf-8"))
    steps = hud["changes"]
    deaths = [c["t"] for c in steps if c["field"] == "kda" and c["to"][1] > c["from"][1]]
    ally_kills = [c["t"] for c in steps if c["field"] == "score" and c["to"][0] > c["from"][0]]
    enemy_kills = [c["t"] for c in steps if c["field"] == "score" and c["to"][1] > c["from"][1]]
    frames = sweep(video_id, languages=languages)["frames"]
    timeline = json.loads((vdir / "timeline.json").read_text(encoding="utf-8"))
    at = game_axis(timeline)
    meta = library.load(video_id)
    mm = meta.stages.get("minimap_locate")
    minimap = tuple(mm.outputs["box"]) if mm and mm.outputs.get("box") else None
    zones = find_zones(frames)
    if digit_reader:
        # every place where text recognition saw a number that changes, a few dozen at most
        moving = sorted((z for z in zones if len(z.points) >= 8 and max(v for _, v in z.points) - min(v for _, v in z.points) >= 2), key=lambda z: -len(z.points))[:32]
        read_zones(video_id, moving)
    seen: dict[float, float] = {}  # game clock -> the video time it was read at
    for z in zones:
        on_clock = [(g, t, v) for t, v in z.points if (g := at(t)) is not None]
        seen.update((g, t) for g, t, _ in on_clock)
        z.points = [(g, v) for g, _, v in on_clock]
    death_at = {g: t for t in deaths if (g := at(t)) is not None}
    shown = sum(seg["video_end"] - seg["video_start"] for m in timeline["matches"] for seg in m["segments"])
    gaps = []  # the game time a cut video leaves out
    for m in timeline["matches"]:
        for a, b in zip(m["segments"], m["segments"][1:]):
            if b["clock_start"] - a["clock_end"] > 2:
                gaps.append(((m["match"] - 1) * 1e5 + a["clock_end"], (m["match"] - 1) * 1e5 + b["clock_start"]))
    own = classify(zones, frames, list(death_at), [g for t in ally_kills if (g := at(t)) is not None], [g for t in enemy_kills if (g := at(t)) is not None], minimap, span=max(shown, 1.0), gaps=gaps)
    live = sorted((z for z in zones if z.runs), key=lambda z: -len(z.runs))
    for z in live:
        for c in z.runs:  # where in the video each countdown is first and last seen
            c["video_first"], c["video_last"] = seen[c["t_first"]], seen[c["t_last"]]
    if own:
        for r in own["respawns"]:
            r["death_game_s"], r["back_at_game_s"] = r["death_t"] % 1e5, r["back_at_t"] % 1e5
            r["first_seen_t"], r["back_at_t"] = seen[r["first_seen_t"]], video_time(timeline, r["back_at_t"])
            r["death_t"] = death_at[r["death_t"]]
            before = cut_before(timeline, r["death_t"])
            if before is not None:  # the death is in a cut: `seconds` counts from the first frame after it and is the least it can be
                r["death_in_cut"], r["seconds_at_most"] = True, round(r["back_at_game_s"] - before, 1)
    out = {
        "video_id": video_id,
        "clock": "t_first, t_last and t_zero of a countdown are on the game clock (seconds into the match, plus 100000 for each earlier match); video_first and video_last are video times",
        "deaths": deaths,
        "own_respawn": own,
        "step_s": 0.5 if digit_reader else 1.0,  # how far apart the readings of a place are
        "zones": [{"kind": z.kind, "label": z.label, "x": round(z.cx), "y": round(z.cy), "w": round(z.w), "h": round(z.h), "evidence": z.evidence, "countdowns": z.runs} for z in live],
    }
    (vdir / STORE).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    library.mark_stage(meta, "timers", {"languages": list(languages), "digit_reader": digit_reader}, {"file": STORE, "zones": dict(Counter(z.kind for z in live)), "own_respawns": len(own["respawns"]) if own else 0})
    return out


def value_at(zone: dict, t: float | None, step_s: float = 1.0) -> float | None:
    """The number a zone of `timers.json` shows at `t` on the game clock (`game_axis`), or None when no countdown is running there.

    A countdown counts from half a reading step before it was first seen: it started somewhere in
    the step before that reading.
    """
    for c in zone["countdowns"] if t is not None else []:
        if c["t_first"] - step_s / 2 <= t < c["t_zero"] - 0.25:
            return round(c["t_zero"] - t, 1)
    return None


def zone_near(zones: list[dict], key: str, reach: float = 20.0) -> dict | None:
    """The zone of `timers.json` that a hand-checked sheet calls "x,y": found again by place, since a rerun can move a centre by a pixel."""
    x, y = (float(a) for a in key.split(","))
    best = min(zones, key=lambda z: abs(z["x"] - x) + abs(z["y"] - y), default=None)
    return best if best is not None and abs(best["x"] - x) <= reach and abs(best["y"] - y) <= reach else None


def review(video_id: str, n: int = 24, seed: int = 8, times: list[int] | None = None) -> Path:
    """Draw every cooldown button at `n` random moments (or at `times`) with the value found for it, for a person to check."""
    import random

    import cv2

    from ..frames import frame_at

    found = json.loads((library.video_dir(video_id) / STORE).read_text(encoding="utf-8"))
    zones = [z for z in found["zones"] if z["kind"] == "cooldown"]
    step = found.get("step_s", 1.0)
    at = game_axis(json.loads((library.video_dir(video_id) / "timeline.json").read_text(encoding="utf-8")))
    first = min(c["video_first"] for z in zones for c in z["countdowns"])
    last = min(max(c["video_last"] for z in zones for c in z["countdowns"]), library.load(video_id).probe.duration_s - 2)
    times = sorted(times or random.Random(seed).sample(range(int(first), int(last)), n))
    out = GOLDEN / video_id
    out.mkdir(parents=True, exist_ok=True)
    src = library.source_path(video_id)
    rows, pred = [], []
    for t in times:
        frame = frame_at(src, t)
        tiles = []
        for z in zones:
            r = int(2.2 * z["h"])
            crop = cv2.resize(frame[max(z["y"] - r, 0) : z["y"] + r, max(z["x"] - r, 0) : z["x"] + r], (150, 150), interpolation=cv2.INTER_CUBIC)
            v = value_at(z, at(t), step)
            cap = np.full((26, 150, 3), 30, np.uint8)
            cv2.putText(cap, f"{t}s {'-' if v is None else f'{v:g}'}", (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            tiles.append(np.vstack([crop, cap]))
        rows.append(np.hstack(tiles))
        pred.append({"t": t, "shown": {f"{z['x']},{z['y']}": value_at(z, at(t), step) for z in zones}})
    name = "" if seed == 8 else f"_{seed}"  # a second sheet of other moments sits beside the first
    cv2.imwrite(str(out / f"sheet{name}.png"), np.vstack([np.hstack(rows[i : i + 3]) for i in range(0, len(rows) - len(rows) % 3, 3)]))
    (out / f"pred{name}.json").write_text(json.dumps({"video_id": video_id, "zones": {f"{z['x']},{z['y']}": z["label"] for z in zones}, "frames": pred}, indent=1), encoding="utf-8")
    return out


def score(video_ids: list[str] | None = None) -> None:
    """Compare `timers.json` with the hand-checked button views in `data/golden/timers/<id>/labels*.json`.

    Right: no number shown and none given, or the given value within a second of the one shown.
    """
    for folder in sorted(GOLDEN.glob("*/labels*.json")):
        vid = folder.parent.name
        if video_ids and vid not in video_ids:
            continue
        labels = json.loads(folder.read_text(encoding="utf-8"))
        found = json.loads((library.video_dir(vid) / STORE).read_text(encoding="utf-8"))
        step = found.get("step_s", 1.0)
        at = game_axis(json.loads((library.video_dir(vid) / "timeline.json").read_text(encoding="utf-8")))
        print(f"{vid} ({folder.name}, {len(labels['frames'])} moments)")
        for key, name in labels["zones"].items():
            zone = zone_near(found["zones"], key)
            c: Counter = Counter()
            for fr in labels["frames"]:
                want, have = fr["shown"][key], value_at(zone, at(fr["t"]), step) if zone else None
                if want == "covered":  # something lies over the button: there is nothing to compare with
                    c["covered"] += 1
                    continue
                kind = "right" if (want is None and have is None) or (want is not None and have is not None and abs(want - have) <= 1.0) else "missed" if have is None else "made_up" if want is None else "wrong"
                c[kind] += 1
            seen = sum(c.values()) - c["covered"]
            print(f"  {name or key:10} right {c['right']}/{seen}  missed {c['missed']}  wrong {c['wrong']}  made up {c['made_up']}" + (f"  (covered {c['covered']})" if c["covered"] else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_id", nargs="?")
    ap.add_argument("--lang", nargs="+", default=["en-US"])
    ap.add_argument("--text-only", action="store_true", help="use text recognition alone, without the digit reader's second reading")
    ap.add_argument("--review", action="store_true", help="draw the cooldown buttons at random moments for a person to check")
    ap.add_argument("--times", type=int, nargs="*", help="with --review: the video seconds to draw instead of random ones")
    ap.add_argument("--seed", type=int, default=8, help="with --review: another seed draws other moments, as sheet_<seed>.png")
    ap.add_argument("--score", action="store_true", help="score against the hand-checked button views")
    args = ap.parse_args()
    if args.score:
        score([args.video_id] if args.video_id else None)
        return
    if args.review:
        print(review(args.video_id, seed=args.seed, times=args.times))
        return
    out = run(args.video_id, tuple(args.lang), not args.text_only)
    own = out["own_respawn"]
    print(f"{args.video_id}: the player died {len(out['deaths'])} times (K/D/A)")
    if own:
        print(f"  own respawn countdown at {tuple(own['zone'])}: " + ", ".join(f"died {r['death_t']:.0f} s, back after {r['seconds']:.0f} s" + (f" at least (the death is in a cut; at most {r['seconds_at_most']:.0f} s)" if r.get("death_in_cut") else "") for r in own["respawns"]))
    else:
        print("  own respawn countdown: not found")
    for z in out["zones"]:
        if z["kind"] in ("own_respawn", "other"):
            continue
        firsts = sorted(c["v_first"] for c in z["countdowns"])
        print(f"  {z['kind']:15} at ({z['x']:4d},{z['y']:4d}) {z['label'] or '':10} {z['evidence']}; first values {firsts[0]:g}-{firsts[-1]:g}")


if __name__ == "__main__":
    main()
