"""Countdowns on the screen: the player's own respawn, skill and spell cooldowns, respawn seconds.

Nothing here knows where a button sits. A countdown gives itself away: a number at a
fixed place whose value falls by one each second, so every reading of it shares the same
`video time + value` (the moment it will reach zero). The once-a-second text sweep
(`hok.hud.screen_text`) is searched for places that do this, and what each place is
follows from what its countdowns line up with:

  own respawn     starts each time the player's deaths (K/D/A, `hud.json`) go up
  cooldown        starts again and again from about the same value
  ally respawn    starts when the enemy's kill count goes up, far more often than chance
  enemy respawn   starts when the player's team's kill count goes up, likewise

    uv run python -m hok.hud.timers <video_id>
    uv run python -m hok.hud.timers <video_id> --review    # a check sheet of the cooldown buttons
    uv run python -m hok.hud.timers --score                # against the hand-checked sheets

Writes `timers.json` beside the video. The values come from text recognition, which
misses some seconds; a countdown is still pinned down by the readings it does have.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import library
from ..paths import DATA
from .screen_text import sweep

NUMBER = re.compile(r"^\d{1,3}([.,]\d)?$")
WORD = re.compile(r"^[A-Za-z][A-Za-z ]{2,}$")
DAMAGE = re.compile(r"^\d[.,]?\d{3}$")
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
    return zones


def countdowns(points: list[tuple[float, float]], tol: float = 0.75, max_gap: float = 30.0) -> list[dict]:
    """Runs of readings that share one `time + value`: each is one countdown.

    A number that stands still gains a second of `time + value` every second, so it never
    forms a run. Three readings over at least two seconds are asked for.
    """
    runs: list[list[tuple[float, float]]] = []
    for t, v in sorted(points):
        if runs and t - runs[-1][-1][0] <= max_gap and abs((t + v) - float(np.median([a + b for a, b in runs[-1]]))) <= tol and v < runs[-1][-1][1]:
            runs[-1].append((t, v))
        else:
            runs.append([(t, v)])
    out = []
    for r in runs:
        if len(r) >= 3 and r[-1][0] - r[0][0] >= 2.0:
            zero = float(np.median([a + b for a, b in r]))
            out.append({"t_first": r[0][0], "v_first": r[0][1], "t_last": r[-1][0], "v_last": r[-1][1], "t_zero": round(zero, 2), "readings": len(r)})
    return out


def _following(runs: list[dict], events: list[float], lo: float = -1.5, hi: float = 8.0) -> list[tuple[dict, float]]:
    """Countdowns first seen just after one of the events, each with its event."""
    out = []
    for r in runs:
        near = [e for e in events if lo <= r["t_first"] - e <= hi]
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


def classify(zones: list[Zone], frames: list[dict], deaths: list[float], ally_kills: list[float], enemy_kills: list[float], minimap: tuple | None) -> dict | None:
    """Name each zone that counts down; returns the zone of the player's own respawn, if one is found."""
    for z in zones:
        z.runs = countdowns(z.points)
    live = [z for z in zones if z.runs]
    own = None
    if deaths:
        def matched(z: Zone) -> int:
            return len({e for _, e in _following(z.runs, deaths)})

        # Several places can count down after a death: a scoreboard left open shows other timers, and a
        # spell pressed while dying starts its cooldown then. The player's own respawn counts down after
        # deaths and at no other time, and of such places it is the one seen for longest.
        fits = [z for z in live if matched(z) >= max(1, 0.6 * len(deaths)) and len(_following(z.runs, deaths)) >= 0.8 * len(z.runs)]
        best = max(fits, key=lambda z: (matched(z), sum(r["readings"] for r, _ in _following(z.runs, deaths))), default=None)
        if best is not None:
            own = best
            own.kind = "own_respawn"
            own.evidence = f"{matched(own)} of {len(deaths)} deaths are followed by a countdown here; {len(own.runs)} countdowns in all"
    span = max(frames[-1]["t"] - frames[0]["t"], 1.0)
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
    return {"zone": [round(own.cx), round(own.cy)], "respawns": [{"death_t": e, "first_seen_t": r["t_first"], "back_at_t": r["t_zero"], "seconds": round(r["t_zero"] - e, 1)} for r, e in _following(own.runs, deaths)]}


def run(video_id: str, languages: tuple[str, ...] = ("en-US",)) -> dict:
    vdir = library.video_dir(video_id)
    hud = json.loads((vdir / "hud.json").read_text(encoding="utf-8"))
    steps = hud["changes"]
    deaths = [c["t"] for c in steps if c["field"] == "kda" and c["to"][1] > c["from"][1]]
    ally_kills = [c["t"] for c in steps if c["field"] == "score" and c["to"][0] > c["from"][0]]
    enemy_kills = [c["t"] for c in steps if c["field"] == "score" and c["to"][1] > c["from"][1]]
    frames = sweep(video_id, languages=languages)["frames"]
    meta = library.load(video_id)
    mm = meta.stages.get("minimap_locate")
    minimap = tuple(mm.outputs["box"]) if mm and mm.outputs.get("box") else None
    zones = find_zones(frames)
    own = classify(zones, frames, deaths, ally_kills, enemy_kills, minimap)
    live = sorted((z for z in zones if z.runs), key=lambda z: -len(z.runs))
    out = {
        "video_id": video_id,
        "deaths": deaths,
        "own_respawn": own,
        "zones": [{"kind": z.kind, "label": z.label, "x": round(z.cx), "y": round(z.cy), "w": round(z.w), "h": round(z.h), "evidence": z.evidence, "countdowns": z.runs} for z in live],
    }
    (vdir / STORE).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    library.mark_stage(meta, "timers", {"languages": list(languages)}, {"file": STORE, "zones": dict(Counter(z.kind for z in live)), "own_respawns": len(own["respawns"]) if own else 0})
    return out


def value_at(zone: dict, t: float) -> float | None:
    """The number a zone of `timers.json` shows at video time `t`, or None when no countdown is running there."""
    for c in zone["countdowns"]:
        if c["t_first"] - 0.5 <= t < c["t_zero"] - 0.25:
            return round(c["t_zero"] - t, 1)
    return None


def review(video_id: str, n: int = 24, seed: int = 8, times: list[int] | None = None) -> Path:
    """Draw every cooldown button at `n` random moments (or at `times`) with the value found for it, for a person to check."""
    import random

    import cv2

    from ..frames import frame_at

    found = json.loads((library.video_dir(video_id) / STORE).read_text(encoding="utf-8"))
    zones = [z for z in found["zones"] if z["kind"] == "cooldown"]
    first = min(c["t_first"] for z in zones for c in z["countdowns"])
    last = min(max(c["t_zero"] for z in zones for c in z["countdowns"]), library.load(video_id).probe.duration_s - 2)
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
            v = value_at(z, t)
            cap = np.full((26, 150, 3), 30, np.uint8)
            cv2.putText(cap, f"{t}s {'-' if v is None else f'{v:g}'}", (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            tiles.append(np.vstack([crop, cap]))
        rows.append(np.hstack(tiles))
        pred.append({"t": t, "shown": {f"{z['x']},{z['y']}": value_at(z, t) for z in zones}})
    cv2.imwrite(str(out / "sheet.png"), np.vstack([np.hstack(rows[i : i + 3]) for i in range(0, len(rows) - len(rows) % 3, 3)]))
    (out / "pred.json").write_text(json.dumps({"video_id": video_id, "zones": {f"{z['x']},{z['y']}": z["label"] for z in zones}, "frames": pred}, indent=1), encoding="utf-8")
    return out


def score(video_ids: list[str] | None = None) -> None:
    """Compare `timers.json` with the hand-checked button views in `data/golden/timers/<id>/labels.json`.

    Right: no number shown and none given, or the given value within a second of the one shown.
    """
    for folder in sorted(GOLDEN.glob("*/labels.json")):
        vid = folder.parent.name
        if video_ids and vid not in video_ids:
            continue
        labels = json.loads(folder.read_text(encoding="utf-8"))
        zones = {f"{z['x']},{z['y']}": z for z in json.loads((library.video_dir(vid) / STORE).read_text(encoding="utf-8"))["zones"]}
        print(vid)
        for key, name in labels["zones"].items():
            c: Counter = Counter()
            for fr in labels["frames"]:
                want, have = fr["shown"][key], value_at(zones[key], fr["t"]) if key in zones else None
                kind = "right" if (want is None and have is None) or (want is not None and have is not None and abs(want - have) <= 1.0) else "missed" if have is None else "made_up" if want is None else "wrong"
                c[kind] += 1
            print(f"  {name or key:10} right {c['right']}/{sum(c.values())}  missed {c['missed']}  wrong {c['wrong']}  made up {c['made_up']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_id", nargs="?")
    ap.add_argument("--lang", nargs="+", default=["en-US"])
    ap.add_argument("--review", action="store_true", help="draw the cooldown buttons at random moments for a person to check")
    ap.add_argument("--times", type=int, nargs="*", help="with --review: the video seconds to draw instead of random ones")
    ap.add_argument("--score", action="store_true", help="score against the hand-checked button views")
    args = ap.parse_args()
    if args.score:
        score([args.video_id] if args.video_id else None)
        return
    if args.review:
        print(review(args.video_id, times=args.times))
        return
    out = run(args.video_id, tuple(args.lang))
    own = out["own_respawn"]
    print(f"{args.video_id}: the player died {len(out['deaths'])} times (K/D/A)")
    if own:
        print(f"  own respawn countdown at {tuple(own['zone'])}: " + ", ".join(f"died {r['death_t']:.0f} s, back after {r['seconds']:.0f} s" for r in own["respawns"]))
    else:
        print("  own respawn countdown: not found")
    for z in out["zones"]:
        if z["kind"] in ("own_respawn", "other"):
            continue
        firsts = sorted(c["v_first"] for c in z["countdowns"])
        print(f"  {z['kind']:15} at ({z['x']:4d},{z['y']:4d}) {z['label'] or '':10} {z['evidence']}; first values {firsts[0]:g}-{firsts[-1]:g}")


if __name__ == "__main__":
    main()
