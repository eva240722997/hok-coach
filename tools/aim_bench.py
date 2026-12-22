"""Measure the aim on the training camp's dummy, through the same endpoints the aim page presses.

    uv run python tools/aim_bench.py look                 # what the aim sees and what it would cast
    uv run python tools/aim_bench.py scan --offsets -20,-10,0,10,20   # fire around the solution: what still hits
    uv run python tools/aim_bench.py run --n 50           # 50 casts through /cast, each one's outcome waited for
    uv run python tools/aim_bench.py run --n 200 --move   # the hero is walked to a new place between casts
    uv run python tools/aim_bench.py goto --d 0.63 --phi -90   # walk until the dummy is 0.63 reaches straight above

`--what post` (before the command) works on the camp's post dummies instead of the hero dummy.
`hok serve` has to be running on this machine with the tablet in the training camp. Every cast goes through
`/cast` (what the page and the tablet's button press); `scan` uses the bench's `/api/aim/try`. A cast is a
hit when the game leaves the swords' mark on the dummy (`hok.live.sight.judge`): the dummy loses no health,
so its bar says nothing. The server refuses bench gestures outside the training camp, and so does this:
the run stops at the first picture that is not the camp.

Results go to `data/live/aim_bench/runs.jsonl` (one line a cast), a summary is printed.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8791"
OUT = Path(__file__).resolve().parents[1] / "data" / "live" / "aim_bench"


def get(path: str, timeout: float = 25.0) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read())


HIDDEN = 0.15  # a cast at a dummy whose middle is this much under the hero's own name and bar cannot be judged: the mark may not show
LOOKS = {"n": 0, "both": 0}  # pictures asked for, and those in which the detector found the hero and the dummy
WHAT = "hero"  # which kind of enemy the bench works on: "hero" (what the trained detector finds) or "post" (the camp's post dummies)


def look() -> dict:
    v = get("/api/aim/look")
    if not v.get("camp"):
        raise SystemExit("not the training camp (or the screen is dark): stopping")
    v["enemies"] = [e for e in v.get("enemies", []) if e.get("what", "hero") == WHAT]  # nearest first, this kind only
    LOOKS["n"] += 1
    LOOKS["both"] += int(bool(v.get("me")) and bool(v["enemies"]))
    return v


STARTED = time.time()


def yield_to_user() -> None:
    """Stop at once if the tablet's own buttons were pressed since this run began: the user is back at it."""
    theirs = [c for c in get("/api/aim/recent").get("casts", []) if c.get("t", 0) > STARTED and c.get("by") != "bench"]
    if theirs:
        raise SystemExit(f"the user pressed a button on the tablet ({len(theirs)} presses since this run began): stopping, the tablet is theirs")


def still(v: dict) -> None:
    """Stop if the hero is being walked by someone else: the dummy stands still, so between two looks it may not shift."""
    for _ in range(2):
        time.sleep(0.25)
        w = look()
        if not v["enemies"] or not w["enemies"]:
            return
        a, b = v["enemies"][0], w["enemies"][0]
        if math.dist(a["world"], b["world"]) < 0.025:  # by place, not by bearing: beside the hero a pixel is several degrees
            return
        v = w
    raise SystemExit("the hero is moving and this run is not walking it: the user is at the stick, stopping")


def back(limit: float = 25.0) -> dict:
    """Wait for a dummy that was killed to stand again (the camp puts it back after a few seconds)."""
    until = time.monotonic() + limit
    v = look()
    while not v["enemies"] and time.monotonic() < until:
        time.sleep(1.0)
        v = look()
    return v


def letter(o: dict, seen: bool) -> str:
    """One shot in a letter: B both swords, P purple, R red, K it killed him (which swords is not known), H his bar lost health with no mark seen, - neither, ? not judged."""
    if not seen or o.get("moved"):
        return "?"
    if o.get("judge") in ("killed", "hurt"):
        return "K" if o["judge"] == "killed" else "H"
    return "B" if o.get("double") else "P" if o.get("purple", 0) >= 18 else "R" if o.get("hit") else "-"


def clear(limit: float = 9.0) -> dict:
    """Wait until the last cast's mark is off the dummy (a cast judged with one still on him says nothing)."""
    until = time.monotonic() + limit
    while True:
        v = look()
        gone = v.get("wait", 0.0) <= 0 and (not v["enemies"] or v["enemies"][0]["mark"] < 15)
        if gone or time.monotonic() > until:
            return v
        time.sleep(max(0.25, min(1.0, v.get("wait", 0.0))))


def said(o: dict) -> str:
    """One cast's outcome in a few words: which sword's mark the game left."""
    how = "both  " if o.get("double") else "purple" if o.get("purple", 0) >= 30 else "red   " if o.get("hit") else "      "
    notes = ("  (stale)" if o.get("stale") else "") + ("  (out of sight)" if o.get("lost") else "") + (f"  (hidden {o.get('hidden')})" if o.get("hidden", 0) >= HIDDEN else "")
    return f"{'HIT ' if o.get('hit') else 'MISS'} {how} p={o.get('purple')} r={o.get('red')}{notes}"


def keep(row: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "runs.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def walk(deg: float, secs: float) -> None:
    get(f"/api/aim/walk?deg={deg:.1f}&secs={secs:.2f}")
    time.sleep(0.45)  # the hero stops and the camera settles


LAST: dict = {}  # "at": where the dummy stood from the hero when last seen (reaches), kept up through the walks since
SPEED = 0.9  # reaches the hero walks in a second


def goto(d: float, phi: float, tol: float = 0.035, tries: int = 8) -> dict:
    """Walk the hero until the dummy stands `d` reaches away at bearing `phi` (degrees, 0 = right, 90 = down).

    The dummy does not move, so the hero is walked by the difference between where the dummy is seen and
    where it is wanted, a step at a time, looking again after each. A dummy that is not in the picture (the
    hero walked too far, or it is under the buttons) is gone back to by reckoning: where it was last seen,
    less the steps walked since. With no last sighting nothing is walked.
    """
    v = look()
    if not v["enemies"] and v.get("me"):
        # Not seen: most often he is beside the hero and his bar is under the hero's own (the game draws the
        # player's on top). A short step away shows him again; each step that does not is walked back.
        for away in (90.0, -90.0, 0.0, 180.0):
            walk(away, 0.5)
            v = look()
            if v["enemies"]:
                break
            walk(away + 180.0, 0.5)
            v = look()
            if v["enemies"]:
                break
    for _ in range(tries):
        if v["enemies"]:
            LAST["at"] = tuple(v["enemies"][0]["world"])
        if "at" not in LAST:
            return v
        x, y = LAST["at"]
        mx, my = x - d * math.cos(math.radians(phi)), y - d * math.sin(math.radians(phi))
        far = math.hypot(mx, my)
        if far < tol:
            return v
        deg, secs = math.degrees(math.atan2(my, mx)), min(1.2, max(0.03, (far - 0.04) / SPEED))
        walk(deg, secs)
        step = min(far, secs * SPEED + 0.04)
        LAST["at"] = (x - step * mx / far, y - step * my / far)
        v = look()
    return v


def tour(places: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The same places, each followed by the nearest of those still to come: drawn at random, walked without criss-cross
    (all round the dummy that is most of the time a cast takes, and the tablet's battery)."""
    rest, out, at = list(places), [], (0.0, 0.0)
    ground = lambda p: (p[0] * math.cos(math.radians(p[1])), p[0] * math.sin(math.radians(p[1])))  # noqa: E731
    while rest:
        n = min(range(len(rest)), key=lambda k: math.dist(ground(rest[k]), at))
        out.append(rest.pop(n))
        at = ground(out[-1])
    return out


def ladder(a: argparse.Namespace) -> None:
    """Fire each skill at a ladder of turns off the dummy's bearing, from a grid of places about it.

    What a hero's skill does is not taken from what the game draws: it is read off which shots marked the
    dummy. A row is kept for every shot (where the dummy stood, the direction fired, which swords marked
    him), and a line is printed per place: B both, P purple, R red, - neither, ? not judged.
    """
    turns = [float(t) for t in a.turns.split(",")]
    plan = [(float(c.split(":")[0]), c.split(":")[1]) for c in a.plan.split(",")]
    for phi in (float(p) for p in a.phis.split(",")):
        for d, skill in plan:
            yield_to_user()
            back()
            v = goto(d, phi, tol=0.04)
            if not v["enemies"]:
                print(f"phi {phi:6.1f} d {d:.2f} skill {skill}: the dummy is not in the picture there, skipped", flush=True)
                if "at" not in LAST:
                    raise SystemExit("the dummy was never seen: walk the hero to it first")
                continue
            line = []
            for turn in turns:
                yield_to_user()
                v = clear()
                if not v["enemies"]:
                    v = clear() if back()["enemies"] else v
                if not v["enemies"]:
                    line.append(f"{turn:+.0f}?")
                    continue
                e = v["enemies"][0]
                got = get(f"/api/aim/try?skill={skill}&deg={e['phi'] + turn:.2f}&what={WHAT}")
                waits = 0
                while got.get("note") == "冷却中" and waits < 12:  # the skill cannot be cast yet: no shot, no row
                    waits += 1
                    time.sleep(1.5)
                    v = clear()
                    if not v["enemies"]:
                        break
                    e = v["enemies"][0]
                    got = get(f"/api/aim/try?skill={skill}&deg={e['phi'] + turn:.2f}&what={WHAT}")
                if got.get("note") == "冷却中":
                    raise SystemExit(f"skill {skill} stays unready (no mana, or real cooldowns): turn the camp's 冷却 switch on and run again")
                o = got.get("outcome") or {}
                seen = bool(o) and not o.get("stale") and e.get("hidden", 0) < HIDDEN
                how = letter(o, seen)
                keep({"cmd": "grid", "tag": a.tag, "t": round(time.time(), 1), "skill": skill, "turn": turn, "deg": round(e["phi"] + turn, 2), "cell": [d, phi],
                      "d": e["d"], "phi": e["phi"], "hidden": e.get("hidden"), "box": e.get("box"), "ground": e.get("ground"), "me": v["me"], "how": how, "outcome": o})
                line.append(f"{turn:+.0f}{how}")
            e = v["enemies"][0] if v["enemies"] else {}
            print(f"phi {e.get('phi', phi):6.1f} d {e.get('d', d):.3f} skill {skill} hidden {e.get('hidden')}: " + " ".join(line), flush=True)


def fire(skill: str = "", press: float = -1.0, hold: float = -1.0) -> dict:
    """One cast as the button makes it, its outcome waited for. With `press` or `hold` (seconds) the skill and the
    direction are still the button's own (asked for dry), and only the finger's rests are others than its."""
    q = {"what": WHAT, "by": "bench", **({"skill": skill} if skill else {})}
    rests = {k: v for k, v in (("press", press), ("hold", hold)) if v >= 0}
    if not rests:
        return get(f"/cast?{urllib.parse.urlencode({'wait': 1} | q)}")
    plan = get(f"/cast?{urllib.parse.urlencode({'dry': 1} | q)}")
    if not plan.get("ok") or plan.get("skill") not in ("2", "3"):
        return plan
    got = get(f"/api/aim/try?{urllib.parse.urlencode({'skill': plan['skill'], 'deg': plan['bearing'], 'what': WHAT} | rests)}")
    for said_by in (got, got.get("outcome") or {}):  # a cast with a direction given knows nothing of the way that was meant
        if "kind" in said_by:
            said_by["kind"] = plan.get("kind")
    return got | {"rests": rests}


def summary(rows: list[dict]) -> str:
    cast = [r for r in rows if r.get("ok")]
    judged = [r for r in cast if r.get("outcome") and not any(r["outcome"].get(k) for k in ("stale", "moved", "lost")) and r["outcome"].get("hidden", 0) < HIDDEN]
    hits = sum(1 for r in judged if r["outcome"]["hit"])
    both = sum(1 for r in judged if r["outcome"]["double"])
    by_bar = sum(1 for r in judged if r["outcome"].get("judge") in ("hurt", "killed"))  # hits read off his health bar, not off a mark
    asked = [r for r in judged if r["outcome"]["kind"] == "cross" and r["outcome"].get("judge", "mark") == "mark"]
    gold = f"{sum(1 for r in asked if r['outcome']['double'])}/{len(asked)}"
    by: dict[str, list[int]] = {}
    for r in judged:
        k = f"{r['outcome']['skill']}/{r['outcome']['kind']}"
        by.setdefault(k, [0, 0])
        by[k][0] += 1
        by[k][1] += int(r["outcome"]["hit"])
    parts = ", ".join(f"{k}: {h}/{n}" for k, (n, h) in sorted(by.items()))
    rate = f"{hits / len(judged):.4f}" if judged else "-"
    return (
        f"casts judged {len(judged)}  hits {hits}  both swords {both}  hit rate {rate}  [{parts}]\n"
        f"of the hits, {by_bar} read off his health bar (the cast killed him or left no mark); casts said to land both swords that did: {gold}\n"
        f"not judged {len(cast) - len(judged)} (his middle under the hero's own bar, a mark still on him, the picture moved, he went out of sight, or cast by the old aim)  "
        f"not cast {len(rows) - len(cast)} (out of the swords' way)\n"
        f"detector: hero and dummy found in {LOOKS['both']} of {LOOKS['n']} pictures"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", default="hero", choices=("hero", "post"), help="the kind of enemy to work on: a hero the detector finds, or the camp's post dummies")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("look")
    sc = sub.add_parser("scan")
    sc.add_argument("--skill", default="")
    sc.add_argument("--offsets", default="-24,-16,-12,-8,-4,0,4,8,12,16,24", help="degrees off the solution to fire at")
    sc.add_argument("--way", type=int, default=0, help="which of the solver's ways to scan around (0 = its first)")
    go = sub.add_parser("goto")
    go.add_argument("--d", type=float, required=True)
    go.add_argument("--phi", type=float, required=True)
    la = sub.add_parser("ladder", help="fire ladders of turns from a grid of places about the dummy: the measurements a skill's tables are fitted to")
    la.add_argument("--phis", default="-150,-90,-30,30,90,150", help="bearings of the dummy from the hero to stand at")
    la.add_argument("--plan", default="0.35:2,0.55:2,0.55:3,0.75:3,0.95:3", help="distance:skill pairs to fire at each bearing")
    la.add_argument("--turns", default="-40,-32,-24,-16,-8,0,8,16,24,32,40", help="degrees off the dummy's bearing to fire at")
    la.add_argument("--tag", default="")
    ru = sub.add_parser("run")
    ru.add_argument("--n", type=int, default=20)
    ru.add_argument("--skill", default="")
    ru.add_argument("--move", action="store_true", help="walk the hero to a new distance from the dummy before each cast")
    ru.add_argument("--dmin", type=float, default=0.25)
    ru.add_argument("--dmax", type=float, default=1.05)
    ru.add_argument("--phimin", type=float, default=-150.0, help="the bearings the dummy is put at, degrees (0 = right of the hero, -90 = above)")
    ru.add_argument("--phimax", type=float, default=-30.0)
    ru.add_argument("--seed", type=int, default=0)
    ru.add_argument("--tag", default="")
    ru.add_argument("--press", type=float, default=-1.0, help="the finger's rest on the button, seconds, instead of the usual (to try how short a gesture holds)")
    ru.add_argument("--hold", type=float, default=-1.0, help="its rest at the drag's end, seconds, instead of the usual")
    a = ap.parse_args()
    global WHAT
    WHAT = a.what

    if a.cmd == "look":
        print(json.dumps(look(), ensure_ascii=False, indent=1))
        print(json.dumps({k: v for k, v in get(f"/cast?dry=1&what={WHAT}").items() if k != "targets"}, ensure_ascii=False))
        return

    if a.cmd == "ladder":
        ladder(a)
        print(f"detector: hero and dummy found in {LOOKS['both']} of {LOOKS['n']} pictures")
        return
    if a.cmd == "goto":
        v = goto(a.d, a.phi)
        print("dummy now at", [(x["d"], x["phi"]) for x in v["enemies"]] or "nowhere in the picture")
        return

    if a.cmd == "scan":
        v = clear()
        if not v["enemies"] or not v["enemies"][0]["ways"]:
            raise SystemExit("no enemy the swords can reach is in view")
        e = v["enemies"][0]
        ways = [w for w in e["ways"] if not a.skill or w["skill"] == a.skill]
        way = ways[min(a.way, len(ways) - 1)]
        print(f"dummy at d={e['d']} phi={e['phi']}  scanning round skill {way['skill']} {way['kind']} deg={way['deg']:.1f} (off {way['off']})")
        for off in [float(x) for x in a.offsets.split(",")]:
            clear()
            got = get(f"/api/aim/try?skill={way['skill']}&deg={way['deg'] + off:.2f}&what={WHAT}")
            o = got.get("outcome") or {}
            keep({"cmd": "scan", "way": way, "offset": off, "d": e["d"], "phi": e["phi"], **got})
            print(f"  {off:+6.1f} deg  ->  {said(o)}{'' if got.get('ok') else '  ' + str(got.get('why'))}", flush=True)
        return

    rng = random.Random(a.seed)
    places = tour([(rng.uniform(a.dmin, a.dmax), rng.uniform(a.phimin, a.phimax)) for _ in range(a.n)])
    rows: list[dict] = []
    unseen = 0
    dry = 0  # places in a row at which the skills never came ready
    tag = a.tag or time.strftime("%m%d_%H%M%S")
    for i in range(a.n):
        yield_to_user()
        back()
        if a.move:  # anywhere near the drawn place will do: three steps, not a search for the exact spot
            goto(*places[i], tol=0.07, tries=3)
            if not look()["enemies"]:
                time.sleep(1.0)
            if not look()["enemies"] and "at" in LAST:  # out of the hero's sight (some 1.1 reaches, less over a wall): back beside him by reckoning
                goto(0.5, math.degrees(math.atan2(LAST["at"][1], LAST["at"][0])), tol=0.1, tries=3)
            if not look()["enemies"]:  # his bar is under the hero's own, or he is off the picture: reckon on to the next place
                unseen += 1
                print(f"{i + 1:4d}  the dummy is not in the picture here ({unseen} in a row)", flush=True)
                if unseen > 3 or "at" not in LAST:
                    print(summary(rows))
                    raise SystemExit("the dummy is out of the picture: stopping")
                continue
            unseen = 0
        v = clear()
        still(v)
        got = fire(a.skill, a.press, a.hold)
        waits = 0
        while (got.get("kind") == "refresh" or got.get("note") == "冷却中") and waits < 10:
            # the button's own rule: a skill that is not ready is not pressed (and the ult brings them back).
            # That is no cast at the dummy, so the place is tried again once the skills are back.
            waits += 1
            time.sleep(1.5)
            clear()
            got = fire(a.skill, a.press, a.hold)
        dry = dry + 1 if got.get("note") == "冷却中" else 0
        if dry > 3:
            print(summary(rows))
            raise SystemExit("the skills stay unready (real cooldowns and no mana?): turn the camp's 冷却 switch on and run again")
        if got.get("outcome") and "lost" not in got["outcome"]:
            # The hero sees about 1.1 reaches far, less than skill 3 carries. A dummy further off shows for the
            # few seconds after a hit and then no more: what the swords did to it cannot be read, hit or miss.
            got["outcome"]["lost"] = not look()["enemies"]
        row = {"cmd": "run", "tag": tag, "i": i, "waits": waits, **{k: x for k, x in got.items() if k != "targets"}}
        rows.append(row)
        keep(row)
        o = got.get("outcome") or {}
        if got.get("ok"):
            print(f"{i + 1:4d}  skill {got.get('skill')} {got.get('kind'):5s} d={got.get('d'):.3f} phi={got.get('phi'):7.1f} deg={got.get('bearing'):7.1f}  ->  {said(o)}", flush=True)
        else:
            print(f"{i + 1:4d}  not cast: {got.get('why')}", flush=True)
    if a.move:  # leave him in plain sight: whoever starts the next run looks for him first
        goto(0.6, -100.0, tol=0.07, tries=4)
    print(summary(rows))


if __name__ == "__main__":
    main()
