"""A judge for the coach: each call on a recorded game beside what its player did next.

Nobody follows the coach's calls on a recording, so a call cannot be scored by what it
earned. What can be set beside it is what the player did in the half minute after it,
and what that paid him. Two kinds of bad call show without a reader's judgement, and are
counted: a call that sent the player away from enemies beside him when his group was no
smaller than theirs (and whether he, staying, then made a kill), and a death soon after
a question in which nothing sent him away. Whether a call matched the player's next
move is read by eye from the lines of a run.

A run asks the model once for every step: each question is paid for.
"""

from __future__ import annotations

import re
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass

from .. import library
from .. import state as S
from ..schema.state import Event, EventType
from . import agent as A

AFTER_S = 30.0  # what the player did and earned is looked at for this long after a question
STEPS_S = (5, 10, 15, 20)  # where he was, this long after it
AT_CAMP = 0.10  # a camp that went while he stood this near was taken by him
DIED_S = 10.0  # a death this soon after a question is one the coach could have warned of
AWAY = ("撤", "退", "别追", "不要追", "别打", "回自家", "回头", "回去")  # a call with one of these sends the player away from where he is
ERRORS = 3  # a run stops after this many failed questions in a row
HOPELESS = ("credits", "auth")  # and at the first of these: asking again changes nothing
KEPT = ("speak", "fact", "call", "read", "urgency", "held", "unsaid", "error", "message", "latency_s", "cost_usd", "usage")
COUNTS = ("asks", "calls", "held", "wave", "to_lane", "away_even", "then_kill", "warned", "died_unwarned", "repeats")
WAVE = ("兵", "清线", "吃线", "接线", "收线", "中线")  # a call with one of these speaks of the wave
PLACED = re.compile(r"身后|后面|身边|那边靠")  # ...unless it says where to stand in the fight: "退到关羽身后" is not leaving
TO_LANE = re.compile(r"回(到|去)?(发育路|对抗路|中路|上路|下路|线上|自己的线|中线)")  # ...and one worded so sends him back to a lane


def store(tag: str) -> str:
    return f"judge_{tag}.json"


@dataclass
class Record:
    """What the player of a recorded game did: the game as the coach is shown it, every event, each rise of his gold, his slot and where the camps are."""

    game: A.Game
    events: list[Event]
    rises: list[tuple[float, int]]
    me: int
    places: dict[str, tuple[float, float]]

    @classmethod
    def of(cls, video_id: str, role: str | None = None, hero: str | None = None) -> Record:
        game = A.load(video_id, role, hero)
        states, events = S.fuse(video_id)
        income = S.Income()
        for f in json.loads((library.video_dir(video_id) / "hud.json").read_text(encoding="utf-8"))["frames"]:
            c = f.get("clean") or {}
            if c.get("game_s") is not None and str(c.get("match")) == str(game.states[0]["m"]):
                income.read(c["game_s"], c.get("gold"))
        return cls(game, events, list(income.rises), next(h.slot for h in states[0].heroes if h.is_self), {name: (x["x"], x["y"]) for name, x in S.sites_pov().items()})

    def me_at(self, g: float) -> dict:
        i = self.game.at_game(g)
        return self.game.states[i]["s"]["me"] if i is not None else {}


def after(rec: Record, g: float) -> dict:
    """What the player did in the half minute after game time `g`: where he was, the camps he took, his kills and deaths, and what he earned."""
    took = []
    for e in rec.events:
        dt = e.game_time_s - g
        if not 0 < dt <= AFTER_S:
            continue
        if e.type is EventType.CAMP_TAKEN:
            p, c = rec.me_at(e.game_time_s).get("pos"), rec.places.get(e.detail["camp"])
            if p and c and math.dist(p, c) <= AT_CAMP:
                took.append({"in_s": round(dt), "what": S.label(e.detail["camp"])})
        elif e.type is EventType.KILL and rec.me in e.actors:
            took.append({"in_s": round(dt), "what": "kill"})
        elif e.type is EventType.KILL and e.victim == rec.me:
            took.append({"in_s": round(dt), "what": "death"})
    return {"zones": [rec.me_at(g + d).get("zone") or "?" for d in STEPS_S], "took": took, "gold": sum(r for at, r in rec.rises if g < at <= g + AFTER_S)}


def run(rec: Record, lo: float, hi: float, every: float, mode: A.Mode, coach) -> Iterator[dict]:
    """The coach asked every `every` seconds of game time from `lo` to `hi`, with its memory of the game as on the page. One row a question."""
    said: list[A.Said] = []
    failed, g = 0, lo
    while g <= hi and failed < ERRORS:
        i = rec.game.at_game(g)
        if i is not None:
            now = rec.game.states[i]
            out = coach.tick(rec.game, now["t"], said, span_s=every, mode=mode)
            failed = ERRORS if out.get("error") in HOPELESS else failed + 1 if out.get("error") else 0
            yield {
                "g": now["g"],
                "clock": A.clock(now["g"]),
                "zone": now["s"]["me"].get("zone"),
                "near": now["s"].get("near_me"),
                "out": {k: out.get(k) for k in KEPT},
                "cards": [c["title"] for c in out.get("cards") or []],
                "brief": out.get("brief"),
                "after": after(rec, now["g"]),
            }
        g += every


def line(row: dict) -> str:
    o, a = row["out"], row["after"]
    said = f"ERROR {o['error']}" if o.get("error") else "—" if not o.get("speak") else f"{o['fact']}，{o['call']}" if o.get("fact") else o["call"]
    took = ", ".join(f"+{x['in_s']}s {x['what']}" for x in a["took"]) or "took nothing"
    return f"{row['clock']} [{row['zone'] or '?'}] {said}  | then {' > '.join(a['zones'])} | {took} | +{a['gold']} gold in {AFTER_S:.0f} s"


def tally(rows: list[dict]) -> dict:
    """The judge's counts of one run of one game.

    `away_even`: calls that sent the player away while enemies stood beside him and his
    group (he and the teammates beside him) was no smaller than theirs; `then_kill`: those
    after which he, having stayed, made a kill within the half minute. `warned`: calls that
    sent him away when he was outnumbered. `died_unwarned`: deaths within `DIED_S` of a
    question when neither it nor the one before sent him away. `repeats`: calls worded
    like the call before. `held`: calls the model made that were not said, being too soon
    after the last or worded like a recent one. `wave`: calls that speak of the wave;
    `to_lane`: calls that send him back to a lane. A question the model did not answer is
    not counted.
    """
    n: dict = dict.fromkeys(COUNTS, 0) | {"cost_usd": 0.0}
    last, last_away = "", False
    for r in rows:
        o = r["out"]
        n["cost_usd"] += o.get("cost_usd") or 0.0
        if o.get("error"):
            continue
        n["asks"] += 1
        near = r.get("near") or {}
        mine, theirs = 1 + len(near.get("allies") or []), len(near.get("enemies") or [])
        took = r["after"]["took"]
        call = (o.get("call") or "") if o.get("speak") else ""
        away = any(w in call for w in AWAY) and not PLACED.search(call)
        n["held"] += bool(o.get("held"))
        if call:
            n["calls"] += 1
            said = f"{o.get('fact') or ''}，{call}"
            n["wave"] += any(w in said for w in WAVE)
            n["to_lane"] += bool(TO_LANE.search(said))
            n["repeats"] += bool(last) and A.alike(last, call) >= A.ALIKE
            if away and theirs and mine >= theirs:
                n["away_even"] += 1
                n["then_kill"] += any(x["what"] == "kill" for x in took)
            n["warned"] += away and mine < theirs
            last = call
        n["died_unwarned"] += any(x["what"] == "death" and x["in_s"] <= DIED_S for x in took) and not (away or last_away)
        last_away = away
    n["cost_usd"] = round(n["cost_usd"], 4)
    return n


def total(tallies: list[dict]) -> dict:
    return {k: round(sum(t[k] for t in tallies), 4) for k in (*COUNTS, "cost_usd")}


def summary(n: dict) -> str:
    return (
        f"{n['calls']} calls in {n['asks']} questions (${n['cost_usd']:.2f}), {n['held']} more held back; of the wave: {n['wave']}; back to a lane: {n['to_lane']}; sent away from enemies beside him when not outnumbered: {n['away_even']}"
        f" (he stayed and made a kill: {n['then_kill']}); sent away when outnumbered: {n['warned']}; died within {DIED_S:.0f} s unwarned: {n['died_unwarned']}; calls repeating the one before: {n['repeats']}"
    )
