"""Knowledge cards on disk: print a transcript for reading, load the cards, check them.

A card is one piece of advice a coach gave, with the place it was said. The check is
mechanical and is what keeps a card honest: its quote has to be in the transcript of
the cited video, inside the cited span.

    kb/cards/<role>/<video_id>.yaml

    video: teach_1416e89f
    cards:
      - id: 1416e89f-01
        title: ...
        kind: rule
        ...
        evidence:
          - {video_id: teach_1416e89f, t_start_s: 83.0, t_end_s: 91.5, quote: "..."}

    uv run hok script <video_id>      # the transcript as "[m:ss.s] line", for reading
    uv run hok cards [video_id ...] [--role mid]   # check the cards, print the tally
"""

from __future__ import annotations

import csv
import difflib
import json
from pathlib import Path

import yaml
from pydantic import ValidationError

from .. import library, paths
from ..schema.knowledge import Card
from ..schema.video import ID_PREFIX, VideoKind
from .subtitles import STORE, plain

CARDS = paths.KB / "cards"
SLACK = 2.0  # seconds a cited span may reach past the cues it quotes
LONGEST = 120.0  # a quote spans one thought, not a chapter
ALIKE = 0.9  # a quote may differ from the reading by a misread character put right, not by more
PAUSE = 1.5  # a gap this long between lines starts a new paragraph of the script


def cues(video_id: str) -> list[dict] | None:
    p = library.video_dir(video_id) / STORE
    return json.loads(p.read_text())["cues"] if p.exists() else None


def stamp(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def by_line(source_id: str) -> bool:
    """An article: positions in it are sentence numbers, not seconds."""
    return source_id.startswith(ID_PREFIX[VideoKind.ARTICLE] + "_")


def place(source_id: str, t: float) -> str:
    return f"sentence {int(t)}" if by_line(source_id) else stamp(t)


def script(video_id: str) -> str:
    """The transcript for reading: one line a cue, its start in seconds and as m:ss, a blank line at a pause.

    An article: one line a sentence with its number, a blank line between paragraphs.
    """
    if by_line(video_id):
        out, para = [], None
        for c in cues(video_id) or []:
            if para is not None and c.get("para") != para:
                out.append("")
            out.append(f"{int(c['t0']):5d}  {c['text']}")
            para = c.get("para")
        return "\n".join(out)
    out, last = [], None
    for c in cues(video_id) or []:
        if last is not None and c["t0"] - last > PAUSE:
            out.append("")
        game = f"  (game {int(c['game_s'] // 60)}:{int(c['game_s'] % 60):02d})" if c.get("game_s") is not None else ""
        out.append(f"{c['t0']:7.1f}  {stamp(c['t0']):>7}  {c['text']}{game}")
        last = c["t1"]
    return "\n".join(out)


def spoken(cs: list[dict], t0: float, t1: float) -> str:
    """Everything said between two times, as one run of characters."""
    return "".join(plain(c["text"]) for c in cs if c["t1"] > t0 and c["t0"] < t1)


def found(quote: str, said: str) -> float:
    """How well a quote is found in what was said: 1.0 word for word, lower with characters changed."""
    q = plain(quote)
    if not q or not said:
        return 0.0
    if q in said:
        return 1.0
    blocks = [b for b in difflib.SequenceMatcher(None, q, said, autojunk=False).get_matching_blocks() if b.size]
    if not blocks:
        return 0.0

    def fit(lo: int, hi: int) -> float:
        return difflib.SequenceMatcher(None, q, said[max(0, lo) : hi], autojunk=False).ratio()

    # the stretch of the transcript from the quote's first shared character to its last: right when the quote
    # leaves out a stray mark in the middle
    first, last = blocks[0], blocks[-1]
    best = fit(first.b - first.a, last.b + last.size + (len(q) - last.a - last.size))
    # the quote laid over the transcript at each run of characters the two share: right when the changed
    # character is at an end and the same character comes again close by
    for blk in blocks:
        if blk.size >= 3:
            best = max(best, fit(blk.b - blk.a, max(0, blk.b - blk.a) + len(q)))
    return best


def known() -> tuple[set[str], set[str]]:
    """Hero names and macro action ids a card may use."""
    with open(paths.KB / "heroes.csv", newline="") as f:
        heroes = {r["cname"] for r in csv.DictReader(f)}
    actions = set(yaml.safe_load((paths.KB / "taxonomy.yaml").read_text())["macro_actions"])
    return heroes, actions


def files(role: str | None = None, videos: list[str] | None = None) -> list[Path]:
    """Card files, one a video: all of them, those of one role, or those of the videos named."""
    found = sorted((CARDS / role if role else CARDS).rglob("*.yaml"))
    return [p for p in found if p.stem in videos] if videos else found


def load(role: str | None = None, videos: list[str] | None = None) -> tuple[list[Card], list[str]]:
    """The cards under kb/cards, and what could not be read as one."""
    cards, problems = [], []
    for v in videos or []:
        if not files(role, [v]):
            problems.append(f"{v}: no card file kb/cards/<role>/{v}.yaml")
    for p in files(role, videos):
        try:
            doc = yaml.safe_load(p.read_text()) or {}
        except yaml.YAMLError as e:
            problems.append(f"{p.name}: not YAML: {str(e).splitlines()[0]}")
            continue
        prefix = p.stem.split("_", 1)[-1] + "-"  # teach_1416e89f.yaml and art_1416e89f.yaml: ids 1416e89f-01, ...
        for i, raw in enumerate(doc.get("cards") or []):
            try:
                card = Card.model_validate(raw)
                cards.append(card)
                if not card.id.startswith(prefix):
                    problems.append(f"{p.name} card {card.id}: ids in this file start with {prefix}")
            except ValidationError as e:
                where = raw.get("id") if isinstance(raw, dict) else None
                problems.append(f"{p.name} card {where or i + 1}: " + "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()))
    return cards, problems


def check(cards: list[Card]) -> tuple[list[str], dict]:
    """What is wrong with the cards, and a tally of how their quotes were found."""
    heroes, actions = known()
    problems: list[str] = []
    tally = {"cards": len(cards), "quotes": 0, "word_for_word": 0, "character_put_right": 0}
    seen: set[str] = set()
    scripts: dict[str, list[dict] | None] = {}
    for c in cards:
        def bad(msg: str, c: Card = c) -> None:
            problems.append(f"{c.id}: {msg}")

        if c.id in seen:
            bad("the id is used twice")
        seen.add(c.id)
        for field in ("title", "situation", "advice"):
            if not getattr(c, field).strip():
                bad(f"{field} is empty")
        for h in [*c.heroes, *c.vs_heroes]:
            if h not in heroes:
                bad(f"unknown hero {h!r} (names are the Chinese ones in kb/heroes.csv)")
        for a in c.macro_actions:
            if a.split("(")[0] not in actions:
                bad(f"unknown macro action {a!r} (ids are in kb/taxonomy.yaml)")
        if not c.evidence:
            bad("no evidence: a card cites where the coach said it")
        for e in c.evidence:
            tally["quotes"] += 1
            if e.video_id not in scripts:
                scripts[e.video_id] = cues(e.video_id)
            cs = scripts[e.video_id]
            if cs is None:
                bad(f"no transcript for {e.video_id}")
                continue
            if not 0 <= e.t_start_s < e.t_end_s:
                bad(f"span {e.t_start_s}-{e.t_end_s} is not a span")
                continue
            if e.t_end_s - e.t_start_s > LONGEST:
                bad(f"span of {e.t_end_s - e.t_start_s:.0f} s: quote the sentence that says it, not the chapter")
            if len(plain(e.quote)) < 6:
                bad("the quote is too short to say anything")
                continue
            score = found(e.quote, spoken(cs, e.t_start_s - SLACK, e.t_end_s + SLACK))
            if score == 1.0:
                tally["word_for_word"] += 1
            elif score >= ALIKE:
                tally["character_put_right"] += 1
            else:
                bad(f"quote not found in {e.video_id} between {place(e.video_id, e.t_start_s)} and {place(e.video_id, e.t_end_s)} (alike {score:.2f}): {e.quote[:30]}")
    return problems, tally
