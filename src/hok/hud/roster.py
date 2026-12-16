"""Read the ten heroes of a match off the loading screen.

The loading screen shows two rows of five cards. Each card names its hero in text, so no
picture matching is needed: on-device text recognition reads every card from an enlarged
crop and the lines are matched to the English names in `kb/heroes.csv`. The player's own
card is the one whose name plate is lit gold; its row is the player's team.

    uv run python -m hok.hud.roster <video_id>

The result goes into the video's meta.json (stage `roster`) and the minimap reader uses it
to narrow the heroes it chooses from. A video cut to start inside the match has no loading
screen; its roster has to come from the scoreboard instead (not built yet).
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import cv2
import numpy as np

from .. import library, ocr
from ..frames import read_frames
from ..paths import KB

PERCENT = re.compile(r"^\d{1,3}\s?%$")


@dataclass
class Card:
    hero: str | None  # mainland name from kb/heroes.csv; None when no line matched a hero
    hero_as_read: str | None
    player: str | None
    lines: list[str] = field(default_factory=list)
    is_self: bool = False


@dataclass
class Roster:
    video_t: float
    ally: list[Card]
    enemy: list[Card]

    @property
    def me(self) -> str | None:
        return next((c.hero for c in self.ally if c.is_self), None)


def hero_names() -> dict[str, str]:
    """Hero name as a card prints it (English in lower case, or Chinese) -> mainland name."""
    with open(KB / "heroes.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {r["en_name"].strip().lower(): r["cname"] for r in rows if r["en_name"].strip()} | {r["cname"]: r["cname"] for r in rows}


def match_hero(line: str, names: dict[str, str]) -> tuple[str, float] | None:
    s = line.strip().lower()
    if s in names:
        return names[s], 1.0
    if len(s) < 3 or not s.isascii():  # a Chinese name is two or three characters: only an exact match counts
        return None
    best = max(names, key=lambda n: SequenceMatcher(None, s, n).ratio())
    ratio = SequenceMatcher(None, s, best).ratio()
    return (names[best], ratio) if ratio >= 0.8 else None


def percents(texts: list[ocr.Text]) -> list[ocr.Text]:
    return [t for t in texts if PERCENT.match(t.s.strip())]


def read_roster(frame: np.ndarray, video_t: float = 0.0) -> Roster | None:
    """The roster on a loading-screen frame, or None when the frame is not one."""
    marks = percents(ocr.read(frame))
    if len(marks) < 8:
        return None
    split = float(np.median([t.cy for t in marks]))
    rows = [sorted([t for t in marks if t.cy < split], key=lambda t: t.cx), sorted([t for t in marks if t.cy >= split], key=lambda t: t.cx)]
    if any(len(r) < 4 for r in rows):
        return None
    u = float(np.median(np.diff([t.cx for t in max(rows, key=len)])))  # distance between neighbouring cards
    names = hero_names()
    H, W = frame.shape[:2]
    cards: list[list[Card]] = []
    glow: list[list[float]] = []
    for row in rows:
        cards.append([])
        glow.append([])
        for t in row:
            # the card's text block sits above its loading percentage
            x0, x1 = max(int(t.cx - 0.875 * u), 0), min(int(t.cx + 0.18 * u), W)
            y0, y1 = max(int(t.cy - 0.55 * u), 0), max(int(t.cy - 0.04 * u), 1)
            crop = cv2.resize(frame[y0:y1, x0:x1], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            lines = [r.s.strip() for r in sorted(ocr.read(crop, languages=("en-US", "zh-Hans")), key=lambda r: r.y)]
            hits = [(i, match_hero(s, names)) for i, s in enumerate(lines)]
            hits = [(i, m) for i, m in hits if m]
            if hits:
                i, (hero, _) = max(hits, key=lambda h: h[1][1])
                player = next((s for s in lines[i + 1 :] if len(s) >= 3), None)
                cards[-1].append(Card(hero, lines[i], player, lines))
            else:
                cards[-1].append(Card(None, None, None, lines))
            plate = frame[max(int(t.cy - 0.245 * u), 0) : max(int(t.cy - 0.12 * u), 1), max(int(t.cx - 0.77 * u), 0) : int(t.cx + 0.12 * u)].reshape(-1, 3).mean(0)
            glow[-1].append(float((plate[2] + plate[1]) / 2 - plate[0]))  # gold = red and green well above blue
    flat = sorted(g for row in glow for g in row)
    own_row = int(np.argmax([max(row) for row in glow]))
    if flat[-1] - flat[-2] >= 15:  # one plate clearly stands out
        cards[own_row][int(np.argmax(glow[own_row]))].is_self = True
    else:
        own_row = 1  # no lit plate found: fall back to the layout seen so far, own team in the lower row
    return Roster(video_t, cards[own_row], cards[1 - own_row])


def find(video_id: str, until_s: float = 240.0) -> Roster | None:
    """Look for the loading screen in the opening of a video; the last frame of it is the most complete."""
    best = None
    seen = False
    for t, frame in read_frames(library.source_path(video_id), 0.5, 0, until_s):
        if len(percents(ocr.read(frame))) >= 6:  # the fast mode reads 100% as ioo%
            seen = True
            got = read_roster(frame, t)
            if got and (best is None or sum(c.hero is not None for c in got.ally + got.enemy) >= sum(c.hero is not None for c in best.ally + best.enemy)):
                best = got
        elif seen:
            break
    return best


def roster_for(video_id: str, redo: bool = False) -> dict | None:
    """The stored roster of a video ({"ally": [...], "enemy": [...], "me": ...}), found now if it is not stored yet."""
    meta = library.load(video_id)
    done = meta.stages.get("roster")
    if done and not redo:
        return done.outputs or None
    r = find(video_id)
    if r is None:
        library.mark_stage(meta, "roster", {}, {})
        return None
    out = {
        "source": "loading_screen",
        "video_t": r.video_t,
        "ally": [c.hero for c in r.ally],
        "enemy": [c.hero for c in r.enemy],
        "me": r.me,
        "players": {"ally": [c.player for c in r.ally], "enemy": [c.player for c in r.enemy]},
        "unmatched": [c.lines for c in r.ally + r.enemy if c.hero is None],
    }
    library.mark_stage(meta, "roster", {}, out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_id")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    r = roster_for(args.video_id, args.redo)
    if not r:
        print(f"{args.video_id}: no loading screen found")
        return
    print(f"{args.video_id}: loading screen at {r['video_t']:.0f} s")
    print("  own team:", " ".join(h or "?" for h in r["ally"]), f"(me: {r['me'] or '?'})")
    print("  enemy:   ", " ".join(h or "?" for h in r["enemy"]))
    for lines in r["unmatched"]:
        print("  no hero matched on a card that reads:", lines)


if __name__ == "__main__":
    main()
