"""Read the ten heroes of a match off the loading screen, or off the scoreboard.

The loading screen shows two rows of five cards. Each card names its hero in text, so no
picture matching is needed: on-device text recognition reads every card from an enlarged
crop and the hero's line is matched to the names in `kb/heroes.csv`, English or Chinese
(the global client prints either, by the language it is set to). A card prints the skin's
name, the hero's and the player's, one under the other, and the hero's is told by its
place: a skin can be named after another hero (the skin 曹操 of 法提赫) and a player after
one too (a handle that begins with Allain was taken for 亚连). The player's own card is the one whose name plate is lit gold; its row
is the player's team. Every frame of the loading screen is read and each seat goes to the
hero most of them gave it.

    uv run python -m hok.hud.roster <video_id>

The result goes into the video's meta.json (stage `roster`) and the minimap reader uses it
to narrow the heroes it chooses from.

A video cut to start inside the match has no loading screen, and the mainland client's
loading screen is laid out differently and is not read. For those the roster comes from
the scoreboard, which the mainland client prints with a hero name on every row: any frame
of the stored text sweep (`hok.hud.screen_text`) with two columns of hero names is a
scoreboard, and the frames of one match vote. The player's own row is the lit one; its
column is the player's team. A video with several matches gets one roster for each.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import cv2
import numpy as np

from .. import library, ocr
from ..frames import frame_at, read_frames
from ..paths import KB

PERCENT = re.compile(r"^\d{1,3}\s?%$")
# How far above a card's loading percentage its hero's name is printed, in card widths. Measured on three loading
# screens (two of 1920x1080 in English, one of 1920x1200 in Chinese): the hero's line 0.31 to 0.33, the skin's
# above it 0.40 to 0.43, the player's below it 0.16 to 0.18
HERO_UP = (0.27, 0.37)
# The recogniser reads a card well only with the card's own language first: a Chinese card read with English first
# came out as "C21K DO D1", and an English one with Chinese first lost 3 names of 20 ("Hou Y", "FBai")
ORDERS = (("en-US", "zh-Hans"), ("zh-Hans", "en-US"))
# What text recognition makes of a rare one-character hero name on the scoreboard, as seen in the library.
# what the text recogniser makes of a one-character hero name it does not know; none of these is a hero name itself
LOOKALIKE = {"罪": "暃", "呈": "暃", "菲": "暃"}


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
    names = {r["en_name"].strip().lower(): r["cname"] for r in rows if r["en_name"].strip()} | {r["cname"]: r["cname"] for r in rows}
    # A hero with several kits (元流之子(坦克), 元流之子(法师), ...) is printed without the kit: the family name stands for all of them.
    for r in rows:
        if "(" in r["cname"]:
            names.setdefault(r["cname"].split("(")[0], r["cname"].split("(")[0])
    return names


def expand(heroes: list[str]) -> list[str]:
    """A roster's names as the minimap reader knows them: a family name becomes each of its kits."""
    with open(KB / "heroes.csv", encoding="utf-8", newline="") as f:
        known = [r["cname"] for r in csv.DictReader(f)]
    out = []
    for h in heroes:
        out.extend([h] if h in known else [k for k in known if k.startswith(f"{h}(")] or [h])
    return out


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


def read_card(frame: np.ndarray, t: ocr.Text, u: float, names: dict[str, str]) -> Card:
    """One card, from the text above its loading percentage `t`; `u` is the distance between neighbouring cards."""
    H, W = frame.shape[:2]
    x0, x1 = max(int(t.cx - 0.875 * u), 0), min(int(t.cx + 0.18 * u), W)
    y0, y1 = max(int(t.cy - 0.55 * u), 0), max(int(t.cy - 0.04 * u), 1)
    crop = cv2.resize(frame[y0:y1, x0:x1], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    best, score = None, 0.0
    for order in ORDERS:
        rows = sorted(ocr.read(crop, languages=order), key=lambda r: r.y)
        lines = [r.s.strip() for r in rows]
        if best is None:
            best = Card(None, None, None, lines)
        for i, r in enumerate(rows):
            m = match_hero(lines[i], names) if HERO_UP[0] <= (t.cy - (y0 + r.cy / 3)) / u <= HERO_UP[1] else None
            if m and m[1] > score:
                score = m[1]
                best = Card(m[0], lines[i], next((s for s in lines[i + 1 :] if len(s) >= 3), None), lines)
        if score == 1.0:
            break
    return best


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
    cards: list[list[Card]] = []
    glow: list[list[float]] = []
    for row in rows:
        cards.append([])
        glow.append([])
        for t in row:
            cards[-1].append(read_card(frame, t, u, names))  # the card's text block sits above its loading percentage
            plate = frame[max(int(t.cy - 0.245 * u), 0) : max(int(t.cy - 0.12 * u), 1), max(int(t.cx - 0.77 * u), 0) : int(t.cx + 0.12 * u)].reshape(-1, 3).mean(0)
            glow[-1].append(float((plate[2] + plate[1]) / 2 - plate[0]))  # gold = red and green well above blue
    flat = sorted(g for row in glow for g in row)
    own_row = int(np.argmax([max(row) for row in glow]))
    if flat[-1] - flat[-2] >= 15:  # one plate clearly stands out
        cards[own_row][int(np.argmax(glow[own_row]))].is_self = True
    else:
        own_row = 1  # no lit plate found: fall back to the layout seen so far, own team in the lower row
    return Roster(video_t, cards[own_row], cards[1 - own_row])


def voted(looks: list[Roster]) -> Roster | None:
    """One roster out of every look at a loading screen: each seat goes to the hero most looks gave it.

    A name is misread in one frame and read in the next (吕布 came out as 昌布 in the last frame of a screen that
    had given it six times). Looks with a card missing only count when no look has all ten."""
    whole = [r for r in looks if len(r.ally) == 5 and len(r.enemy) == 5 and any(c.is_self for c in r.ally)]
    if not whole:
        return max(looks, key=lambda r: sum(c.hero is not None for c in r.ally + r.enemy), default=None)
    out = whole[-1]  # the last frame is the most complete
    me = Counter(next(i for i, c in enumerate(r.ally) if c.is_self) for r in whole).most_common(1)[0][0]
    for side in ("ally", "enemy"):
        for i, card in enumerate(getattr(out, side)):
            said = Counter(getattr(r, side)[i].hero for r in whole if getattr(r, side)[i].hero).most_common(1)
            if said and said[0][0] != card.hero:
                seen = next(getattr(r, side)[i] for r in reversed(whole) if getattr(r, side)[i].hero == said[0][0])
                card.hero, card.hero_as_read, card.player = seen.hero, seen.hero_as_read, card.player or seen.player
            card.is_self = side == "ally" and i == me
    return out


def find(video_id: str, until_s: float = 240.0) -> Roster | None:
    """Look for the loading screen in the opening of a video, and read every frame of it."""
    looks = []
    seen = False
    for t, frame in read_frames(library.source_path(video_id), 0.5, 0, until_s):
        if len(percents(ocr.read(frame))) >= 6:  # the fast mode reads 100% as ioo%
            seen = True
            got = read_roster(frame, t)
            if got:
                looks.append(got)
        elif seen:
            break
    return voted(looks)


def boards(frames: list[dict], names: dict[str, str]) -> list[dict]:
    """The frames of a text sweep that show the scoreboard: hero names in two columns, eight or more."""
    out = []
    for f in frames:
        hits = []
        for s, _conf, x, y, w, h in f["texts"]:
            s = s.strip()
            hero = names.get(LOOKALIKE.get(s, s)) if not s.isascii() else names.get(s.lower()) if len(s) >= 3 else None
            if hero:
                hits.append({"hero": hero, "x": x, "y": y, "w": w, "h": h})
        if len(hits) < 8:
            continue
        hits.sort(key=lambda a: a["x"])
        gaps = [b["x"] - a["x"] for a, b in zip(hits, hits[1:])]
        cut = int(np.argmax(gaps)) + 1
        left, right = hits[:cut], hits[cut:]
        tall = float(np.median([a["h"] for a in hits]))
        # names of one column start at one x; the columns are far apart
        if 3 <= len(left) <= 5 and 3 <= len(right) <= 5 and max(gaps) >= 8 * tall and all(col[-1]["x"] - col[0]["x"] <= 1.5 * tall for col in (left, right)):
            out.append({"t": f["t"], "left": left, "right": right})
    return out


def own_row(frame: np.ndarray, board: dict) -> tuple[str, str] | None:
    """(side, hero) of the player's own row: the one whose player name is printed in gold.

    Teammates' names are in the team's colour and the enemy's in the other (blue and red, or
    red and blue when the player is on the red side), so gold is the one mark that does not
    depend on the side. None when no row stands out.
    """
    rows = []
    for side in ("left", "right"):
        for a in board[side]:
            # the player names form a column that starts about four text heights right of the hero names
            x0, y0 = int(a["x"] + 3.7 * a["h"]), int(a["y"])
            band = frame[y0 : y0 + int(a["h"]), x0 : x0 + int(5.8 * a["h"])].reshape(-1, 3).astype(float)
            if len(band) < 50:
                continue
            letters = band[band.max(axis=1) >= np.percentile(band.max(axis=1), 85)]  # the bright part of the band is its letters
            blue, green, red = letters.mean(axis=0)
            rows.append((min(red, green) - blue, side, a["hero"]))
    if len(rows) < 6:
        return None
    rows.sort(reverse=True)
    # measured on pov_cb52dfb6: the gold name +15 to +29, team-coloured names -19 to -57
    return (rows[0][1], rows[0][2]) if rows[0][0] >= 0 and rows[0][0] - rows[1][0] >= 25 else None


def reread(frame: np.ndarray, x: float, y: float, h: float, names: dict[str, str]) -> str | None:
    """Read one name cell of the scoreboard again from an enlarged crop: a one-character name is often missed in the full frame."""
    crop = frame[max(int(y - 0.4 * h), 0) : int(y + 1.4 * h), max(int(x - 0.5 * h), 0) : int(x + 4.2 * h)]
    if not crop.size:
        return None
    big = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    for t in ocr.read(big, languages=("zh-Hans", "en-US")):
        hero = names.get(LOOKALIKE.get(t.s.strip(), t.s.strip())) or names.get(t.s.strip().lower())
        if hero:
            return hero
    return None


def seats(here: Counter, there: Counter, frames: int) -> list[str]:
    """The five heroes of one column, from how often each name was read in it over a match's scoreboard frames."""
    need = max(1, round(0.2 * frames))  # a name read once among many frames is a misread or a neighbouring match
    team = [h for h, n in here.most_common() if n >= need and n > there[h]][:5]
    # a column has five rows: a seat still empty goes to a name read there twice or more, however rarely
    # (a one-character name is missed in most frames)
    return team + [h for h, n in here.most_common() if h not in team and n >= 2 and n > there[h]][: 5 - len(team)]


def from_scoreboard(video_id: str) -> list[dict]:
    """One roster per match, voted by every scoreboard frame of the stored text sweep; [] without a sweep or a scoreboard."""
    vdir = library.video_dir(video_id)
    if not (vdir / "screen_text.json").exists():
        return []
    names = hero_names()
    seen = boards(json.loads((vdir / "screen_text.json").read_text(encoding="utf-8"))["frames"], names)
    spans = []  # (first video second, last video second, match number)
    if (vdir / "timeline.json").exists():
        for m in json.loads((vdir / "timeline.json").read_text(encoding="utf-8"))["matches"]:
            spans.append((m["segments"][0]["video_start"], m["segments"][-1]["video_end"], m["match"]))
    by_match: dict[int, list[dict]] = {}
    for b in seen:
        # the match whose stretch of video the frame lies in, or lies nearest to
        match = min(spans, key=lambda sp: max(sp[0] - b["t"], b["t"] - sp[1], 0.0))[2] if spans else 1
        by_match.setdefault(match, []).append(b)
    src = library.source_path(video_id)
    out = []
    for match, group in sorted(by_match.items()):
        votes = {side: Counter(a["hero"] for b in group for a in b[side]) for side in ("left", "right")}
        teams = {"left": seats(votes["left"], votes["right"], len(group)), "right": seats(votes["right"], votes["left"], len(group))}
        own: Counter = Counter()
        fullest = sorted(group, key=lambda b: -(len(b["left"]) + len(b["right"])))[:5]
        for b in fullest:
            try:
                frame = frame_at(src, b["t"])
            except ValueError:
                continue
            lit = own_row(frame, b)
            if lit:
                own[lit] += 1
            # a row whose name was not read: the rows of the two columns are level, so the other column says where it is
            for side, other in (("left", "right"), ("right", "left")):
                if len(teams[side]) >= 5 or not b[side]:
                    continue
                for a in b[other]:
                    if all(abs(a["y"] - c["y"]) > 0.6 * a["h"] for c in b[side]):
                        hero = reread(frame, b[side][0]["x"], a["y"], a["h"], names)
                        if hero and hero not in teams[side] and hero not in teams[other]:
                            teams[side].append(hero)
        (side, me), n = own.most_common(1)[0] if own else (("left", None), 0)
        other = "right" if side == "left" else "left"
        out.append({
            "match": match,
            "video_t": group[0]["t"],
            "frames": len(group),
            "ally": teams[side],
            "enemy": teams[other],
            "me": me,
            "own_row_seen": f"{n} of {len(fullest)} frames looked at",
            "own_team": f"{side} column" + ("" if me else ", assumed: no row stood out"),
        })
    return out


def roster_for(video_id: str, redo: bool = False) -> dict | None:
    """The stored roster of a video ({"ally": [...], "enemy": [...], "me": ...}), found now if it is not stored yet.

    The loading screen is tried first, then the scoreboard. With several matches in the video
    the top level is the first match and "matches" lists them all.
    """
    meta = library.load(video_id)
    done = meta.stages.get("roster")
    swept = (library.video_dir(video_id) / "screen_text.json").exists()
    # an empty result from before the video was swept is worth another try once it is
    if done and not redo and (done.outputs or done.params.get("scoreboard_tried") or not swept):
        return done.outputs or None
    r = find(video_id) if redo or not done else None
    if r is None:
        matches = from_scoreboard(video_id)
        if not matches:
            library.mark_stage(meta, "roster", {"scoreboard_tried": swept}, {})
            return None
        first = matches[0]
        out = {"source": "scoreboard", "video_t": first["video_t"], "ally": first["ally"], "enemy": first["enemy"], "me": first["me"], "matches": matches, "unmatched": []}
        library.mark_stage(meta, "roster", {"scoreboard_tried": True}, out)
        return out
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
        print(f"{args.video_id}: no loading screen read and no scoreboard found (the scoreboard needs the text sweep: hok.hud.screen_text)")
        return
    for m in r.get("matches") or [r]:
        where = f"match {m['match']}, scoreboard in {m['frames']} frames from" if "match" in m else "loading screen at"
        print(f"{args.video_id}: {where} {m['video_t']:.0f} s")
        print("  own team:", " ".join(h or "?" for h in m["ally"]), f"(me: {m['me'] or '?'})" + (f"  [{m['own_team']}; own row {m['own_row_seen']}]" if "own_team" in m else ""))
        print("  enemy:   ", " ".join(h or "?" for h in m["enemy"]))
    for lines in r["unmatched"]:
        print("  no hero matched on a card that reads:", lines)


if __name__ == "__main__":
    main()
