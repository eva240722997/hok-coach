"""What the game's own hero list says of a hero: his class, and the lanes he is usually played on.

Both are columns of `kb/heroes.csv`, filled from the official page by `tools/official_heroes.py`, never from memory
of the game. A hero the page does not have is one of whom nothing is known here, with one exception: a hero of the
global version who plays another's skills (the table's `kit_of`: 法提赫 plays 曹操's) is taken to be of that hero's
class and lanes.
"""

from __future__ import annotations

import csv
import itertools
from functools import lru_cache

from .paths import KB

ROLES = ("clash", "jungle", "mid", "farm", "roam")  # the five places of a side, as the page's lanes name them
UNLISTED = 3  # what it costs a sharing-out to put a hero where the page does not have him: more than his last listed lane (the third, 2)
UNKNOWN = 1  # ...and to put a hero the page does not have anywhere: as likely there as another on his second lane


@lru_cache(maxsize=1)
def table() -> dict[str, dict[str, list[str]]]:
    """Every hero by his Chinese name: {"classes": [...], "lanes": [...]}, the main one first."""
    out: dict[str, dict[str, list[str]]] = {}
    kits: dict[str, list[dict[str, list[str]]]] = {}
    by_id: dict[str, str] = {}
    plays: dict[str, str] = {}
    with (KB / "heroes.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            name = (r.get("cname") or "").strip()
            if not name:
                continue
            found = {"classes": [c for c in (r.get("class"), r.get("class2")) if c], "lanes": [x for x in (r.get("lanes") or "").split("|") if x]}
            out[name] = found
            if "(" in name:
                kits.setdefault(name.split("(")[0], []).append(found)
            if r.get("ename"):
                by_id[r["ename"]] = name
            if r.get("global_art") == "only global" and r.get("kit_of") and not found["classes"] and not found["lanes"]:
                plays[name] = r["kit_of"]
    for name, of in plays.items():  # the page is the mainland's and has no hero of the global version only
        if of in by_id:
            out[name] = {k: list(v) for k, v in out[by_id[of]].items()}
    for name, rows in kits.items():  # a hero in several kits is named without the kit by the readers, and which kit he plays is not read: only what all his kits share is known of him
        out.setdefault(name, {k: [v for v in rows[0][k] if all(v in r[k] for r in rows)] for k in ("classes", "lanes")})
    return out


def classes(hero: str) -> list[str]:
    return list(table().get(hero, {}).get("classes", []))


def lanes(hero: str) -> list[str]:
    return list(table().get(hero, {}).get("lanes", []))


def _cost(hero: str, role: str) -> int:
    usual = lanes(hero)
    return UNKNOWN if not usual else usual.index(role) if role in usual else UNLISTED


@lru_cache(maxsize=512)
def usual(heroes: tuple[str, ...]) -> dict[str, str]:
    """Which of a side's five is usually its mid laner and which its jungler, by the page alone.

    The five places are shared out among the five every way there is, and a way costs each hero the place of that
    role in his own list. A role is named only when every cheapest way gives it to the same hero: two junglers on a
    side, or none, name nobody. It is a guess from what is usual, there from the first second; what is seen on the
    lanes (`state._roles`) is the reading, and replaces it."""
    if len(heroes) != len(ROLES):
        return {}
    ways = [(sum(_cost(h, r) for h, r in zip(heroes, order)), order) for order in itertools.permutations(ROLES)]
    least = min(cost for cost, _ in ways)
    best = [order for cost, order in ways if cost == least]
    out = {}
    for role in ("mid", "jungle"):
        holders = {heroes[order.index(role)] for order in best}
        if len(holders) == 1:
            out[role] = holders.pop()
    return out
