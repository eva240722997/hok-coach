"""The knowledge base in the form the coach reads it: a role's guide, one line a point.

A study guide (`kb/playbook/<role>.md`) is written for a person: it carries every quote and
a link to the second it was said. The coach is sent the same points in the same order,
without the quotes: the card's id, its title, whose hero it is about and against whom,
when it applies, what to do, and why. The
id is what the coach cites, and the quote behind it is looked up here to show the player.

Nothing here depends on the clock or on the order of a dictionary: the text for a role
and a hero is the same from one call to the next, so the model's prompt cache holds.
"""

from __future__ import annotations

from functools import lru_cache

from ..knowledge import playbook as P
from ..schema.knowledge import Card

GENERAL = "general"  # the guide of the cards that are for every role
ROLE_NAME = {"jungle": "打野", "mid": "中路", "farm": "发育路", "clash": "对抗路", "roam": "游走"}


def books(role: str) -> list[str]:
    """The guides a role's coach reads: its own, then the one for every role."""
    return [b for b in dict.fromkeys([role, GENERAL]) if (P.BOOKS / f"{b}.outline.txt").exists()]


def _line(ids: list[str], found: dict[str, Card]) -> str:
    c = found[ids[0]]
    same = f"（同一点：{' '.join(ids[1:])}）" if len(ids) > 1 else ""
    parts = [f"[{c.id}] {c.title}"]
    fields = (("英雄", "、".join(c.heroes)), ("对上", "、".join(c.vs_heroes)), ("何时", c.situation), ("做", c.advice), ("因", c.rationale), ("例外", "；".join(c.exceptions)))
    parts += [f"{name}：{said}" for name, said in fields if said and said.strip()]
    return "｜".join(" ".join(p.split()) for p in parts) + same


@lru_cache(maxsize=16)
def digest(role: str, hero: str | None = None) -> tuple[str, dict[str, Card]]:
    """What the coach of `role` playing `hero` is given to read, and the cards it may cite.

    A card about playing one hero is left out unless that hero is the player's.
    """
    out: list[str] = []
    index: dict[str, Card] = {}
    for book in books(role):
        doc = P.outline(book)
        found, _ = P.pool(doc["sources"])
        doc = P.expand(doc, found)
        out.append(f"# {doc['title'] or book}")
        for ch in doc["chapters"]:
            lines = []
            for pt in ch["points"]:
                ids = [i for i in pt["cards"] if i in found and (not found[i].heroes or hero in found[i].heroes)]
                if ids:
                    lines.append(_line(ids, found))
                    index.update({i: found[i] for i in ids})
            if lines:
                out += ["", f"## {ch['title']}"] + ([f"（{ch['note'].strip()}）"] if ch.get("note") else []) + lines
        out.append("")
    return "\n".join(out).strip() + "\n", index


def shown(card: Card) -> dict:
    """A card as the player sees it beside a call: the point, and the coach's own words with where they were said."""
    e = card.evidence[0] if card.evidence else None
    return {
        "id": card.id,
        "title": card.title,
        "advice": card.advice,
        "quote": e.quote if e else "",
        "by": P.author(e.video_id) if e else "",
        "link": P.link(e) if e else "",
    }
