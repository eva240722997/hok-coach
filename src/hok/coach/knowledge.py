"""The knowledge base in the form the coach reads it: the player's hero, then his role's guide, one line a point.

A study guide (`kb/playbook/<role>.md`) is written for a person: it carries every quote and
a link to the second it was said. The coach is sent the same points in the same order,
without the quotes: the card's id, its title, whose hero it is about and against whom,
when it applies, what to do, and why. The
id is what the coach cites, and the quote behind it is looked up here to show the player.

A preset is a role and a hero the player plays on it (中路 妲己), from his own list
(`kb/player.yaml`). With a hero, the guide opens with a section of that hero's own: every
card about playing him, from whichever guide holds it, under what it is about (his skills,
his lane, his fights, his items, whom he meets). The headings sort the cards and say
nothing themselves; a hero no video has taught has no section, and the coach is told so.

Nothing here depends on the clock or on the order of a dictionary: the text for a role
and a hero is the same from one call to the next, so the model's prompt cache holds.
"""

from __future__ import annotations

from functools import lru_cache

from ..knowledge import playbook as P
from ..paths import ROOT
from ..schema.knowledge import Card

GENERAL = "general"  # the guide of the cards that are for every role
ROLE_NAME = {"jungle": "打野", "mid": "中路", "farm": "发育路", "clash": "对抗路", "roam": "游走"}
HERO_HEAD = "这一局的英雄"  # the section of the player's own hero; the rules name it by these words

# What a card about a hero is filed under in his section, in the order shown. A card goes under the first of
# `SORTED_BY` that fits it. The words are the coaches' own, as their cards speak of these things: they sort a card
# and add nothing to it.
LANE = "对线、清线和刷野"  # a jungler's lane is his camps: the first hero of the jungle with cards of his own (刘备, 2026-12-18) had his clearing filed under a heading that named waves only
GEAR = "出装和铭文"
TOPICS = ("技能和连招", LANE, "抓人和支援", "团战和站位", GEAR, "对位", "其它")
GEAR_WORDS = ("出装", "装备", "铭文", "裸出", "做出", "预购", "鞋", "金身", "纯法", "半肉", "出肉")
SORTED_BY = (
    ("对位", lambda c, said, acts: bool(c.vs_heroes) or c.kind == "matchup"),
    (GEAR, lambda c, said, acts: about_gear(c)),
    ("团战和站位", lambda c, said, acts: bool(acts & {"team_fight", "protect_carry", "disengage", "group"}) or any(w in said for w in ("团战", "打团", "站位", "贴脸"))),
    ("抓人和支援", lambda c, said, acts: bool(acts & {"gank", "counter_gank", "ambush", "pick_off", "rotate", "dive"})),
    (LANE, lambda c, said, acts: bool(acts & {"clear_wave", "hold_wave"}) or any(p in ("opening", "laning") for p in c.phases) or any(w in said for w in ("清线", "补兵", "对线")) or (c.kind != "mechanic" and ("farm_own_jungle" in acts or any(w in said for w in ("刷野", "清野"))))),  # how to press the keys while clearing is a skill, not the clearing
    ("技能和连招", lambda c, said, acts: c.kind == "mechanic" or any(w in said for w in ("技能", "连招", "大招", "闪现", "普攻"))),
)


def about_gear(card: Card) -> bool:
    """Whether a card is about what to buy or which runes to carry, by its own words.

    A card about an item says 出装 or 铭文 in its title or its situation (docs/CARDS.md): the names of items are
    too many to list here. One that is also about an enemy hero is filed under 对位, and is still about gear.
    """
    return any(w in card.title + card.situation + card.advice for w in GEAR_WORDS)


def books(role: str) -> list[str]:
    """The guides a role's coach reads: its own, then the one for every role."""
    return [b for b in dict.fromkeys([role, GENERAL]) if (P.BOOKS / f"{b}.outline.txt").exists()]


def _line(ids: list[str], found: dict[str, Card], role: str | None = None) -> str:
    c = found[ids[0]]
    same = f"（同一点：{' '.join(ids[1:])}）" if len(ids) > 1 else ""
    parts = [f"[{c.id}] {c.title}"]
    elsewhere = "、".join(ROLE_NAME.get(r, r) for r in c.roles) if role and c.roles and role not in c.roles else ""  # a card of his hero that was taught on another lane says so
    fields = (("位置", elsewhere), ("英雄", "、".join(c.heroes)), ("对上", "、".join(c.vs_heroes)), ("何时", c.situation), ("做", c.advice), ("因", c.rationale), ("例外", "；".join(c.exceptions)))
    parts += [f"{name}：{said}" for name, said in fields if said and said.strip()]
    return "｜".join(" ".join(p.split()) for p in parts) + same


@lru_cache(maxsize=16)
def _book(name: str) -> tuple[dict, dict[str, Card]]:
    """A guide's outline with every line of it filled in, and the cards it draws on."""
    doc = P.outline(name)
    found, _ = P.pool(doc["sources"])
    return P.expand(doc, found), found


def topic(card: Card) -> str:
    """What a card about a hero is filed under in that hero's section."""
    said = card.title + card.situation + card.advice
    acts = {a.split("(")[0] for a in card.macro_actions}
    return next((name for name, fits in SORTED_BY if fits(card, said, acts)), TOPICS[-1])


@lru_cache(maxsize=64)
def hero_points(role: str | None, hero: str) -> tuple[tuple[tuple[str, ...], ...], dict[str, Card]]:
    """Every point about playing `hero`, a point the ids of the cards that make it, and those cards.

    From every guide, his role's own first: a hero is taught where a video happened to show him, and what is
    said of his skills holds on another lane too. A card an outline left out stays out.
    """
    names = [b for b in dict.fromkeys([*(books(role) if role else []), *ROLE_NAME, GENERAL]) if (P.BOOKS / f"{b}.outline.txt").exists()]
    points: list[tuple[str, ...]] = []
    index: dict[str, Card] = {}
    for name in names:
        doc, found = _book(name)
        for ch in doc["chapters"]:
            for pt in ch["points"]:
                ids = tuple(i for i in pt["cards"] if i in found and hero in found[i].heroes and i not in index)
                if ids:
                    points.append(ids)
                    index.update({i: found[i] for i in ids})
    return tuple(points), index


def _hero_section(role: str | None, hero: str) -> tuple[list[str], dict[str, Card]]:
    points, index = hero_points(role, hero)
    if not points:
        return [], {}
    out = [f"# {HERO_HEAD}：{hero}", "", f"（教学视频里专讲{hero}的卡片，{len(index)} 张，按讲的是什么分好了。）"]
    for name in TOPICS:
        lines = [_line(list(ids), index, role) for ids in points if topic(index[ids[0]]) == name]
        if lines:
            out += ["", f"## {name}"] + lines
    return out + [""], index


@lru_cache(maxsize=64)
def digest(role: str, hero: str | None = None) -> tuple[str, dict[str, Card]]:
    """What the coach of `role` playing `hero` is given to read, and the cards it may cite.

    The hero's own section first, when a video has taught him; then the role's guide and the one for every
    role, without the cards about playing one hero: his are above, another's are not his.
    """
    out, index = _hero_section(role, hero) if hero else ([], {})
    for book in books(role):
        doc, found = _book(book)
        out.append(f"# {doc['title'] or book}")
        for ch in doc["chapters"]:
            lines = []
            for pt in ch["points"]:
                ids = [i for i in pt["cards"] if i in found and not found[i].heroes]
                if ids:
                    lines.append(_line(ids, found))
                    index.update({i: found[i] for i in ids})
            if lines:
                out += ["", f"## {ch['title']}"] + ([f"（{ch['note'].strip()}）"] if ch.get("note") else []) + lines
        out.append("")
    return "\n".join(out).strip() + "\n", index


def forget() -> None:
    """Read the cards and outlines afresh at the next asking."""
    for kept in (digest, hero_points, _book, pools):
        kept.cache_clear()


def hero_cards(role: str | None, hero: str | None) -> dict[str, int]:
    """How many cards the coach has about playing `hero`, under each heading that has any. Empty: no video has taught him."""
    if not hero:
        return {}
    points, index = hero_points(role, hero)
    by = [topic(index[ids[0]]) for ids in points for _ in ids]
    return {name: by.count(name) for name in TOPICS if name in by}


def taught() -> dict[str, dict[str, int]]:
    """Every hero a video has taught, with how many cards the coach has about him under each heading."""
    names = [b for b in (*ROLE_NAME, GENERAL) if (P.BOOKS / f"{b}.outline.txt").exists()]
    heroes = sorted({h for b in names for c in _book(b)[1].values() for h in c.heroes})
    return {h: cards for h in heroes if (cards := hero_cards(None, h))}


@lru_cache(maxsize=1)
def pools() -> dict[str, tuple[str, ...]]:
    """The heroes the player plays on each role, from his own list (kb/player.yaml), in his order."""
    import yaml

    mine = ROOT / "kb" / "player.yaml"
    listed = (yaml.safe_load(mine.read_text(encoding="utf-8")) or {}).get("heroes") or {} if mine.exists() else {}
    return {role: tuple(str(h) for h in names or []) for role, names in listed.items() if role in ROLE_NAME}


def presets() -> list[dict]:
    """The page's menu of a role and a hero: every hero of the player's list on his role, with what the coach knows of him."""
    out = []
    for role, names in pools().items():
        for hero in names:
            cards = hero_cards(role, hero)
            out.append({"key": f"{role}:{hero}", "role": role, "hero": hero, "name": f"{ROLE_NAME[role]} {hero}", "cards": sum(cards.values()), "topics": cards})
    return out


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
