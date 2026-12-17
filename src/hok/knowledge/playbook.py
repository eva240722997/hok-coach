"""A study guide for one role, put together from the knowledge cards.

The cards say what each coach said; the outline says in which order to study it and
which cards make the same point. The outline is written by hand (or by Claude reading
the card titles) and holds no advice of its own: every sentence of the guide comes
from a card, and every card carries the coach's words and a link to the moment.

    kb/playbook/<role>.outline.txt

    title: 中路打法手册
    sources: mid                    # folders under kb/cards the guide draws on
    intro: 一段说明

    ## 一、线权
    > a note under the chapter title
    8340c911-06 7485f336-01         # one line, one point: cards that say the same thing, the first leads
    1416e89f-11
    ## 英雄：弈星
    @hero 弈星                      # every card about that hero not placed by hand, in the order of the videos
    ## 英雄：{hero}
    @hero *                         # a chapter for each other hero that still has cards
    ## 选人
    @video b87980a6                 # every card of that video not placed by hand
    @range 1c68e1ef 07 15           # cards 07 to 15 of that video, a point each; a card about a hero
                                    # goes to that hero's chapter instead when the outline has one
    ## 不收录
    7a27b929-27 : 只是这一局的临场反应

    uv run hok playbook mid --titles     # every card in one line, to write the outline from
    uv run hok playbook mid              # check the outline and write kb/playbook/mid.md

Nothing is left out without a word: a card of the sources that is in no chapter and
not under 不收录 is reported.
"""

from __future__ import annotations

from collections import Counter

from .. import library, paths
from ..schema.knowledge import Card, Evidence
from . import cards as C

BOOKS = paths.KB / "playbook"
PHASE = {"opening": "开局", "laning": "对线期", "mid": "中期", "late": "后期"}
KIND = {"principle": "原则", "rule": "规则", "timing": "时间点", "matchup": "对位", "mechanic": "操作", "mistake": "常见错误"}


LEFT_OUT = "不收录"


def parse(text: str) -> dict:
    """An outline file as chapters of points; `@hero` and `@video` lines are kept to be filled in by `expand`."""
    doc: dict = {"title": "", "sources": [], "intro": "", "chapters": [], "left_out": []}
    chapter = None
    left = False
    for raw in text.splitlines():
        heading = raw.lstrip().startswith("##")
        body = raw.lstrip()[2:] if heading else raw
        line = body.split("#", 1)[0].strip()  # after a "#" is a remark
        if not line:
            continue
        if heading:
            name = line
            chapter = None if name == LEFT_OUT else {"title": name, "points": []}
            if chapter:
                doc["chapters"].append(chapter)
            left = name == LEFT_OUT
            continue
        if chapter is None and not doc["chapters"] and not doc["left_out"] and ":" in line and not line[0].isdigit():
            key, value = (x.strip() for x in line.split(":", 1))
            doc[key] = value.split() if key == "sources" else value
            continue
        if chapter is None and left:
            ids, _, why = line.partition(":")
            doc["left_out"].append({"cards": ids.split(), "why": why.strip()})
        elif chapter is not None and line.startswith(">"):
            chapter["note"] = (chapter.get("note", "") + " " + line[1:].strip()).strip()
        elif chapter is not None and line.startswith("@range"):  # @range 1c68e1ef 07 15: those cards, a point each
            _, video, first, last = line.split()
            ids = [f"{video}-{n:0{len(first)}d}" for n in range(int(first), int(last) + 1)]
            chapter["points"].append({"fill": "range", "ids": ids, "cards": []})
        elif chapter is not None and line.startswith("@"):
            kind, _, arg = line[1:].partition(" ")
            chapter["points"].append({"fill": kind, "arg": arg.strip(), "cards": []})
        elif chapter is not None:
            chapter["points"].append({"cards": line.split()})
    return doc


def expand(doc: dict, found: dict[str, Card]) -> dict:
    """Fill the `@hero`, `@range` and `@video` lines with the cards nobody placed by hand.

    Heroes go first: a card about playing a hero belongs in that hero's chapter, wherever a
    range or a video line would have put it.
    """
    taken = {i for ch in doc["chapters"] for pt in ch["points"] for i in pt["cards"]}
    taken |= {i for item in doc["left_out"] for i in item["cards"]}

    def take(fits) -> list[dict]:
        got = [i for i, c in found.items() if i not in taken and fits(i, c)]
        taken.update(got)
        return [{"cards": [i]} for i in got]

    lines = [pt for ch in doc["chapters"] for pt in ch["points"] if "fill" in pt]
    for pt in lines:
        if pt["fill"] == "hero" and pt["arg"] != "*":
            pt["got"] = take(lambda i, c, h=pt["arg"]: h in c.heroes)
    for ch in doc["chapters"]:
        if "{hero}" in ch["title"]:  # a chapter for every other hero that still has cards, the most cards first
            left = Counter(c.heroes[0] for i, c in found.items() if i not in taken and c.heroes)
            ch["each"] = [{"title": ch["title"].replace("{hero}", h), "points": take(lambda i, c, h=h: c.heroes[:1] == [h])} for h, _ in left.most_common()]
    for pt in lines:
        if pt["fill"] == "video":
            pt["got"] = take(lambda i, c, v=pt["arg"]: i.startswith(v + "-"))
        elif pt["fill"] == "range":
            pt["got"] = take(lambda i, c, ids=frozenset(pt["ids"]): i in ids)
    chapters = []
    for ch in doc["chapters"]:
        if "each" in ch:
            chapters += ch["each"]
            continue
        points = [q for pt in ch["points"] for q in (pt.get("got", []) if "fill" in pt else [pt])]
        if points or not any("fill" in pt for pt in ch["points"]):  # a filled chapter with no cards left is not shown
            chapters.append({**ch, "points": points})
    doc["chapters"] = chapters
    return doc


def outline(role: str) -> dict:
    return parse((BOOKS / f"{role}.outline.txt").read_text())


def pool(sources: list[str]) -> tuple[dict[str, Card], list[str]]:
    found: dict[str, Card] = {}
    problems: list[str] = []
    for folder in sources:
        got, bad = C.load(folder)
        problems += bad
        found.update({c.id: c for c in got})
    return found, problems


def titles(sources: list[str]) -> str:
    """Every card of the sources in one line: id, priority, kind, phases, heroes, title."""
    found, _ = pool(sources)
    rows = []
    for c in found.values():
        where = "/".join(PHASE[p] for p in c.phases) or "-"
        who = ",".join(c.heroes) or "-"
        against = (" 对" + ",".join(c.vs_heroes)) if c.vs_heroes else ""
        rows.append(f"{c.id}  p{c.priority}  {KIND[c.kind]}  {where}  {who}{against}  {c.title}")
    return "\n".join(rows)


def link(e: Evidence) -> str:
    """The address of the moment a quote was said, for the videos that came from a link."""
    try:
        src = library.load(e.video_id).source
    except FileNotFoundError:
        return ""
    if src.type != "url":
        return ""
    if C.by_line(e.video_id):  # an article has no moments to jump to
        return src.uri
    t = int(e.t_start_s)
    if "bilibili.com" in src.uri:
        return f"{src.uri}?t={t}"
    return f"{src.uri}{'&' if '?' in src.uri else '?'}t={t}s"


def author(video_id: str) -> str:
    try:
        return library.load(video_id).author or video_id
    except FileNotFoundError:
        return video_id


def check(doc: dict, found: dict[str, Card]) -> list[str]:
    problems = []
    placed: Counter = Counter()
    for ch in doc.get("chapters") or []:
        for pt in ch.get("points") or []:
            if not pt.get("cards"):
                problems.append(f"{ch['title']}: a point with no cards")
            for i in pt.get("cards") or []:
                placed[i] += 1
    for item in doc.get("left_out") or []:
        if not item.get("why"):
            problems.append(f"{LEFT_OUT} {' '.join(item.get('cards') or [])}: say why")
        for i in item.get("cards") or []:
            placed[i] += 1
    for i, n in placed.items():
        if i not in found:
            problems.append(f"{i}: no such card in {doc.get('sources')}")
        elif n > 1:
            problems.append(f"{i}: placed {n} times")
    missing = [i for i in found if i not in placed]
    if missing:
        problems.append(f"{len(missing)} card(s) neither in a chapter nor under {LEFT_OUT}: {' '.join(missing[:60])}{' …' if len(missing) > 60 else ''}")
    return problems


def _source(e: Evidence) -> str:
    at = f"第 {int(e.t_start_s)} 句" if C.by_line(e.video_id) else f"{int(e.t_start_s // 60)}:{int(e.t_start_s % 60):02d}"
    where = f"{author(e.video_id)} {at}"
    url = link(e)
    return f"[{where}]({url})" if url else where


def _card(c: Card, lead: bool) -> list[str]:
    out = []
    tags = [KIND[c.kind], *(PHASE[p] for p in c.phases), *c.heroes, *(f"对{h}" for h in c.vs_heroes)]
    if lead:
        out.append(f"**{c.title}**  `{' · '.join(tags)}`")
    else:
        out.append(f"- 同一观点：{c.title}")
    pad = "" if lead else "  "
    if lead:
        out.append("")
    out.append(f"{pad}- 什么时候：{c.situation}")
    out.append(f"{pad}- 怎么做：{c.advice}")
    if c.rationale.strip():
        out.append(f"{pad}- 为什么：{c.rationale}")
    for x in c.exceptions:
        out.append(f"{pad}- 例外：{x}")
    for e in c.evidence:
        out.append(f"{pad}- 原话（{_source(e)}）：「{e.quote}」")
    return out


def render(role: str) -> tuple[str, list[str], dict]:
    """The guide as Markdown, what is wrong with the outline, and counts."""
    doc = outline(role)
    found, problems = pool(doc["sources"])
    doc = expand(doc, found)
    problems += check(doc, found)
    used = [i for ch in doc["chapters"] for pt in ch["points"] for i in pt["cards"] if i in found]
    videos = sorted({e.video_id for i in used for e in found[i].evidence})
    out = [f"# {doc['title']}", ""]
    if doc.get("intro"):
        out += [doc["intro"].strip(), ""]
    texts = sum(C.by_line(v) for v in videos)
    come_from = f"{len(videos) - texts} 个教学视频" + (f"和 {texts} 篇文章" if texts else "")
    whose = "教练或作者" if texts else "教练"
    out += [f"{len(used)} 张卡片，来自 {come_from}。每一条都是{whose}的原话，点出处可以跳到视频里那一秒" + ("（文章的出处是第几句）。" if texts else "。"), ""]
    out += ["## 目录", ""]
    for ch in doc["chapters"]:
        out.append(f"- {ch['title']}（{len(ch['points'])} 条）")
    out.append("")
    core = [(ch["title"], found[pt["cards"][0]]) for ch in doc["chapters"] for pt in ch["points"] if pt["cards"][0] in found and min(found[i].priority for i in pt["cards"] if i in found) == 1]
    if core:
        out += ["## 速记：教练反复强调的", ""]
        last = None
        for ch_title, c in core:
            if ch_title != last:
                out.append(f"- {ch_title}")
                last = ch_title
            out.append(f"  - {c.title}")
        out.append("")
    for ch in doc["chapters"]:
        out += [f"## {ch['title']}", ""]
        if ch.get("note"):
            out += [ch["note"].strip(), ""]
        for pt in ch["points"]:
            ids = [i for i in pt["cards"] if i in found]
            if not ids:
                continue
            said_in = {e.video_id for i in ids for e in found[i].evidence}
            out += _card(found[ids[0]], lead=True)
            for i in ids[1:]:
                out += _card(found[i], lead=False)
            if len(said_in) > 1:  # videos, not authors: one coach's words can sit on several channels
                out.append(f"- {len(said_in)} 个{'来源' if any(C.by_line(v) for v in said_in) else '视频'}都讲到这一点")
            out.append("")
    out += ["## 出处", ""]
    for v in videos:
        try:
            m = library.load(v)
            out.append(f"- {m.author or ''}《{m.title}》 {m.source.uri if m.source.type == 'url' else ''}".rstrip())
        except FileNotFoundError:
            out.append(f"- {v}")
    out.append("")
    counts = {"cards": len(used), "points": sum(len(ch["points"]) for ch in doc["chapters"]), "chapters": len(doc["chapters"]), "videos": len(videos), "left_out": sum(len(x.get("cards") or []) for x in doc.get("left_out") or [])}
    return "\n".join(out), problems, counts
