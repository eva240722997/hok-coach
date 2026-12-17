from types import SimpleNamespace

from hok.knowledge import playbook as P
from hok.schema.knowledge import Card, Evidence


def card(i: str, video: str = "teach_a", priority: int = 3) -> Card:
    ev = [Evidence(video_id=video, t_start_s=83.4, t_end_s=90.0, quote="要确保有绝对线权")]
    return Card(id=i, title=f"标题{i}", kind="rule", roles=["mid"], situation="有线权", advice="再去抓边", rationale="", priority=priority, evidence=ev)


def test_check_reports_cards_lost_doubled_or_unknown():
    found = {i: card(i) for i in ("a-01", "a-02", "a-03", "a-04")}
    doc = {
        "sources": ["mid"],
        "chapters": [{"title": "一", "points": [{"cards": ["a-01", "a-02"]}, {"cards": ["a-01"]}, {"cards": ["zz-09"]}]}],
        "left_out": [{"cards": ["a-03"]}],
    }
    text = "\n".join(P.check(doc, found))
    assert "a-01: placed 2 times" in text
    assert "zz-09: no such card" in text
    assert "say why" in text
    assert "1 card(s) neither in a chapter nor under 不收录: a-04" in text


def test_a_complete_outline_has_no_problems():
    found = {i: card(i) for i in ("a-01", "a-02")}
    doc = {"sources": ["mid"], "chapters": [{"title": "一", "points": [{"cards": ["a-01"]}]}], "left_out": [{"cards": ["a-02"], "why": "重复"}]}
    assert P.check(doc, found) == []


def test_link_goes_to_the_second_the_quote_starts(monkeypatch):
    uris = {"teach_a": "https://www.youtube.com/watch?v=abc", "teach_b": "https://www.bilibili.com/video/BV1xx/"}
    monkeypatch.setattr(P.library, "load", lambda v: SimpleNamespace(source=SimpleNamespace(type="url", uri=uris[v]), author="甲", title="题"))
    assert P.link(card("a-01").evidence[0]) == "https://www.youtube.com/watch?v=abc&t=83s"
    assert P.link(card("b-01", "teach_b").evidence[0]) == "https://www.bilibili.com/video/BV1xx/?t=83"


def test_render_leads_with_the_first_card_and_counts_authors(monkeypatch):
    found = {"a-01": card("a-01", "teach_a", priority=1), "b-01": card("b-01", "teach_b")}
    authors = {"teach_a": "甲", "teach_b": "乙"}
    monkeypatch.setattr(P, "outline", lambda role: P.parse("title: 中路打法手册\nsources: mid\n## 一、线权\na-01 b-01\n"))
    monkeypatch.setattr(P, "pool", lambda sources: (found, []))
    monkeypatch.setattr(P.library, "load", lambda v: SimpleNamespace(source=SimpleNamespace(type="url", uri="https://www.youtube.com/watch?v=" + v), author=authors[v], title="题"))
    text, problems, n = P.render("mid")
    assert problems == [] and n == {"cards": 2, "points": 1, "chapters": 1, "videos": 2, "left_out": 0}
    assert "**标题a-01**" in text and "- 同一观点：标题b-01" in text
    assert "- 2 个视频都讲到这一点" in text
    assert "## 速记：教练反复强调的" in text and "「要确保有绝对线权」" in text


OUTLINE = """
title: 中路打法手册
sources: mid all_roles
intro: 先看速记

## 一、线权      # 章节
> 先懂线权
a-01 b-01        # 同一观点
a-02
## 英雄：弈星
@hero 弈星
## 复盘
@video b
## 不收录
a-05 : 只是寒暄
"""


def test_parse_reads_chapters_points_notes_and_what_is_left_out():
    doc = P.parse(OUTLINE)
    assert doc["title"] == "中路打法手册" and doc["sources"] == ["mid", "all_roles"] and doc["intro"] == "先看速记"
    assert [ch["title"] for ch in doc["chapters"]] == ["一、线权", "英雄：弈星", "复盘"]
    assert doc["chapters"][0]["note"] == "先懂线权"
    assert [pt["cards"] for pt in doc["chapters"][0]["points"]] == [["a-01", "b-01"], ["a-02"]]
    assert doc["left_out"] == [{"cards": ["a-05"], "why": "只是寒暄"}]


def test_expand_fills_hero_and_video_lines_with_cards_not_placed_by_hand():
    found = {i: card(i) for i in ("a-01", "a-02", "a-03", "a-04", "a-05", "b-01", "b-02", "b-03")}
    found["a-03"] = found["a-03"].model_copy(update={"heroes": ["弈星"]})
    found["b-02"] = found["b-02"].model_copy(update={"heroes": ["弈星"]})
    doc = P.expand(P.parse(OUTLINE), found)
    assert [pt["cards"] for pt in doc["chapters"][1]["points"]] == [["a-03"], ["b-02"]]
    assert [pt["cards"] for pt in doc["chapters"][2]["points"]] == [["b-03"]]  # b-01 placed by hand, b-02 taken by the hero chapter
    assert P.check(doc, found) == ["1 card(s) neither in a chapter nor under 不收录: a-04"]


def test_range_line_places_a_run_of_cards_a_point_each_but_hero_chapters_go_first():
    found = {i: card(i) for i in ("a-01", "a-02", "a-03", "a-04")}
    found["a-03"] = found["a-03"].model_copy(update={"heroes": ["孙策"]})
    doc = P.expand(P.parse("title: 通用\nsources: x\n## 一\n@range a 02 04\n## 不收录\na-01 : 寒暄\n"), dict(found))
    assert [pt["cards"] for pt in doc["chapters"][0]["points"]] == [["a-02"], ["a-03"], ["a-04"]]
    doc = P.expand(P.parse("title: 通用\nsources: x\n## 一\n@range a 01 04\n## 英雄：{hero}\n@hero *\n"), dict(found))
    assert [pt["cards"] for pt in doc["chapters"][0]["points"]] == [["a-01"], ["a-02"], ["a-04"]]
    assert doc["chapters"][1]["title"] == "英雄：孙策" and doc["chapters"][1]["points"] == [{"cards": ["a-03"]}]
