import importlib.util
from pathlib import Path

from hok import heroes as H

TOOL = Path(__file__).resolve().parents[1] / "tools" / "official_heroes.py"


def test_a_heros_class_and_usual_lanes_are_the_game_lists_and_a_hero_of_several_kits_is_unknown():
    assert H.classes("赵云") == ["战士", "刺客"] and H.lanes("诸葛亮") == ["mid", "jungle"]  # the main one first
    assert H.classes("没有这个英雄") == [] and H.lanes("没有这个英雄") == []
    assert H.lanes("元流之子(法师)") == ["mid"] and H.classes("元流之子") == [] and H.lanes("元流之子") == []  # which kit he plays is not read, and his kits share nothing


def test_the_usual_mid_laner_and_jungler_are_named_only_when_every_best_sharing_out_agrees():
    assert H.usual(("诸葛亮", "赵云", "戈娅", "花木兰", "少司缘")) == {"mid": "诸葛亮", "jungle": "赵云"}  # 诸葛亮 can jungle too, but then nobody is left for mid
    assert H.usual(("海月", "亚连", "孙尚香", "盾山", "露娜")) == {"mid": "海月", "jungle": "露娜"}
    assert "jungle" not in H.usual(("赵云", "露娜", "孙尚香", "盾山", "海月"))  # two who jungle and nobody for the clash lane: either could be the jungler
    assert H.usual(("诸葛亮", "赵云")) == {} and H.usual(()) == {}  # not a side of five: nothing is said


def test_the_official_page_fills_class_and_lanes_and_leaves_a_hero_it_does_not_have_alone():
    spec = importlib.util.spec_from_file_location("official_heroes", TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    page = '﻿[{"ename": 107, "cname": "赵云", "hero_type": 1, "hero_type2": 4, "roles": "2"}, {"ename": 190, "cname": "诸葛亮", "hero_type": 2, "roles": "3|2"}]'.encode()
    known = tool.official(page)
    rows = [{"ename": "107", "cname": "赵云"}, {"ename": "190", "cname": "诸葛亮"}, {"ename": "999", "cname": "不在页面上"}]
    assert tool.fill(rows, known) == 2
    assert [(r["class"], r["class2"], r["lanes"]) for r in rows] == [("战士", "刺客", "jungle"), ("法师", "", "mid|jungle"), ("", "", "")]


def test_a_global_hero_who_plays_another_s_skills_is_of_his_class_and_lanes():
    assert H.classes("法提赫") == H.classes("曹操") == ["战士"] and H.lanes("法提赫") == H.lanes("曹操")  # the card of 2026-12-17: the skin 曹操 over the hero 法提赫
    assert H.classes("迦楼罗") == H.classes("嬴政") and H.lanes("迦楼罗") == ["mid"]
    assert H.usual(("法提赫", "裴擒虎", "安琪拉", "鬼谷子", "后羿")) == {"mid": "安琪拉", "jungle": "裴擒虎"}
