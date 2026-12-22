"""The hero-bar rule on drawn pictures: a hero's bar is found with its side, a minion's and a tower's are not."""

from __future__ import annotations

import cv2
import numpy as np

from hok.mainview import bars as B
from hok.mainview import dataset as D
from hok.mainview.detector import Hero, match, one_per_bar

W = 200.0
BGR = {"green": (60, 200, 70), "red": (50, 50, 228), "blue": (240, 150, 70)}


def field(w: int = 900, h: int = 600) -> np.ndarray:
    rng = np.random.default_rng(0)
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (70, 120, 80)  # grass
    img += rng.integers(0, 12, img.shape, dtype=np.uint8)
    return img


def hero_bar(img: np.ndarray, x: int, y: int, colour: str, fill: float = 1.0, badge: bool = True, w: float = W) -> None:
    """A bar as the game draws it: dark frame, health stripe with a pale upper edge, a thin lower stripe, the badge."""
    hh = int(round(B.HP_H * w))
    cv2.rectangle(img, (x - 2, y - 4), (x + int(w) + 2, y + int(B.FRAME_H * w)), (12, 12, 12), -1)
    cv2.rectangle(img, (x, y), (x + int(w * fill), y + hh - 1), BGR[colour], -1)
    cv2.line(img, (x, y - 1), (x + int(w * fill), y - 1), (225, 235, 225), 1)
    cv2.rectangle(img, (x, y + hh + 3), (x + int(w * 0.8), y + hh + 3 + max(2, hh // 3)), (240, 160, 80), -1)
    if badge:
        c = (int(x + B.BADGE_DX * w), int(y + B.BADGE_DY * w))
        cv2.circle(img, c, int(B.BADGE_R * w), (15, 12, 18), -1)
        cv2.putText(img, "7", (c[0] - 9, c[1] + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (235, 235, 235), 3)


def test_each_colour_is_its_side() -> None:
    img = field()
    hero_bar(img, 120, 100, "green")
    hero_bar(img, 500, 220, "red", fill=0.6)
    hero_bar(img, 300, 420, "blue", fill=0.35)
    found = B.find(img, W)
    got = sorted((b.team, round(b.x / 20) * 20) for b in found.bars)
    assert got == [("ally", 300), ("enemy", 500), ("self", 120)]
    assert {b.side for b in found.bars if b.team != "enemy"} == {"friendly"}
    fills = {b.team: b.fill for b in found.bars}
    assert abs(fills["enemy"] - 0.6) < 0.05 and abs(fills["ally"] - 0.35) < 0.05


def test_no_badge_no_hero() -> None:
    img = field()
    hero_bar(img, 200, 150, "red", badge=False)  # a stripe of a hero's size with nothing beside it
    hero_bar(img, 500, 300, "red", badge=False, w=0.37 * W)  # a minion's
    hero_bar(img, 300, 450, "blue", badge=False, w=1.2 * W)  # a tower's
    assert B.find(img, W).bars == []


def test_width_is_measured_from_the_players_bar() -> None:
    frames = []
    for k in range(8):
        img = field(1920, 1080)  # a bar is about a tenth of the picture's width
        hero_bar(img, 860, 430, "green", fill=1.0 if k < 6 else 0.5)
        frames.append(img)
    assert abs(B.calibrate(frames) - W) <= 3


def test_width_of_a_bar_that_always_ends_in_a_shield() -> None:
    """A hero that always carries a shield never shows a full green stripe: the frame's run gives the width."""
    frames = []
    for k in range(10):
        img = field(1920, 1080)
        fill = 0.8 if k < 7 else 0.55
        hero_bar(img, 860, 430, "green", fill=fill)
        hh = int(round(B.HP_H * W))
        cv2.rectangle(img, (860 + int(W * fill), 430), (860 + int(W * (fill + 0.15)), 430 + hh - 1), (40, 215, 235), -1)  # the shield, yellow
        frames.append(img)
    assert abs(B.calibrate(frames) - W) <= 0.04 * W


def test_a_box_on_an_unclear_place_is_not_held_against_the_detector() -> None:
    truth = [{"side": "enemy", "box": [100, 100, 200, 300]}, {"side": "friendly", "box": [400, 100, 500, 300]}]
    found = [
        Hero(105, 100, 200, 295, "enemy", 0.9),  # right
        Hero(400, 105, 500, 300, "enemy", 0.8),  # found, wrong side
        Hero(700, 100, 800, 300, "enemy", 0.7),  # on a place nobody could settle
        Hero(900, 400, 990, 560, "friendly", 0.6),  # on nothing
    ]
    verdicts, extra = match(truth, found, unclear=[[690, 90, 810, 310]])
    assert verdicts == ["right", "wrong"]
    assert extra == 1
    assert match(truth, found[:1])[0] == ["right", "missed"]


def test_box_runs_from_the_bar_to_the_feet() -> None:
    bar = {"x": 300.0, "y": 100.0, "w": W, "h": B.FRAME_H * W}
    ground = np.array([[340.0, 190.0, 520.0, 330.0]])  # lower, and bigger than the hero
    hero = np.array([[370.0, 140.0, 430.0, 215.0]])
    props = np.vstack([ground, hero])
    assert D.body_under(bar, props, W) == [370.0, 140.0, 430.0, 215.0]
    assert D.unit_box(bar, D.body_under(bar, props, W), W, [900, 600]) == [300.0, 100.0, 500.0, 215.0]
    none = D.unit_box(bar, None, W, [900, 600], drop=0.5)
    assert none == [300.0, 100.0, 500.0, 100.0 + B.FRAME_H * W + 0.5 * W]


def _rec(i: int, t: float, bars: list[dict], bodies: list | None = None) -> dict:
    r = {"id": f"s_{i:04d}", "source": "s", "t": t, "W": 100.0, "size": [1920, 1080], "bars": bars}
    if bodies is not None:
        r["bodies"] = bodies
    return r


def _bar(x: float, y: float, team: str, fill: float = 1.0, wide: float = 1.0, thick: float = 1.0, ticks: int = 5) -> dict:
    return {"x": x, "y": y, "w": 100.0, "h": 14.0, "team": team, "fill": fill, "wide": wide, "thick": thick, "ticks": ticks}


def test_a_red_bar_on_one_place_of_the_hud_is_not_a_hero() -> None:
    # the target panel's bar: the same place at the top, at eight separate moments; an enemy walks about;
    # the player's own bar stands still in the middle and stays a hero
    rs = []
    for i in range(40):
        bars = [_bar(910.0, 400.0, "self"), _bar(300.0 + 23 * i, 500.0 + 7 * (i % 5), "enemy")]
        if i % 5 == 0:
            bars.append(_bar(1180.0 + (i % 2), 60.0, "enemy"))
        rs.append(_rec(i, 20.0 * i, bars))
    hud = D.fixtures(rs)
    assert len(hud) == 8
    assert all(rs[int(pid[2:])]["bars"][k]["y"] == 60.0 for pid, k in hud)


def test_a_part_of_a_hero_does_not_set_his_feet() -> None:
    # thirty enemies whose bodies end about one bar width under the bar, and one whose "body" is his name
    recs = [_rec(i, float(i), [_bar(400.0, 300.0, "enemy")], [[410.0, 330.0, 490.0, 314.0 + 95 + i % 10]]) for i in range(30)]
    recs.append(_rec(30, 30.0, [_bar(400.0, 300.0, "enemy")], [[410.0, 318.0, 490.0, 350.0]]))
    D.labels(recs)
    full, part = recs[0]["boxes"][0], recs[30]["boxes"][0]
    assert full["box"][3] == 409.0 and full["body"] is not None
    assert part["body"] is None and 405.0 <= part["box"][3] <= 420.0  # the source's usual drop, not the name's lower edge


def test_a_bar_of_the_hud_gets_no_label() -> None:
    recs = [_rec(0, 0.0, [_bar(400.0, 300.0, "enemy"), _bar(1180.0, 60.0, "enemy")], [None, None])]
    D.labels(recs, {("s_0000", 1)})
    assert [b["box"][0] for b in recs[0]["boxes"]] == [400.0]


def test_a_box_that_stops_short_of_the_feet_still_finds_the_hero() -> None:
    # a hero in a leap: his body ends far under the bar, the detector's box ends where a standing hero's would
    truth = [{"side": "enemy", "box": [100.0, 100.0, 200.0, 340.0]}]
    short = [Hero(100.0, 101.0, 200.0, 200.0, "enemy", 0.9)]
    assert match(truth, short) == (["missed"], 1)  # as a whole box it is not his
    assert match(truth, short, bar=True) == (["right"], 0)  # its top is on his bar
    beside = [Hero(180.0, 100.0, 280.0, 340.0, "enemy", 0.9)]
    assert match(truth, beside, bar=True) == (["missed"], 1)


def test_two_boxes_on_one_bar_are_one_hero() -> None:
    long_ = Hero(100.0, 100.0, 200.0, 220.0, "friendly", 0.8)
    short = Hero(101.0, 101.0, 199.0, 160.0, "friendly", 0.5)  # the same bar, a part of the body
    other_side = Hero(100.0, 100.0, 200.0, 220.0, "enemy", 0.4)  # the same bar, the other colour
    below = Hero(110.0, 150.0, 210.0, 270.0, "enemy", 0.7)  # another hero, his bar under the first one's
    assert one_per_bar([long_, below, short, other_side]) == [long_, below]


def test_a_hero_the_rule_missed_is_taken_from_the_detector() -> None:
    r = _rec(0, 0.0, [_bar(400.0, 300.0, "enemy"), _bar(1180.0, 60.0, "enemy")], [None, None])
    r["more"] = [
        {"side": "enemy", "box": [401.0, 301.0, 500.0, 420.0], "conf": 0.9},  # the hero the rule has
        {"side": "friendly", "box": [700.0, 500.0, 800.0, 620.0], "conf": 0.8},  # one it missed
        {"side": "enemy", "box": [1181.0, 61.0, 1280.0, 170.0], "conf": 0.8},  # the target panel again
        {"side": "enemy", "box": [900.0, 200.0, 1000.0, 320.0], "conf": 0.3},  # a guess
    ]
    D.labels([r], {("s_0000", 1)})
    assert D.take_more(r, 0.5, {("s_0000", 1)}) == 1
    assert [(b["side"], b["box"][0]) for b in r["boxes"]] == [("enemy", 400.0), ("friendly", 700.0)]


def tower_bar(img: np.ndarray, x: int, y: int, colour: str, fill: float = 1.0) -> None:
    """A tower's bar as the game draws it: a tenth wider than a hero's, a quarter thinner, plain."""
    hh = int(round(0.75 * B.HP_H * W))
    cv2.rectangle(img, (x - 2, y - 4), (x + int(1.09 * W) + 2, y + hh + 3), (12, 12, 12), -1)
    cv2.rectangle(img, (x, y), (x + int(1.09 * W * fill), y + hh - 1), BGR[colour], -1)


def test_the_stripe_of_a_hero_has_ticks_and_a_towers_is_wider_thinner_and_plain() -> None:
    img = field()
    hero_bar(img, 120, 100, "blue")
    hh = int(round(B.HP_H * W))
    for k in range(1, 6):  # a tick every thousand health
        cv2.line(img, (120 + k * 33, 100), (120 + k * 33, 100 + hh - 1), (20, 20, 20), 2)
    tower_bar(img, 500, 300, "blue")
    cv2.circle(img, (int(500 + B.BADGE_DX * W), int(300 + B.BADGE_DY * W)), int(B.BADGE_R * W), (15, 12, 18), -1)  # a dark roof where a badge would be
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hero, tower = B.measure(hsv, "ally", 120, 100, W), B.measure(hsv, "ally", 500, 300, W)
    assert abs(hero[0] - 1.0) < 0.03 and abs(hero[1] - 1.0) < 0.1 and hero[2] == 5
    assert abs(tower[0] - 1.09) < 0.03 and tower[1] < 0.85 and tower[2] == 0
    found = B.find(img, W).bars
    assert [(round(b.wide, 1), b.ticks) for b in found if b.x < 300] == [(1.0, 5)]  # the rule keeps what it measured


def test_a_towers_bar_gets_no_label_and_a_bar_in_doubt_takes_its_picture_out() -> None:
    own = [_rec(i, float(i), [_bar(900.0, 400.0, "self")], [None]) for i in range(12)]  # the source's own stripe: 1.0 thick
    tower = _rec(20, 20.0, [_bar(900.0, 400.0, "self"), _bar(300.0, 200.0, "ally", wide=1.09, thick=0.75, ticks=0)], [None, None])
    hurt = _rec(21, 21.0, [_bar(300.0, 200.0, "enemy", fill=0.6, thick=0.75, ticks=0)], [None])  # a hurt tower's, a monster's, or a blurred hero's
    dying = _rec(22, 22.0, [_bar(300.0, 200.0, "enemy", fill=0.1, thick=0.75, ticks=0)], [None])  # a sliver is thin and plain on any hero
    blurred = _rec(23, 23.0, [_bar(300.0, 200.0, "self", fill=0.6, thick=0.75, ticks=0)], [None])  # the player's bar is never a tower's
    recs = [*own, tower, hurt, dying, blurred]
    D.labels(recs)
    assert [b["team"] for b in tower["boxes"]] == ["self"] and tower["towers"] == 1 and tower["doubt"] == 0
    assert hurt["doubt"] == 1
    assert dying["doubt"] == 0 and len(dying["boxes"]) == 1
    assert blurred["doubt"] == 0 and len(blurred["boxes"]) == 1


def test_a_tower_the_detector_took_for_a_hero_is_not_taken() -> None:
    r = _rec(0, 0.0, [_bar(900.0, 400.0, "self")], [None])
    r["more"] = [
        {"side": "friendly", "box": [300.0, 200.0, 400.0, 320.0], "conf": 0.9, "stripe": [1.09, 0.75, 0]},  # a tower's bar
        {"side": "friendly", "box": [500.0, 500.0, 600.0, 620.0], "conf": 0.9, "stripe": [0.7, 0.75, 1]},  # a hurt one
        {"side": "enemy", "box": [1100.0, 40.0, 1200.0, 160.0], "conf": 0.9, "stripe": [0.8, 2.3, 1]},  # a panel of the HUD
        {"side": "enemy", "box": [700.0, 200.0, 800.0, 320.0], "conf": 0.9, "stripe": [0.6, 1.0, 3]},  # a hero
        {"side": "enemy", "box": [100.0, 600.0, 200.0, 720.0], "conf": 0.9, "stripe": None},  # a hero whose bar is covered
    ]
    D.labels([r])
    assert D.take_more(r, 0.5) == 2
    assert [b["box"][0] for b in r["boxes"] if b["team"] == "found"] == [700.0, 100.0]
