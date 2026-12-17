"""Who is dead: the tracker that follows the portraits beside the minimap, and what the state says of the dead."""

from hok import state as S
from hok.schema.state import EventType, Team, Vis

ENEMIES = ["米莱狄", "李信", "孙尚香"]
ALLIES = ["瑶", "后羿", "铠", "上官婉儿"]


def look(g: float, enemy=(), grey=(), who=None) -> dict:
    """One reading of the portraits at game second `g`: the numbers on the dead enemies from the left, and which teammates' places are grey with what number."""
    grey = dict(grey)
    return {"t": g + 20, "g": g, "enemy": [{"s": s} | ({"who": who[i]} if who else {}) for i, s in enumerate(enemy)], "ally": [{"s": grey.get(j), "grey": j in grey} for j in range(4)]}


def run(roll: S.Roll, looks, on_map=None, shown=True) -> None:
    for f in looks:
        roll.feed(f, shown, on_map or {})


def test_a_countdown_is_the_latest_time_a_fair_share_of_the_readings_agree_on():
    d = S.Down(100.0, 120.0)
    d.read(100.0, 30.0)
    d.read(100.5, 29.5)
    d.read(101.0, 29.0)
    assert d.countdown() == (130.0, 3) and d.zero is None  # three readings agree: not yet enough to go by
    d.read(101.5, 28.5)
    d.read(102.0, 28.0)
    d.read(102.5, 7.0)  # 27 read without its first digit
    d.read(103.0, 7.0)
    assert d.countdown() == (130.0, 5)  # the two that lost a digit agree with each other, but are few and earlier
    d.read(103.5, 86.0)  # a 26 read as 86: alone, and no countdown
    assert d.zero == 130.0
    for g in (104.0, 104.5, 105.0, 105.5):
        d.read(g, 3.0)
    assert d.countdown()[1] == 5 and d.zero is None  # five of twelve readings: no longer most of them, so not sure
    poor = S.Down(100.0, 120.0, numbers=False)  # a video whose numbers are read too badly to use
    for g in (100.0, 100.5, 101.0, 101.5, 102.0):
        poor.read(g, 130.0 - g)
    assert poor.zero is None and poor.frames == 5


def test_a_dead_enemy_is_one_death_for_as_long_as_its_portrait_stays_whatever_the_number_reads():
    roll = S.Roll(["米莱狄"], [])
    run(roll, [look(100.0, [20.0])])
    assert roll.dead() == {}  # one reading is not a death yet
    run(roll, [look(100.5, [19.5]), look(101.0, [19.0]), look(101.5, [None]), look(102.0, [8.0]), look(102.5, [17.5]), look(103.0, [17.0])])
    (who, d), = roll.dead().items()
    assert who == "米莱狄" and d.g == 100.0 and d.zero == 120.0
    run(roll, [look(103.5, [])])  # gone for one reading: still dead
    assert list(roll.dead()) == ["米莱狄"]
    run(roll, [look(104.0, [])])
    assert roll.dead() == {} and roll.back["米莱狄"][0] == 103.5  # the portrait went before its countdown ran out: he is back when it went


def test_the_death_that_ends_is_the_one_whose_countdown_ran_out_and_the_rest_move_up_the_row():
    roll = S.Roll(ENEMIES, [])
    run(roll, [look(100.0 + k / 2, [10.0 - k / 2]) for k in range(6)])  # one dead, back at 110
    run(roll, [look(103.0 + k / 2, [7.0 - k / 2, 27.0 - k / 2]) for k in range(13)])  # a second, back at 130
    first, second = roll.down
    assert (first.zero, second.zero, second.g) == (110.0, 130.0, 103.0)  # the second portrait is believed after a second, and dated from when it came
    run(roll, [look(109.5 + k / 2, [20.5 - k / 2]) for k in range(4)])  # the first is back: the second's portrait is now the first of the row
    assert roll.down == [second] and second.zero == 130.0 and roll.back[first.who][0] == 109.5


def test_a_new_death_that_will_be_over_sooner_takes_the_first_place_and_the_others_keep_their_countdowns():
    roll = S.Roll(ENEMIES, [])
    run(roll, [look(100.0 + k / 2, [30.0 - k / 2]) for k in range(6)])
    old = roll.down[0]
    run(roll, [look(103.0 + k / 2, [12.0 - k / 2, 27.0 - k / 2]) for k in range(6)])  # the row is in the order of return: the new one is on the left
    assert roll.down[1] is old and roll.down[0].zero == 115.0 and old.zero == 130.0

    roll = S.Roll(ENEMIES, [], numbers=False)  # without numbers to go by, the order of the row decides: a new portrait is the last, the one that goes the first
    run(roll, [look(100.0 + k / 2, [30.0 - k / 2]) for k in range(6)])
    old = roll.down[0]
    run(roll, [look(103.0 + k / 2, [12.0 - k / 2, 27.0 - k / 2]) for k in range(6)])
    assert roll.down[0] is old and old.zero is None
    run(roll, [look(106.0 + k / 2, [24.0 - k / 2]) for k in range(3)])
    assert len(roll.down) == 1 and roll.down[0] is not old


def test_a_portrait_still_there_after_its_countdown_ran_out_is_the_next_death():
    roll = S.Roll(["米莱狄"], [])
    run(roll, [look(100.0 + k / 2, [5.0 - k / 2]) for k in range(11)])
    first = roll.down[0]
    run(roll, [look(105.5 + k / 2, [24.5 - k / 2]) for k in range(8)])  # the same place, a new number: he died again as his portrait was about to go
    assert roll.down[0] is not first and roll.down[0].zero == 130.0 and roll.back["米莱狄"][0] == 105.0 and roll.down[0].g == 105.0  # dated from the moment the first countdown ran out

    roll = S.Roll(["米莱狄"], [])  # numbers read badly: four of ten readings agree on a moment, and the portrait outlasts it
    run(roll, [look(100.0 + k / 2, [s]) for k, s in enumerate([5.0, 17.0, 4.0, 22.0, 3.0, 9.0, 2.0, 14.0, 29.0, 12.0])])
    run(roll, [look(105.0 + k / 2, [None]) for k in range(6)] + [look(108.0 + k / 2, [12.0 - k / 2]) for k in range(6)])
    assert len(roll.down) == 1 and roll.down[0].g == 100.0 and "米莱狄" not in roll.back  # one death still: a misread countdown ends nothing


def test_the_dead_are_named_together_by_the_portraits_and_by_who_left_the_map():
    who = [{"米莱狄": 0.4, "李信": 0.35, "孙尚香": 0.25}, {"米莱狄": 0.45, "李信": 0.3, "孙尚香": 0.25}]  # both look most like the same hero
    roll = S.Roll(ENEMIES, [])
    run(roll, [look(100.0 + k / 2, [20.0 - k / 2, 25.0 - k / 2], who=who) for k in range(6)])
    assert sorted(roll.dead()) == ["李信", "米莱狄"]  # no hero twice: the portrait that looks more like 李信 is 李信
    assert roll.down[0].who == "李信" and roll.down[1].who == "米莱狄"

    roll = S.Roll(ENEMIES, [])
    on_map = {"孙尚香": [119.0], "米莱狄": [60.0], "李信": [124.0, 125.0, 126.0]}  # video time: the portrait came up at 120.5; 孙尚香 left the map just before, 李信 is still walking about
    run(roll, [look(100.0 + k / 2, [20.0 - k / 2], who=who[:1]) for k in range(14)], on_map)
    assert list(roll.dead()) == ["孙尚香"]


def test_a_teammate_is_dead_while_his_portrait_is_grey_and_a_flicker_of_colour_does_not_end_it():
    roll = S.Roll([], ALLIES)
    run(roll, [look(100.0, grey={1: 30.0})])
    assert roll.dead() == {}
    run(roll, [look(100.5 + k / 2, grey={1: 29.5 - k / 2}) for k in range(5)])
    d = roll.dead()["后羿"]
    assert d.g == 100.5 and d.zero == 130.0 and d.conf == 0.9  # a teammate's place is fixed: dated from the second grey reading
    run(roll, [look(103.0 + k / 2) for k in range(3)])  # in colour for a second and a half, 27 s before he is due back
    assert roll.dead()["后羿"] is d
    run(roll, [look(104.5 + k / 2, grey={1: 25.5 - k / 2}) for k in range(51)])
    assert roll.dead()["后羿"] is d
    run(roll, [look(130.0), look(130.5)])
    assert roll.dead() == {} and roll.back["后羿"][0] == 130.0
    assert S.Roll([], ALLIES, allies_sure=False).mates_conf == 0.4  # whose portrait is whose was taken from the loading screen


def test_nothing_is_read_while_a_panel_covers_the_portraits_but_a_countdown_still_runs_out():
    roll = S.Roll(["米莱狄"], [])
    run(roll, [look(100.0 + k / 2, [10.0 - k / 2]) for k in range(6)])
    run(roll, [look(103.0 + k / 2) for k in range(10)], shown=False)  # no portraits read: he is not back because of that
    assert list(roll.dead()) == ["米莱狄"] and roll.read_g == 102.5
    run(roll, [look(108.0 + k / 2) for k in range(8)], shown=False)
    assert roll.dead() == {} and roll.back["米莱狄"][0] == 110.0


def fuser() -> S.Fuser:
    fu = S.Fuser("v", 1, {"ally": ["澜", "瑶"], "enemy": ["米莱狄", "李信"], "me": "澜"}, {}, {})
    fu.roll = S.Roll(["米莱狄", "李信"], ["瑶"])
    return fu


def frame(t: float, heroes=()) -> dict:
    return {"t": t, "m": 1, "g": t - 20, "ok": True, "heroes": [{"team": team, "hero": name, "x": x, "y": y, "conf": 0.9, "hero_conf": 0.9} for team, name, x, y in heroes], "sites": {}, "count": {}, "lanes": {}}


def clean(t: float) -> dict:
    return {"match": 1, "game_s": t - 20, "score": [0, 0], "kda": [0, 0, 0], "gold": 300}


def test_a_dead_enemy_is_not_missing_and_one_back_from_the_dead_is_at_his_base_until_seen():
    fu = fuser()
    fu.minimap(frame(112.0, [("enemy", "李信", 0.6, 0.4)]))
    fu.minimap(frame(120.0, [("enemy", "米莱狄", 0.5, 0.5)]))  # 李信 was last on the map 8 s before 米莱狄
    s = fu.state(120.0, clean(120.0), None, {})
    assert "alive_count" not in s.derived and s.heroes[2].alive.state is Vis.UNKNOWN  # no portrait read yet: nobody is said to be alive
    for k in range(40):  # a portrait comes up at game 101 for 12 s; neither is on the map again
        t = 121.0 + k / 2
        if k % 2 == 0:
            fu.minimap(frame(t))
        fu.portraits({"t": t, "g": t - 20, "enemy": [{"s": 113.0 - (t - 20)}] if t - 20 < 113.0 else [], "ally": [{"s": None, "grey": False}]})
        if t == 126.0:
            s = fu.state(t, clean(t), None, {})
            lady, li = s.heroes[2], s.heroes[3]
            assert lady.alive.v is False and lady.alive.src == "hud.portraits" and lady.respawn_in_s.v == 7.0
            assert li.alive.v is True and s.derived["alive_count"] == {"ally": 5, "enemy": 4}  # a game is five a side, whatever was read of the roster
            b = S.brief(s)
            assert b["enemies"][0] == {"hero": "米莱狄", "died": 1, "dead": True, "respawn_in_s": 7.0} and b["alive_count"] == {"ally": 5, "enemy": 4}  # died: the deaths followed so far, this one included
            assert "unseen_s" in b["enemies"][1] and "dead" not in b["enemies"][1]
            lady.alive.conf = 0.7  # named with less confidence: the coach is told so
            assert S.brief(s)["enemies"][0] == {"hero": "米莱狄", "died": 1, "dead": True, "respawn_in_s": 7.0, "sure": False}
    s = fu.state(140.5, clean(140.5), None, {})
    assert S.brief(s)["enemies"][0]["died"] == 1 and "died" not in S.brief(s)["enemies"][1]  # back, and the death still counts; 李信 has not died
    gone = [e for e in s.recent_events if e.type is EventType.ENEMY_MISSING]
    assert [e.actors for e in gone] == [[6]]  # 李信 went missing; 米莱狄 was dead, and has not been back for long enough to be missing
    assert s.derived["enemies_missing"] == [{"hero": "李信", "unseen_s": 28.5}] and s.derived["alive_count"] == {"ally": 5, "enemy": 5}
    assert s.derived["back_for_s"] == {"5": 7.5} and S.brief(s)["enemies"][0] == {"hero": "米莱狄", "died": 1, "pos": None, "revived_s": 7.5}  # back at game 113, and it is 120.5
    fu.minimap(frame(141.0, [("enemy", "米莱狄", 0.9, 0.1)]))
    s = fu.state(141.0, clean(141.0), None, {})
    assert "back_for_s" not in s.derived and S.brief(s)["enemies"][0]["zone"]  # seen again: an ordinary sighting


def test_the_player_counts_among_the_dead_by_his_own_respawn_timer():
    fu = fuser()
    fu.minimap(frame(119.5))
    for k in range(4):
        fu.portraits({"t": 120.0 + k / 2, "g": 100.0 + k / 2, "enemy": [], "ally": [{"s": 15.0 - k / 2, "grey": True}]})
    s = fu.state(121.5, clean(121.5), (118.0, 133.0, 15.0), {})
    assert s.derived["alive_count"] == {"ally": 3, "enemy": 5} and s.heroes[0].alive.v is False and s.heroes[1].alive.v is False
    assert [h.team for h in s.heroes[:2]] == [Team.ALLY, Team.ALLY]


# The reader's own pieces, on drawn pictures (no frame of a video is kept in the repository).

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from hok.hud import deaths as D  # noqa: E402


def strip() -> np.ndarray:
    """A dark strip with a red ring (a dead enemy) at (60, 60) and a blue one (a teammate) at (160, 60), radius 24."""
    img = np.full((120, 240, 3), 40, np.uint8)
    cv2.circle(img, (60, 60), 24, (30, 30, 220), 5)
    cv2.circle(img, (160, 60), 24, (230, 150, 40), 5)
    return img


def test_a_ring_is_found_by_its_colour_round_an_empty_middle():
    red, blue = D.masks(strip())
    edge, middle = D.ring_share(red, 60, 60, 24)
    assert edge > 0.8 and middle == 0.0
    assert D.ring_share(red, 160, 60, 24)[0] == 0.0 and D.ring_share(blue, 160, 60, 24)[0] > 0.8  # the other colour is not a ring
    assert D.ring_share(red, 10, 60, 24) == (0.0, 1.0)  # partly off the picture: not read
    found = D._rings(red, 342)
    assert len(found) == 1 and abs(found[0][0] - 60) < 3 and abs(found[0][1] - 60) < 3 and abs(found[0][2] - 24) < 4
    full = strip()
    cv2.circle(full, (60, 60), 24, (30, 30, 220), -1)  # a red blob is not a ring
    assert D._rings(D.masks(full)[0], 342) == []


def test_a_portrait_is_known_again_dark_or_bright_but_not_under_something_else():
    rng = np.random.default_rng(0)
    face = rng.integers(0, 255, (14, 24)).astype(np.float32)
    assert D._alike(face, face) > 0.99
    assert D._alike(face * 0.3 + 5, face) > 0.99  # a dead teammate's portrait: the same picture, darker
    assert abs(D._alike(rng.integers(0, 255, (14, 24)).astype(np.float32), face)) < 0.3  # a panel over it
    assert D._alike(np.full((14, 24), 80, np.float32), face) == 0.0  # a flat patch: no likeness at all, and no division by zero
    frame = np.zeros((200, 300, 3), np.uint8)
    assert D._top(frame, 100.0, 100.0, 24.0).shape == (14, 24)


def test_the_number_sits_under_the_centre_of_its_portrait():
    x, y, w, h = D._digit_box(100.0, 100.0, 24.0, 0.8, 1.0)
    assert (w, h) == (78, 30) and x == 61 and y == 104  # as wide as two digits, centred, 0.8 radii down


def test_a_hero_with_several_forms_is_all_of_them_to_the_identifier():
    class Ident:
        by_name = {"关羽": 0, "元流之子(法师)": 1, "元流之子(坦克)": 2, "元歌": 3}

    assert D._classes(Ident, "关羽") == [0] and D._classes(Ident, "元流之子") == [1, 2] and D._classes(Ident, "盾山") == []
