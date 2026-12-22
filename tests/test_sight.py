"""The swords' geometry and the hit judge of `hok.live.sight`: numbers measured on the tablet's training camp."""

import math

import cv2
import numpy as np
import pytest

from hok.live import sight as SI

ORIGIN = (959.6, 625.9)  # where the hero stood on the picture when the marker was read

# the crossed-swords marker the game drew for skill 3 with the finger at each angle (0 = right, 90 = down)
MARKER_3 = {-170: (599.3, 583.0), -150: (656.2, 506.6), -130: (742.2, 448.7), -90: (960.9, 401.1), -50: (1177.0, 448.5),
            -30: (1262.3, 506.4), -10: (1320.9, 582.9), 30: (1308.9, 761.6), 130: (692.3, 843.5), 170: (582.9, 670.6), 180: (585.3, 625.9)}
# and for skill 2
MARKER_2 = {-50: (1103.2, 510.4), -30: (1156.8, 549.1), -10: (1189.0, 597.8)}


@pytest.mark.parametrize("deg,seen", MARKER_3.items())
def test_the_ground_puts_skill_three_s_marker_where_the_game_drew_it(deg, seen):
    x, y = SI.GROUND.to_screen(math.cos(math.radians(deg)), math.sin(math.radians(deg)), ORIGIN)
    assert math.hypot(x - seen[0], y - seen[1]) < 4.0


@pytest.mark.parametrize("deg,seen", MARKER_2.items())
def test_skill_two_s_swords_meet_nearer(deg, seen):
    x, y = SI.GROUND.to_world(seen, ORIGIN)
    assert math.hypot(x, y) == pytest.approx(SI.DRAWN["2"], abs=0.004)  # the marker, not where the swords were found to meet
    assert SI.REACH["2"] > SI.DRAWN["2"] and SI.REACH["3"] > SI.DRAWN["3"]
    assert math.degrees(math.atan2(y, x)) == pytest.approx(deg, abs=0.6)


def test_a_place_goes_to_the_ground_and_back():
    for px in ((1262.0, 488.0), (700.0, 820.0), (960.0, 300.0)):
        back = SI.GROUND.to_screen(*SI.GROUND.to_world(px, ORIGIN), ORIGIN)
        assert back == pytest.approx(px, abs=1e-6)
    half = SI.GROUND.to_world((631.0, 244.0), (479.8, 312.95), frame_w=960.0)  # the same place in a half-size picture
    assert half == pytest.approx(SI.GROUND.to_world((1262.0, 488.0), ORIGIN), abs=1e-6)


def test_the_hero_and_the_dummy_stand_where_they_were_measured():
    mine = (868.3, 537.2, 1074.1, 642.8)
    assert SI.my_ground(mine) == pytest.approx(ORIGIN, abs=1.5)
    # the dummy's feet from his bar alone: read off the tablet, they were this far under the bar's top
    # (px, by where he stood about the hero: above, level, below)
    for box, under in (((1175.7, 384.5, 1381.6, 496.2), 91.0), ((700.0, 537.0, 906.0, 650.0), 94.5), ((860.0, 760.0, 1066.0, 880.0), 102.0)):
        gx, gy = SI.his_ground(box, mine)
        assert gy - box[1] == pytest.approx(under, abs=2.5)
        assert box[0] < gx < (box[0] + box[2]) / 2.0
    # the lower edge of his box says nothing: it is cut short when his feet are under something
    assert SI.his_ground((1175.7, 384.5, 1381.6, 470.0), mine) == SI.his_ground((1175.7, 384.5, 1381.6, 496.2), mine)


def test_an_enemy_where_the_swords_meet_is_aimed_at_straight_for_both_swords():
    for skill, d in (("3", 1.0), ("3", 1.05), ("3", 1.1), ("2", 0.65), ("2", 0.7)):
        best = SI.solve(d * 0.8, -d * 0.6, only=skill)[0]
        assert best.kind == "cross" and best.off == 0.0
        assert best.deg == pytest.approx(-36.87, abs=0.06)


# measured on the dummy, 2026-12-21, six bearings all round him: (skill, distance, the turns off his bearing at
# which the purple sword marked him, the turns at which the red one did), from ladders 8 degrees apart
GRID = (
    ("3", 0.725, (16, 32), (-24, -16)), ("3", 0.736, (16, 32), (-24, -8)), ("3", 0.741, (16, 32), (-24, -8)), ("3", 0.742, (16, 32), (-24, -8)),
    ("3", 0.581, (24, 40), (-40, -16)), ("3", 0.570, (24, 40), (-40, -24)), ("3", 0.544, (24, 40), (-40, -24)),
    ("3", 0.927, (0, 16), (-8, 0)), ("3", 0.943, (0, 16), (-8, 0)), ("3", 0.954, (0, 16), (-8, 0)), ("3", 0.948, (0, 8), (-8, 0)),
    ("3", 0.972, (0, 8), (-8, 0)), ("3", 1.009, (0, 8), (-8, 0)),
    ("2", 0.360, (16, 40), (-32, -16)), ("2", 0.355, (24, 40), (-40, -16)), ("2", 0.529, (8, 40), (-32, -8)), ("2", 0.544, (0, 24), (-32, 0)),
    ("2", 0.570, (0, 32), (-32, 0)), ("2", 0.581, (0, 24), (-24, 0)), ("2", 0.591, (8, 24), (-16, 8)),
)  # fmt: skip


@pytest.mark.parametrize("skill,d,purple,red", GRID)
def test_the_aim_is_inside_the_turns_that_marked_the_dummy(skill, d, purple, red):
    way = SI.solve(d, 0.0, only=skill)[0]
    if way.kind == "cross":  # straight at him: a turn at which both swords marked him
        assert purple[0] <= 0 <= purple[1] and red[0] <= 0 <= red[1]
    else:
        assert purple[0] <= way.off <= purple[1] and way.deg == pytest.approx(way.off, abs=0.06)  # clockwise: the purple sword
        other = SI.solve(d, 0.0, only=skill, turn=-1)[0]  # the red sword, the other way
        assert other.off == -way.off and red[0] - 4 <= other.off <= red[1] + 4


def test_straight_at_a_near_enemy_is_never_the_answer():
    # measured: the finger straight at the dummy marked him with neither sword at 0.53 to 0.75 reaches (skill 3)
    # and at 0.36 (skill 2): he stood between the two arcs
    for skill, ds in (("2", (0.26, 0.32, 0.36, 0.45, 0.5)), ("3", (0.5, 0.58, 0.66, 0.75, 0.84))):
        for d in ds:
            way = SI.solve(d, 0.0, only=skill)[0]
            assert way.kind == "arc" and abs(way.off) > SI.half_deg(skill, d) - SI.GUARD


def test_the_way_with_most_room_comes_first_and_no_sword_reaches_too_far():
    def ways(d, **kw):
        return [(o.skill, o.kind) for o in SI.solve(d * 0.8, -d * 0.6, **kw)]

    assert ways(0.66) == [("2", "cross"), ("3", "arc")]  # straight with skill 2 has more room than one sword of skill 3
    assert ways(0.3) == ways(0.55) == ways(0.2) == [("3", "arc"), ("2", "arc")]  # one sword of either
    assert ways(0.76) == [("2", "cross"), ("3", "arc")]  # skill 2's swords both land out to 0.78, as measured
    assert ways(0.8) == [("2", "arc"), ("3", "arc")]  # past that the finger still goes straight at him, and one sword lands
    assert ways(0.9) == [("3", "arc")] and ways(1.05) == [("3", "cross")]
    assert ways(1.14) == [("3", "cross")] and ways(1.17) == [("3", "arc")]  # skill 3's both land out to 1.15
    assert ways(1.19) == [("3", "arc")] and ways(1.22) == []  # the far end as measured, less 0.02: 1.20
    assert [(o.off, o.kind) for o in SI.solve(1.17, 0.0)] == [(0.0, "arc")]
    assert ways(1.0, only="2") == []
    assert SI.pass_deg("2", 0.9) is None
    rooms = [o.room for o in SI.solve(0.55, 0.0)]
    assert rooms == sorted(rooms, reverse=True) and all(r > 6 for r in rooms)


def test_on_top_of_the_hero_both_swords_go_straight_and_a_step_further_off_one_goes_past_him():
    # measured 2026-12-22 all round the hero: at 0.05 both swords land wherever the finger goes; at 0.09 to 0.11
    # both, straight at him; from 0.14 on he stands between the two arcs, and a turn of half a right angle puts
    # one of them through him, every time from 0.09 to 0.46
    for skill in ("2", "3"):
        for phi in range(0, 360, 30):
            on_top = SI.solve(*at(0.05, phi), only=skill)[0]
            assert on_top.kind == "cross" and on_top.off == 0.0 and on_top.room == 180.0
            assert SI.solve(*at(0.1, phi), only=skill)[0].kind == "cross"
        for d in (0.115, 0.14, 0.2, 0.26):
            way = SI.solve(d, 0.0, only=skill)[0]
            assert way.kind == "arc" and 38.0 <= way.off <= 58.0 and way.room >= 18.0


def test_the_mark_is_looked_for_on_his_middle_and_known_to_be_hidden_under_the_player_s_own_bar():
    box = (1175.7, 384.5, 1381.6, 496.2)
    gx, gy = SI.his_ground(box)
    x0, y0, x1, y1 = SI.mark_at(box)
    # every mark seen on the dummy sat 5 px left to 19 px right of where he stands, 5 to 31 px above it
    assert x0 < gx - 5 and x1 > gx + 19 and y0 < gy - 31 and y1 > gy - 5
    assert (x1 - x0) * (y1 - y0) < 70 * 60
    # measured: the dummy 0.35 reaches straight above the hero has his middle under the hero's name and bar
    mine = (867.8, 536.9, 1073.9, 641.2)
    assert SI.hidden(SI.mark_at((885.1, 447.3, 1092.4, 564.6)), mine) > 0.5
    assert SI.hidden(SI.mark_at(box), mine) == 0.0


def test_is_green_tells_the_player_s_bar_from_a_teammate_s():
    frame = np.full((300, 400, 3), 90, np.uint8)
    frame[100:116, 50:250] = cv2.cvtColor(np.uint8([[[60, 200, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]  # green
    frame[200:216, 50:250] = cv2.cvtColor(np.uint8([[[105, 200, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]  # blue
    assert SI.is_green(frame, (50, 100, 250, 190)) > 0.9
    assert SI.is_green(frame, (50, 200, 250, 290)) < 0.1


def _hsv(h, s, v):
    return cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]


def test_marks_count_a_new_slash_but_not_his_own_red_clothes_however_they_sway():
    where = (40, 40, 160, 160)
    calm = np.full((200, 200, 3), (90, 120, 90), np.uint8)
    calm[120:150, 80:110] = _hsv(178, 220, 230)  # the dummy's red cloak
    swayed = np.full((200, 200, 3), (90, 120, 90), np.uint8)
    swayed[120:150, 92:122] = _hsv(178, 220, 230)  # ...which sways
    marks = SI.Marks(where)
    marks.learn(calm)
    assert marks.see(calm) == (0, 0)
    assert marks.see(swayed)[1] > 100  # one picture of him is not enough to know his own red
    marks.learn(swayed)
    assert marks.see(swayed) == (0, 0) and marks.see(calm) == (0, 0)
    hurt = swayed.copy()
    hurt[60:66, 60:120] = _hsv(150, 200, 240)  # the purple sword's slash
    hurt[70:76, 60:120] = _hsv(178, 220, 230)  # the red sword's
    assert marks.see(hurt) == (360, 360)
    assert SI.purple(hurt, where) == 360 and SI.purple(calm, where) == 0


def test_a_purple_dress_is_not_taken_for_the_purple_sword_s_mark():
    # colours read off the pictures of 2026-12-22: 安琪拉's dress, its lit folds, the pink end of her hair; and the
    # mark, which is magenta where the purple sword alone struck and where both did
    where = (40, 40, 160, 160)
    dressed = np.full((200, 200, 3), (120, 130, 125), np.uint8)
    dressed[90:150, 60:140] = _hsv(138, 170, 110)  # the dress in shadow
    dressed[90:110, 60:140] = _hsv(140, 150, 170)  # ... and where the light falls on it
    dressed[60:90, 120:150] = _hsv(170, 95, 200)  # her hair
    assert SI.purple(dressed, where) == 0
    marks = SI.Marks(where)
    marks.learn(dressed)
    struck = dressed.copy()
    struck[100:120, 80:110] = _hsv(151, 215, 175)  # the purple sword's mark, on the dress itself
    assert marks.see(struck)[0] == 600 and SI.purple(struck, where) == 600


def test_judge_reads_the_marks_that_stay_not_the_flash():
    def watch(purple, red=None):
        return [(0.1 * i, m, (red or [0] * len(purple))[i]) for i, m in enumerate(purple)]

    quiet = [5, 4, 8, 3, 9, 5, 6, 4, 7, 5, 8, 4, 6, 5, 3, 9, 4, 6, 5, 7, 8, 5, 4, 6, 5, 7]
    # measured on the dummy: a miss; the purple sword alone; the red sword alone; both; a flash beside him
    miss = watch(quiet)
    by_purple = watch([5, 4, 8, 3, 9, 21, 31, 42, 211, 239, 2060, 828, 506, 359, 18, 331, 281, 128, 103, 87, 69, 64, 96, 107, 98, 86])
    by_red = watch(quiet, [0] * 12 + [136, 493, 182, 24, 42, 49, 26, 28, 50, 50, 27, 42, 46, 40])
    both = watch([5] * 14 + [135, 277, 1217, 1062, 38, 311, 281, 145, 89, 92, 144, 152], [0] * 14 + [4, 35, 280, 128, 0, 219, 382, 131, 59, 47, 95, 109])
    flash = watch([5] * 10 + [300, 1500, 900, 400, 60] + [6] * 11)
    assert SI.judge(miss) == {"hit": False, "double": False, "purple": 6, "red": 0, "n": 7}
    assert SI.judge(by_purple) == {"hit": True, "double": False, "purple": 87, "red": 0, "n": 7}
    got = SI.judge(by_red)
    assert got["hit"] is True and got["double"] is False and got["purple"] < SI.PURPLE_MIN and got["red"] >= SI.RED_MIN
    assert SI.judge(both)["hit"] is True and SI.judge(both)["double"] is True
    assert SI.judge(flash)["hit"] is False
    # another dummy's red bar come to stand over him is not a mark
    assert SI.judge(watch(quiet, [0] * 12 + [900] * 14))["hit"] is False
    assert SI.judge([])["hit"] is False


def _bar(frame, x, y, w, h, colour=(40, 40, 230)):
    cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), colour, -1)


def test_a_post_dummy_s_plain_bar_is_found_by_its_size_and_other_bars_are_left():
    # read off the tablet: a post's bar is 228 x 14 px beside a hero's 206 px bar; a tower's is as wide but
    # 10 px tall, a jungle monster's half as wide, a hero's is ticked and thinner
    frame = np.full((1200, 1920, 3), (60, 120, 70), np.uint8)
    _bar(frame, 800, 696, 228, 14)  # a post
    _bar(frame, 1016, 507, 228, 14)  # another
    _bar(frame, 1487, 148, 225, 10)  # a tower
    _bar(frame, 500, 900, 118, 12)  # a jungle monster
    _bar(frame, 300, 400, 206, 8)  # a hero's
    found = SI.post_bars(frame, 206.0)
    assert sorted((round(x0), round(y0)) for x0, y0, _, _ in found) == [(800, 696), (1016, 507)]
    assert all(round(x1 - x0) == 228 and round(y1 - y0) == 14 for x0, y0, x1, y1 in found)


def test_a_hurt_post_s_bar_is_taken_whole_red_and_black_and_a_hurt_hero_s_is_left():
    # read off the tablet: a post that has lost health keeps its bar's size, red from the left for what is
    # left and pure black to the right end; a hero's lost health is dark grey
    frame = np.full((1200, 1920, 3), (60, 120, 70), np.uint8)
    _bar(frame, 800, 696, 228, 14, (0, 0, 0))
    _bar(frame, 800, 696, 60, 14)  # a quarter left
    _bar(frame, 300, 300, 228, 14, (0, 0, 0))
    _bar(frame, 300, 300, 8, 14)  # nearly dead
    _bar(frame, 1200, 500, 206, 14, (60, 60, 60))
    _bar(frame, 1200, 500, 50, 14)  # a hurt hero's: grey, and a hero's width
    _bar(frame, 1500, 800, 70, 14)  # a red stub with scenery after it
    found = SI.post_bars(frame, 206.0)
    assert sorted((round(x0), round(y0), round(x1 - x0)) for x0, y0, x1, _ in found) == [(300, 300, 228), (800, 696, 228)]


def test_the_gold_aura_is_painted_only_where_it_covers_nothing_that_is_read():
    # the app paints a crescent either side of the hero on the screen the readers read: one drawn over an
    # enemy's bar cuts the bar in two, and he is no longer found
    me, k = (959.0, 625.0), 1920.0 / 2800.0
    assert SI.aura_sides(me, [], k) == "lr"
    above = (845.0, 300.0, 1073.0, 314.0)  # a post's bar straight above, 1.07 reaches off: clear of both
    assert SI.aura_sides(me, [above], k) == "lr"
    left = (600.0, 520.0, 828.0, 534.0)  # a post level with the hero to the left, 0.7 reaches off: its bar runs under the left crescent
    assert SI.aura_sides(me, [left], k) == "r"
    right = (1090.0, 520.0, 1318.0, 534.0)
    assert SI.aura_sides(me, [right], k) == "l" and SI.aura_sides(me, [left, right], k) == ""
    near_miss = (500.0, 520.0, 700.0, 534.0)  # ends 36 px short of the left crescent: clear standing still, not while walking
    assert SI.aura_sides(me, [near_miss], k) == "lr" and SI.aura_sides(me, [near_miss], k, margin=60.0) == "r"


def _post(frame, x, y, left):
    _bar(frame, x, y, 228, 14, (0, 0, 0))
    if left:
        _bar(frame, x, y, int(228 * left), 14)


def test_a_post_s_own_bar_says_what_a_cast_did_where_the_mark_cannot():
    # seen on the tablet 2026-12-21: the cast that emptied a puppet's bar (0.73 of it left before) left no
    # mark to read, and was called a miss; a puppet that is not invincible shows a hit in its bar
    def ground():
        return np.full((1200, 1920, 3), (60, 120, 70), np.uint8)

    def after(x, y, left):
        frame = ground()
        if left is not None:
            _post(frame, x, y, left)
        return frame

    before, bar = after(1042, 307, 0.73), (1042.0, 307.0, 1270.0, 321.0)
    assert SI.post_left(before, bar) == pytest.approx(0.73, abs=0.01)
    assert SI.health_verdict(before, after(1042, 307, 0.36), bar, burst=False) == "hurt"
    assert SI.health_verdict(before, after(1042, 307, 0.73), bar, burst=True) == ""  # the swords came and took nothing
    assert SI.health_verdict(before, after(1042, 307, 0.9), bar, burst=True) == ""  # healed is not hurt
    assert SI.health_verdict(before, after(0, 0, None), bar, burst=True) == "killed"
    assert SI.health_verdict(before, after(0, 0, None), bar, burst=False) == ""  # gone, but no sword was seen on him
    assert SI.health_verdict(before, after(1100, 350, 0.36), bar, burst=True) == "moved"  # the player walked: nothing is known
    assert SI.health_verdict(before, after(300, 900, 0.73), bar, burst=True) == "killed"  # another post far off is not him


def test_a_post_s_bar_half_under_something_is_not_taken_for_one():
    frame = np.full((1200, 1920, 3), (60, 120, 70), np.uint8)
    _bar(frame, 800, 696, 228, 14)
    _bar(frame, 880, 690, 150, 30, (60, 200, 60))  # the player's own green bar drawn over it
    assert SI.post_bars(frame, 206.0) == []


def test_a_post_stands_under_the_middle_of_its_bar_and_its_mark_is_looked_for_on_the_figure():
    bar = (800.0, 696.0, 1028.0, 710.0)
    gx, gy = SI.post_ground(bar)
    assert gx == pytest.approx(914.0) and gy == pytest.approx(696.0 + 0.44 * 228.0)
    x0, y0, x1, y1 = SI.post_mark_at(bar)
    assert x0 < gx < x1 and y0 < gy - 30 and y1 >= gy  # from under the bar down to the post's foot
    assert y0 > bar[3]  # never the bar itself: it is red, as a sword's mark is


def test_the_purple_mark_s_red_fringe_is_not_taken_for_the_red_sword():
    # read off 273 judged shots: beside a purple mark, red was 0-22 with the purple sword alone and 30 and more with both
    def seen(purple, red):
        return [(1.9 + 0.1 * i, purple, red) for i in range(8)]

    alone, both = SI.judge(seen(118, 22)), SI.judge(seen(86, 82))
    assert alone["hit"] and not alone["double"]
    assert both["hit"] and both["double"]
    red_only = SI.judge(seen(0, 18))  # with no purple mark, 15 and more red is the red sword's mark
    assert red_only["hit"] and not red_only["double"]


def at(d, phi):
    return d * math.cos(math.radians(phi)), d * math.sin(math.radians(phi))


@pytest.mark.parametrize("d", (0.3, 0.45, 0.55, 0.62, 0.7, 0.8, 0.9, 1.0, 1.1))
def test_one_enemy_alone_is_shot_at_as_before(d):
    one, many = SI.solve(*at(d, -30.0)), SI.solve_many([at(d, -30.0)])
    assert [(o.skill, o.kind) for o in many] == [(o.skill, o.kind) for o in one]
    assert many[0].deg == pytest.approx(one[0].deg, abs=0.6) and many[0].hits == ["both" if one[0].kind == "cross" else "purple"]


def test_both_swords_on_the_first_enemy_come_before_anything_else():
    # he stands where skill 3's swords meet; a second enemy stands on the purple arc of a turned shot
    first, second = at(1.05, 0.0), at(0.75, 30.0)
    best = SI.solve_many([first, second])[0]
    assert best.skill == "3" and best.kind == "cross" and best.hits[0] == "both"
    assert abs(best.off) <= SI.half_deg("3", 1.05) - SI.pass_deg("3", 1.05) - SI.GUARD + 0.5  # still inside both swords' turns


def test_a_sword_s_side_takes_in_a_second_enemy_without_giving_up_the_cross():
    # the second enemy is nearer and just beside the line to the first: a small turn keeps both swords on the
    # first and runs one sword's arc through the second
    first = at(1.02, 0.0)
    c = SI.pass_deg("3", 0.9)
    second = at(0.9, -(c - 2.0))  # the purple sword lands on him with the finger 2 degrees clockwise of the first
    best = SI.solve_many([first, second])[0]
    assert best.hits == ["both", "purple"] and best.room >= 0.0
    alone = SI.solve_many([first])[0]
    assert alone.hits == ["both"] and alone.room >= best.room


def test_with_no_cross_to_be_had_each_sword_takes_one_enemy():
    # two enemies at 0.8 reaches, as far apart as the two arcs are there: purple through one, red through the other
    c = SI.pass_deg("3", 0.8)
    best = SI.solve_many([at(0.8, -c), at(0.8, +c)], only="3")[0]
    assert best.hits == ["purple", "red"] and best.deg == pytest.approx(0.0, abs=1.0) and best.kind == "arc"
    # the other way round the first enemy gets the red sword
    assert SI.solve_many([at(0.8, +c), at(0.8, -c)], only="3")[0].hits == ["red", "purple"]
    # too far apart for both: the first enemy is still hit, with the sword asked for
    lone = SI.solve_many([at(0.8, -60.0), at(0.8, 60.0)], only="3")[0]
    assert lone.hits == ["purple", ""] and lone.deg == pytest.approx(-60.0 + c, abs=0.6)


def test_an_enemy_no_sword_reaches_gives_no_shot_and_does_not_spoil_the_others():
    assert SI.solve_many([at(1.4, 0.0), at(0.8, 0.0)]) == []  # the first is too far: the caller puts another first
    best = SI.solve_many([at(0.9, 0.0), at(0.3, 180.0), at(2.0, 0.0)])[0]
    assert best.hits == ["purple", "", ""]


def test_one_on_top_of_the_hero_and_one_behind_him_are_taken_together():
    best = SI.solve_many([at(0.1, 0.0), at(0.8, 0.0)])[0]
    assert best.hits[0] == "both" and best.hits[1]


def test_where_both_swords_land_and_how_far_to_walk_for_it():
    b2, b3 = SI.cross_band("2"), SI.cross_band("3")
    assert b2 == pytest.approx((0.62, 0.78), abs=0.015) and b3 == pytest.approx((0.98, 1.15), abs=0.015)
    for skill, (lo, hi) in (("2", b2), ("3", b3)):
        assert SI.solve(lo + 0.01, 0.0, only=skill)[0].kind == "cross" and SI.solve(hi - 0.01, 0.0, only=skill)[0].kind == "cross"
        assert SI.solve(lo - 0.03, 0.0, only=skill)[0].kind == "arc"
    assert SI.to_cross(0.7) is None and SI.to_cross(1.05) is None  # he stands where a skill's swords meet
    assert SI.to_cross(0.5) == ("2", pytest.approx(0.12, abs=0.02))  # nearer than skill 2's: back off a little
    assert SI.to_cross(0.77) is None  # skill 2's swords both land out to 0.78
    assert SI.to_cross(0.84) == ("2", pytest.approx(-0.06, abs=0.02))  # between the two: a step nearer is the shorter walk
    assert SI.to_cross(0.93) == ("3", pytest.approx(0.05, abs=0.02))
    assert SI.to_cross(1.19) == ("3", pytest.approx(-0.04, abs=0.02))  # in reach of one sword, a step nearer for both
    assert SI.to_cross(0.8, only="3") == ("3", pytest.approx(0.18, abs=0.02))


def _hsv(h, s, v):
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])


def test_enemy_minions_are_found_by_their_small_pink_bars_whatever_health_is_left():
    # read off the tablet: a foot minion's bar is 75 x 8 px beside a 206 px hero bar, a siege cart's 99 x 8,
    # pink-red for the health left and black after it
    frame = np.full((1200, 1920, 3), (60, 120, 70), np.uint8)
    pink = _hsv(176, 130, 180)
    _bar(frame, 700, 500, 75, 8, (10, 10, 10))
    _bar(frame, 700, 500, 30, 8, pink)  # a foot minion, hurt
    _bar(frame, 900, 520, 99, 8, pink)  # a cart, whole
    _bar(frame, 1100, 600, 75, 8, _hsv(60, 200, 200))  # a friendly one: green
    _bar(frame, 300, 300, 228, 14)  # a post
    _bar(frame, 1300, 700, 40, 8, pink)  # a stub of red with scenery after it
    _bar(frame, 1500, 300, 50, 8, (10, 10, 10))
    _bar(frame, 1500, 300, 30, 8, pink)  # a foot minion's, its right end under something: still one
    found = SI.minion_bars(frame, 206.0)
    assert sorted((round(x0), round(y0), round(x1 - x0), left) for x0, y0, x1, _, left in found) == [(700, 500, 75, 0.4), (900, 520, 99, 1.0), (1500, 300, 75, 0.4)]
    found = sorted(found)
    assert SI.post_bars(frame, 206.0) == [(300.0, 300.0, 528.0, 314.0)]
    gx, gy = SI.minion_ground(found[0], 206.0)
    assert gy > found[0][3] and abs(gx - (found[0][0] + found[0][2]) / 2) < 1e-6


def test_a_wave_cast_goes_where_the_arcs_pass_through_the_most():
    # three minions set on skill 3's purple arc for a finger pointing right, and one off to the side
    foes = []
    for d in (0.6, 0.8, 0.95):
        phi = math.radians(-SI.pass_deg("3", d))
        foes.append((d * math.cos(phi), d * math.sin(phi)))
    foes.append((0.7 * math.cos(math.radians(140.0)), 0.7 * math.sin(math.radians(140.0))))
    best = SI.solve_wave(foes)[0]
    assert best.skill == "3" and best.count == 3 and best.hits[3] == ""
    assert abs(best.deg) <= 8.0  # a little off straight takes the furthest one with both swords
    assert SI.solve_wave(foes, only="2")[0].count < 3
    assert SI.solve_wave([(2.0, 0.0)]) == []


def test_a_skill_button_is_ready_when_it_looks_as_it_did_ready():
    rng = np.random.default_rng(7)
    ready = cv2.GaussianBlur(rng.integers(40, 200, (93, 93, 3), dtype=np.uint8), (0, 0), 6)
    assert SI.button_match(ready.copy(), ready) == 1.0
    indigo = (0.35 * ready + 0.65 * np.array([150, 50, 60])).astype(np.uint8)  # no charge left: the same picture tinted
    assert SI.button_match(indigo, ready) < SI.READY_MIN
    cooling = np.full_like(ready, 35)
    cv2.putText(cooling, "7", (30, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4)
    assert SI.button_match(cooling, ready) < SI.READY_MIN
    assert SI.button_match(np.full_like(ready, 250), ready) == 1.0  # the flash of a skill come back
    assert SI.button_match(None, ready) == 0.0
    frame = np.zeros((1200, 1920, 3), np.uint8)
    assert SI.button_cut(frame, (1600.0, 773.0)).shape == (93, 93, 3) and SI.button_cut(frame, (1915.0, 773.0)) is None


def stick_picture(deg: float | None, width: int = 1920) -> np.ndarray:
    """A picture of grass with the movement stick's arc drawn like the game's (none for None).

    The game's arc is a crescent on the stick's ring: about a third of a turn, thick in the middle and thin
    at its ends, 1400 px of it in a picture 1920 wide.
    """
    k = width / 1920.0
    img = np.full((int(1200 * k), width, 3), (60, 110, 70), np.uint8)
    cv2.circle(img, (int(725 * k), int(868 * k)), int(10 * k), (255, 230, 40), -1)  # a puppet's shield: cyan too, and small
    if deg is not None:
        cx, cy = 296 + 30 * math.cos(math.radians(deg)), 955 + 30 * math.sin(math.radians(deg))
        turns = np.linspace(-33.0, 33.0, 67)

        def at(r: float, t: float) -> tuple[float, float]:
            return cx + r * math.cos(math.radians(deg + t)), cy + r * math.sin(math.radians(deg + t))

        outer = [at(173.0, t) for t in turns]
        inner = [at(172.0 - 11.0 * math.cos(math.radians(90.0 * t / 33.0)) ** 2, t) for t in turns[::-1]]
        cv2.fillPoly(img, [np.int32(np.array(outer + inner) * k)], (255, 230, 40))
    return img


def test_the_stick_is_read_by_its_arc_and_reads_as_nothing_at_rest():
    for deg in (-170.0, -135.0, -90.0, -20.0, 0.0, 45.0, 75.0, 135.0, 179.0):
        got = SI.stick_dir(stick_picture(deg))
        assert got is not None, deg
        assert abs((got[0] - deg + 180.0) % 360.0 - 180.0) < 2.0, (deg, got)
        assert 0.3 < got[1] <= 1.0
    assert SI.stick_dir(stick_picture(None)) is None  # the small cyan disc alone is no arc
    half = SI.stick_dir(stick_picture(60.0, width=960))  # a picture half the size: the sizes go with the width
    assert half is not None and abs(half[0] - 60.0) < 3.0


def test_a_cyan_patch_that_is_no_arc_of_the_ring_is_not_the_stick():
    img = stick_picture(None)
    cv2.rectangle(img, (200, 900), (330, 912), (255, 230, 40), -1)  # as big as the arc, and straight
    assert SI.stick_dir(img) is None
    img = stick_picture(None)
    cv2.ellipse(img, (300, 950), (60, 60), 0, 0, 359, (255, 230, 40), 4)  # a whole ring, and a small one
    assert SI.stick_dir(img) is None


def test_skill_one_jumps_the_way_the_stick_is_pulled_or_away_from_an_enemy_on_top_of_the_hero():
    # the hero jumps against the drag: the stick pulled down and left (135) -> the drag goes up and right (-45)
    assert SI.dash_plan(135.0, (0.2, -90.0)) == ("drag", -45.0)
    assert SI.dash_plan(-170.0, None) == ("drag", 10.0)
    assert SI.dash_plan(0.0, (0.9, 30.0)) == ("drag", -180.0)  # the stick decides, wherever the enemy is
    # the stick at rest: at an enemy on top of the hero (the tomb at him, the hero away), not at one farther off
    assert SI.dash_plan(None, (0.2, -90.0)) == ("drag", -90.0)
    assert SI.dash_plan(None, (SI.HUG + 0.05, -90.0)) is None
    # nobody seen: the game aims it
    assert SI.dash_plan(None, None) == ("tap", None)


def _pad(frame, x, y, r, edge=(90, 90, 255)):
    """One of the tablet's floating buttons as the app paints it: a dim disc with a bright edge (red: no target)."""
    cv2.circle(frame, (x, y), r, (50, 60, 110), -1)
    cv2.circle(frame, (x, y), r, edge, 5)


def test_a_post_s_bar_that_runs_under_one_of_the_tablet_s_buttons_is_mended_from_the_end_that_shows():
    # 2026-12-21: the 反打 button lay over the right half of the puppet's bar, its red edge ran into the bar's
    # red, and every press answered that no enemy was seen
    def grass():
        return np.full((1200, 1920, 3), (60, 120, 70), np.uint8)

    def hurt_bar(frame, x=1194, y=551, red=110):
        _bar(frame, x, y, 228, 14, (0, 0, 0))
        _bar(frame, x, y, red, 14)

    right = grass()
    hurt_bar(right)
    _pad(right, 1399, 555, 62)  # over the bar's right end
    assert SI.post_bars(right, 206.0) == []  # not told of the button: a bar partly under something
    (bar,) = SI.post_bars(right, 206.0, pads=[(1399.0, 555.0, 62.0)])
    assert abs(bar[0] - 1194) <= 1 and abs(bar[2] - 1422) <= 2 and (bar[1], bar[3]) == (551.0, 565.0)

    left = grass()
    hurt_bar(left, red=200)
    _pad(left, 1200, 560, 62)  # over its left end: what shows is red, then black to the bar's own right end
    (bar,) = SI.post_bars(left, 206.0, pads=[(1200.0, 560.0, 62.0)])
    assert abs(bar[0] - 1194) <= 2 and abs(bar[2] - 1422) <= 1

    full = grass()
    _bar(full, 1194, 551, 228, 14)  # full health, the left end under a button: it ends where its red ends
    _pad(full, 1200, 560, 62)
    (bar,) = SI.post_bars(full, 206.0, pads=[(1200.0, 560.0, 62.0)])
    assert abs(bar[0] - 1194) <= 2 and abs(bar[2] - 1422) <= 1

    middle = grass()
    hurt_bar(middle, red=200)
    _pad(middle, 1300, 556, 40)  # over its middle: both ends show, and it is one bar
    (bar,) = SI.post_bars(middle, 206.0, pads=[(1300.0, 556.0, 40.0)])
    assert abs(bar[0] - 1194) <= 1 and abs(bar[2] - 1422) <= 2


def test_red_beside_a_button_that_does_not_go_on_as_a_bar_is_no_post():
    frame = np.full((1200, 1920, 3), (60, 120, 70), np.uint8)
    _bar(frame, 1194, 551, 60, 14)  # red of a bar's height that stops at a button...
    _pad(frame, 1290, 555, 40)
    # ...but a post's bar would come out on the button's far side, and there is grass there
    assert SI.post_bars(frame, 206.0, pads=[(1290.0, 555.0, 40.0)]) == []
    # a whole bar with a button drawn nowhere near it is read as before, and so is one a button is only said to cover
    clear = np.full((1200, 1920, 3), (60, 120, 70), np.uint8)
    _bar(clear, 800, 696, 228, 14)
    assert SI.post_bars(clear, 206.0, pads=[(300.0, 300.0, 62.0)]) == [(800.0, 696.0, 1028.0, 710.0)]
    (bar,) = SI.post_bars(clear, 206.0, pads=[(900.0, 700.0, 62.0)])
    assert abs(bar[0] - 800) <= 1 and abs(bar[2] - 1028) <= 2


# -- the reach window: only what a sword can reach, and 2 cm more, is read ----------------------------------

ME = (960.0, 626.0)  # the point under the hero's feet in a 1920 px wide picture of the camp


def test_the_reach_window_holds_the_bar_of_an_enemy_at_the_swords_far_end_whichever_way_he_stands():
    x0, y0, x1, y1 = SI.reach_window(ME, (1200, 1920, 3), pad=0.0)
    far = SI.PASS["3"][-1][0]
    for deg in range(0, 360, 15):
        gx, gy = SI.GROUND.to_screen(far * math.cos(math.radians(deg)), far * math.sin(math.radians(deg)), ME, 1920.0)
        post = (gx - 114.0, gy - 0.44 * 228.0, gx + 114.0, gy - 0.44 * 228.0 + 14.0)  # `post_ground` the other way
        hero = (gx + 0.085 * 206.0 - 103.0, gy - 0.459 * 206.0, gx + 0.085 * 206.0 + 103.0, gy)  # `his_ground` the other way, feet and all
        for b in (post, hero):
            assert x0 <= b[0] and b[2] <= x1 and y0 <= b[1] and b[3] <= y1, (deg, b)


def test_the_reach_window_keeps_the_players_two_centimetres_clear_all_round_and_stays_on_the_picture():
    bare, padded = SI.reach_window(ME, (1200, 1920, 3), pad=0.0), SI.reach_window(ME, (1200, 1920, 3))
    assert [bare[0] - padded[0], padded[2] - bare[2], bare[1] - padded[1], padded[3] - bare[3]] == [144, 144, 144, 144]
    assert (padded[2] - padded[0]) * (padded[3] - padded[1]) < 0.7 * 1920 * 1200  # two thirds of the picture, not all of it
    corner = SI.reach_window((100.0, 100.0), (1200, 1920, 3))
    assert corner[0] == 0 and corner[1] == 0 and corner[2] <= 1920 and corner[3] <= 1200


def test_the_reach_window_is_the_same_share_of_a_smaller_picture():
    big, small = SI.reach_window(ME, (1200, 1920, 3)), SI.reach_window((480.0, 313.0), (600, 960, 3))
    assert all(abs(b / 2.0 - s) <= 1.0 for b, s in zip(big, small))


def test_post_bars_inside_the_window_are_read_the_same_and_those_outside_are_not_read():
    frame = np.full((1200, 1920, 3), (60, 120, 70), np.uint8)
    _bar(frame, 800, 696, 228, 14)  # within reach
    _post(frame, 1016, 507, 0.4)  # within reach, hurt
    _bar(frame, 1690, 300, 228, 14)  # far to the right
    window = SI.reach_window(ME, frame.shape)
    whole, part = SI.post_bars(frame, 206.0), SI.post_bars(frame, 206.0, window=window)
    assert len(whole) == 3 and sorted(part) == sorted(b for b in whole if b[2] <= window[2])
    assert sorted((round(b[0]), round(b[1])) for b in part) == [(800, 696), (1016, 507)]


def test_a_button_over_a_bar_is_still_mended_when_only_the_window_is_read():
    frame = np.full((1200, 1920, 3), (60, 120, 70), np.uint8)
    _bar(frame, 1194, 551, 228, 14)
    _pad(frame, 1400, 556, 62)  # over the bar's right end
    pads = [(1400.0, 556.0, 62.0)]
    assert SI.post_bars(frame, 206.0, pads=pads, window=SI.reach_window(ME, frame.shape)) == SI.post_bars(frame, 206.0, pads=pads) != []


def test_minion_bars_are_read_the_same_inside_the_window():
    frame = np.full((1200, 1920, 3), (60, 120, 70), np.uint8)
    pink = _hsv(176, 130, 180)
    _bar(frame, 700, 500, 75, 8, (10, 10, 10))
    _bar(frame, 700, 500, 30, 8, pink)
    _bar(frame, 900, 520, 99, 8, pink)
    _bar(frame, 60, 80, 99, 8, pink)  # in the picture's corner: out of reach
    window = SI.reach_window(ME, frame.shape)
    whole, part = SI.minion_bars(frame, 206.0), SI.minion_bars(frame, 206.0, window=window)
    assert len(whole) == 3 and len(part) == 2 and all(b in whole for b in part)


def test_the_fast_colour_mask_is_the_same_as_comparing_the_channels_one_by_one():
    rng = np.random.default_rng(7)
    hsv = np.dstack([rng.integers(0, 180, (60, 80), np.uint8), rng.integers(0, 256, (60, 80), np.uint8), rng.integers(0, 256, (60, 80), np.uint8)])
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    assert np.array_equal(SI._hued(hsv, ((0, 6), (174, 180)), 151, 171), (((h <= 6) | (h >= 174)) & (s > 150) & (v > 170)).astype(np.uint8))
    assert np.array_equal(SI._hued(hsv, ((168, 180), (0, 5)), 90, 140), (((h >= 168) | (h <= 5)) & (s >= 90) & (v >= 140)).astype(np.uint8))
    assert np.array_equal(SI._hued(hsv, ((80, 105),), 60, 225), ((h >= 80) & (h <= 105) & (s >= 60) & (v >= 225)).astype(np.uint8))


# ---------------------------------------------------------------- the wave: the cross on the clump, the sides on the loners


def on_purple(skill: str, finger: float, d: float) -> tuple[float, float]:
    """A place the purple sword passes when the finger points `finger`: the sword runs `pass_deg` behind it."""
    return at(d, finger - SI.pass_deg(skill, d))


def test_the_cross_on_a_clump_beats_one_sword_each_on_more_of_them():
    # The user's rule. Three minions stand where skill 3's swords meet; four more are strung along one arc of
    # a cast pointing elsewhere. Four grazed was worth more than three crossed, before: now a cast is worth
    # the swords it lands.
    clump = [at(1.08, 0.0), at(1.10, 3.0), at(1.06, -3.0)]
    strung = [on_purple("3", 120.0, d) for d in (0.60, 0.70, 0.80, 0.90)]
    best = SI.solve_wave(clump + strung)[0]
    assert best.skill == "3" and abs(best.deg) <= 3.0
    assert best.hits[:3] == ["both", "both", "both"] and best.both == 3 and best.swords == 6
    graze = SI.Shot("3", 120.0, "wave", 0.0, 0.0, ["", "", "", "purple", "purple", "purple", "purple"])
    assert graze.count > best.count and graze.swords < best.swords  # what the old rule preferred, and why it loses


def test_the_sides_take_in_a_loner_without_giving_up_the_cross():
    clump = [at(1.08, 0.0), at(1.10, 2.0)]
    loner = on_purple("3", 2.0, 0.70)  # off to the side, where the purple sword passes on its way out
    best = SI.solve_wave(clump + [loner])[0]
    assert best.hits == ["both", "both", "purple"] and (best.both, best.count, best.swords) == (2, 3, 5)
    assert SI.solve_wave(clump)[0].swords == 4  # and with nobody alone the cross is all there is


def test_swords_being_equal_the_cast_that_reaches_more_of_them_wins():
    # the cross on one minion is worth what a sword each on two is: then the two, as the user asked before
    one_crossed = at(1.10, 0.0)
    two_grazed = [on_purple("3", 150.0, d) for d in (0.60, 0.80)]
    best = SI.solve_wave([one_crossed] + two_grazed)[0]
    assert best.swords == 2 and best.count == 2 and best.hits == ["", "purple", "purple"]
    assert SI.solve_wave([one_crossed] + two_grazed[:1])[0].hits == ["both", ""]  # but the cross on one beats a sword on one


def test_beyond_where_both_swords_land_a_minion_counts_one_sword():
    far = SI.solve_wave([at(SI.BOTH_END["3"] + 0.03, 0.0)])[0]
    assert far.count == 1 and far.both == 0 and far.swords == 1 and far.hits[0] in ("purple", "red")
    inside = SI.solve_wave([at(SI.BOTH_END["3"] - 0.03, 0.0)])[0]
    assert inside.both == 1 and inside.swords == 2


def test_the_nearer_skill_crosses_a_clump_the_longer_one_can_only_graze():
    # a clump at skill 2's meeting distance: skill 3's swords are still wide apart there
    clump = [at(0.72, -40.0), at(0.74, -38.0)]
    shots = SI.solve_wave(clump)
    assert shots[0].skill == "2" and shots[0].both == 2
    assert all(s.swords <= shots[0].swords for s in shots[1:])


def test_the_wave_button_is_gold_when_the_cross_is_on_a_clump():
    clump = [at(1.08, 0.0), at(1.10, 2.0)]
    assert SI.wave_gold(SI.solve_wave(clump), 2)
    assert SI.wave_gold(SI.solve_wave(clump + [at(0.55, 150.0)]), 3)  # a third one elsewhere does not take the gold away
    nearer = [at(0.88, 0.0), at(0.90, 2.0)]  # the same clump a step nearer: between the two skills' crosses, one sword each
    assert SI.solve_wave(nearer)[0].both == 0 and not SI.wave_gold(SI.solve_wave(nearer), 2)
    assert SI.wave_gold(SI.solve_wave([at(1.08, 0.0)]), 1)  # the only minion there is, in the cross
    assert not SI.wave_gold(SI.solve_wave([at(1.08, 0.0), at(0.55, 150.0)]), 2)  # one crossed while another stands apart: not a clump
    assert not SI.wave_gold([], 0)


def a_clump_and_a_loner() -> list[tuple[float, float]]:
    """Two minions where skill 2's swords meet, one where skill 3's do -- with those two on skill 3's sides."""
    return [at(0.72, 19.0), at(0.74, 22.0), at(1.12, 0.0)]


def test_swords_being_equal_the_cross_goes_to_the_clump_and_not_to_the_loner():
    # Skill 3 straight at the loner crosses him and takes the two with one sword each: four swords, three
    # reached. Skill 2 at the two crosses both: four swords, two reached. The cross goes "where most minions
    # is gathering", so the second -- the first is that rule the wrong way round.
    best, other = SI.solve_wave(a_clump_and_a_loner())
    assert (other.skill, other.swords, other.both, other.count) == ("3", 4, 1, 3)
    assert (best.skill, best.swords, best.both, best.count) == ("2", 4, 2, 2)
    assert best.hits == ["both", "both", ""]
    assert SI.wave_gold([best, other], 3) and not SI.wave_gold([other], 3)
