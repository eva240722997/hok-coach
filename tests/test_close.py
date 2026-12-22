"""An enemy on top of the player's hero: his bar lies under the player's own, which the game draws over it, and the
detector has nobody. The game's own lock says where he is (`sight.locked_bar`, `lock_ring`), or the end of his bar that
sticks out (`beside_bar`). On drawn bars, in the px and the colours they have on the tablet; the readers were scored on
pictures of the training camp, which stay on the user's machine."""

import math
import threading

import cv2
import numpy as np
import pytest

from hok.live import aim as A
from hok.live import sight as SI

GRASS = np.full((1200, 1920, 3), (60, 100, 65), np.uint8)
MINE = (857.0, 537.0, 1063.0, 640.0)  # the player's own bar: 206 px wide, its box down to the feet
RED, GREEN, BLUE, MANA = (62, 58, 214), (75, 200, 90), (222, 150, 60), (225, 150, 95)
ORANGE = (32, 128, 240)


def a_hero_bar(im: np.ndarray, x: int, y: int, colour: tuple, left: float = 1.0, locked: bool = False, w: int = 206, level: bool = True) -> None:
    """A hero's bar whose box begins at (x, y): the badge with the level, the health (a dark edge, ticks, what is lost
    of it dark), a dark line, the mana; and the orange outline the game draws round all of it when he is locked."""
    if locked:
        line = np.zeros(im.shape[:2], np.uint8)
        if level:
            cv2.circle(line, (x - 30, y + 15), 38, 255, -1)
        cv2.rectangle(line, (x - 8, y - 9), (x + w + 12, y + 41), 255, -1)
        if level:
            cv2.circle(line, (x - 30, y + 15), 32, 0, -1)
        cv2.rectangle(line, (x - 8, y - 4), (x + w + 4, y + 35), 0, -1)
        im[line > 0] = ORANGE
    if level:
        cv2.circle(im, (x - 30, y + 15), 31, (20, 28, 30), -1)
        cv2.circle(im, (x - 30, y + 15), 27, (110, 190, 225), 3)
    cv2.rectangle(im, (x - 4, y - 4), (x + w + 2, y + 34), (14, 16, 14), -1)
    cv2.rectangle(im, (x, y), (x + round(w * left) - 1, y + 18), colour, -1)
    for t in range(1, 8):
        cv2.line(im, (x + t * w // 8, y), (x + t * w // 8, y + 9), (14, 16, 14), 1)
    cv2.rectangle(im, (x, y + 23), (x + w - 1, y + 29), MANA, -1)


def scene(dx: int, dy: int, locked: bool = True, colour: tuple = RED, left: float = 1.0, **kw) -> np.ndarray:
    """The enemy's bar (dx, dy) px from the player's own, and the player's own over it."""
    im = GRASS.copy()
    a_hero_bar(im, int(MINE[0]) + dx, int(MINE[1]) + dy, colour, left=left, locked=locked, **kw)
    a_hero_bar(im, int(MINE[0]), int(MINE[1]), GREEN)
    return im


# ---------------------------------------------------------------- the outline of a locked hero


@pytest.mark.parametrize("dx, dy", [(0, 0), (0, -30), (-60, -12), (70, 8), (25, 24), (-90, 0), (120, -40), (-150, 30), (0, 60)])
def test_a_locked_heros_outline_says_where_his_bar_is_though_the_players_own_lies_over_it(dx, dy):
    box, sure = SI.locked_bar(scene(dx, dy), MINE)
    assert abs(box[0] - MINE[0] - dx) <= 3 and abs(box[1] - MINE[1] - dy) <= 3 and sure >= 0.85


def test_without_an_outline_there_is_no_answer():
    assert SI.locked_bar(scene(0, -30, locked=False), MINE) is None
    assert SI.locked_bar(GRASS, MINE) is None


@pytest.mark.parametrize("w", [150, 189, 290])
def test_the_outline_of_a_locked_monster_is_no_heros(w):
    # its bar has the outline too, without the badge and of another length
    assert SI.locked_bar(scene(20, -45, w=w, level=False), MINE) is None


def test_the_outline_is_found_on_a_smaller_picture_too():
    im = cv2.resize(scene(-60, -12), None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
    box, _ = SI.locked_bar(im, tuple(v * 0.75 for v in MINE))
    assert abs(box[0] / 0.75 - MINE[0] + 60) <= 4 and abs(box[1] / 0.75 - MINE[1] + 12) <= 4


# ---------------------------------------------------------------- a bar that sticks out to the right


@pytest.mark.parametrize("dx, dy", [(60, 0), (100, -6), (140, 10), (190, 3)])
@pytest.mark.parametrize("left", [1.0, 0.9])
def test_a_bar_that_sticks_out_to_the_right_is_an_enemys(dx, dy, left):
    box, sure = SI.beside_bar(scene(dx, dy, locked=False, left=left), MINE)
    assert abs(box[0] - MINE[0] - dx) <= 4 and abs(box[1] - MINE[1] - dy) <= 3 and sure > 0.8


def test_a_teammates_bar_or_a_red_patch_there_is_not():
    assert SI.beside_bar(scene(100, 0, locked=False, colour=BLUE), MINE) is None
    assert SI.beside_bar(GRASS, MINE) is None
    im = GRASS.copy()
    cv2.rectangle(im, (1064, 520), (1200, 590), RED, -1)  # the flash of a blow: red, and no lines
    a_hero_bar(im, int(MINE[0]), int(MINE[1]), GREEN)
    assert SI.beside_bar(im, MINE) is None


def test_at_the_pictures_edge_it_gives_no_answer():
    assert SI.beside_bar(GRASS, (1700.0, 537.0, 1906.0, 640.0)) is None and SI.beside_bar(GRASS, (857.0, 10.0, 1063.0, 110.0)) is None


# ---------------------------------------------------------------- the ring under his feet


def a_ring(im: np.ndarray, x: float, y: float, start: float = 0.0, end: float = 360.0) -> None:
    cv2.ellipse(im, (round(x), round(y)), (round(SI.RING["a"]), round(SI.RING["b"])), 0, start, end, ORANGE, 3, cv2.LINE_AA)


ME = SI.my_ground(MINE)


@pytest.mark.parametrize("dx, dy", [(0, 40), (60, -20), (-110, 30), (150, 80)])
def test_the_ring_of_the_locked_one_is_found_near_the_hero(dx, dy):
    im = GRASS.copy()
    a_ring(im, ME[0] + dx, ME[1] + dy)
    x, y, sure = SI.lock_ring(im, ME)
    assert abs(x - round(ME[0] + dx)) <= 1.5 and abs(y - round(ME[1] + dy)) <= 1.5 and sure > 0.7


def test_half_a_ring_is_one_only_where_a_bar_says_somebody_stands():
    im = GRASS.copy()
    a_ring(im, ME[0] + 60, ME[1] - 20, 0, 170)
    assert SI.lock_ring(im, ME) is None
    x, y, _ = SI.lock_ring(im, ME, at=(ME[0] + 66, ME[1] - 15))
    assert abs(x - ME[0] - 60) <= 2 and abs(y - ME[1] + 20) <= 2
    assert SI.lock_ring(GRASS, ME) is None and SI.lock_ring(GRASS, ME, at=ME) is None


# ---------------------------------------------------------------- all of it together


def an_eye(frame: np.ndarray, enemies: list[tuple] = ()) -> tuple[A.Aim, dict]:
    aim = A.Aim.__new__(A.Aim)
    aim.hero, aim._beast_det, aim._det_lock = None, type("None_", (), {"find": lambda self, frame: []})(), threading.Lock()
    return aim, aim.view(frame, boxes=[("friendly", *MINE, 0.95), *(("enemy", *e, 0.9) for e in enemies)])


def the_place(box: tuple) -> tuple[float, float]:
    """Where he stands, in reaches, by his bar."""
    return SI.GROUND.to_world(SI.his_ground(box, MINE), SI.my_ground(MINE), 1920.0)


def test_an_enemy_under_the_players_own_bar_is_among_the_enemies():
    im = scene(-20, -28)
    aim, v = an_eye(im)
    assert v["enemies"] == []  # the detector had nobody
    got = aim.everybody(im, v)
    x, y = the_place((MINE[0] - 20, MINE[1] - 28, MINE[2] - 20, 0.0))
    assert len(got) == 1 and got[0]["covered"] and got[0]["what"] == "hero"
    assert math.hypot(got[0]["world"][0] - x, got[0]["world"][1] - y) < 0.03 and got[0]["ways"]


def test_he_is_there_once_whoever_has_him_and_where_the_ring_says():
    dx, dy = 95, -30
    im = scene(dx, dy)
    g = SI.his_ground((MINE[0] + dx, MINE[1] + dy, MINE[2] + dx, 0.0), MINE)
    ring = (g[0] + 9.0 + SI.LOCK_OFF[0], g[1] - 7.0 + SI.LOCK_OFF[1])  # he is not as tall as the bar's rule has it
    a_ring(im, *ring)
    aim, v = an_eye(im, [(MINE[0] + dx + 14, MINE[1] + dy + 5, MINE[2] + dx, MINE[3] + dy)])  # the detector's box, a little off
    got = aim.everybody(im, v)
    assert len(got) == 1 and got[0]["ringed"]
    assert abs(got[0]["ground"][0] - round(ring[0]) + SI.LOCK_OFF[0]) <= 2 and abs(got[0]["ground"][1] - round(ring[1]) + SI.LOCK_OFF[1]) <= 2


def test_an_enemy_in_the_open_stays_as_the_detector_has_him_and_the_near_one_comes_first():
    im = scene(-20, -28)
    far = (1300.0, 300.0, 1506.0, 400.0)
    a_hero_bar(im, 1300, 300, RED)
    aim, v = an_eye(im, [far])
    got = aim.everybody(im, v)
    assert [bool(e.get("covered")) for e in got] == [True, False] and got[1] == v["enemies"][0]


def test_one_directly_to_the_right_and_not_locked_is_found_too():
    im = scene(110, 0, locked=False)
    aim, v = an_eye(im)
    got = aim.everybody(im, v)
    x, y = the_place((MINE[0] + 110, MINE[1], MINE[2] + 110, 0.0))
    assert len(got) == 1 and math.hypot(got[0]["world"][0] - x, got[0]["world"][1] - y) < 0.03


def test_with_nobody_near_nothing_is_added():
    im = GRASS.copy()
    a_hero_bar(im, int(MINE[0]), int(MINE[1]), GREEN)
    aim, v = an_eye(im)
    assert aim.everybody(im, v) == [] and aim.everybody(im, {"me": None, "enemies": []}) == []


def test_the_length_of_the_players_own_bar_is_that_of_the_looks_before():
    # its left end is read to a pixel, the right end is not, and where he stands is reckoned from its middle
    aim = A.Aim.__new__(A.Aim)
    aim.hero = None
    for n in range(12):
        aim.view(GRASS, boxes=[("friendly", 857.0, 537.0, 1063.0 + (n % 3 - 1), 640.0, 0.95)])
    got = aim.view(GRASS, boxes=[("friendly", 857.0, 537.0, 1059.0, 640.0, 0.95)])["me"]["box"]
    assert got[0] == 857.0 and got[2] == pytest.approx(1063.0, abs=0.6)
    got = aim.view(GRASS, boxes=[("friendly", 857.0, 537.0, 1020.0, 640.0, 0.95)])["me"]["box"]
    assert got[2] == 1020.0  # that far off it is no misreading of an end


# ---------------------------------------------------------------- the number beside a skill's button


def a_number(im: np.ndarray, centre: tuple, digit: int, scale: float = 1.0) -> None:
    shape = np.array([int(b) for b in f"{SI.DIGITS[digit]:0308b}"], np.uint8).reshape(22, 14) * 255
    if digit == 1:
        shape = shape[:, 2:13] if shape[:, :2].sum() == 0 else shape
    shape = cv2.resize(shape, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    x, y = round(centre[0]) - 68, round(centre[1]) + 28
    im[y : y + shape.shape[0], x : x + shape.shape[1]][shape > 0] = (245, 245, 245)


@pytest.mark.parametrize("digit", [0, 2, 3])
@pytest.mark.parametrize("scale", [1.0, 1.2])
def test_the_number_of_casts_left_is_read_beside_the_button(digit, scale):
    im = (GRASS * 0.4).astype(np.uint8)
    a_number(im, (1600, 770), digit, scale)
    assert SI.charges(im, (1600.0, 770.0))[0] == digit


def test_with_no_number_there_none_is_read():
    im = GRASS.copy()
    assert SI.charges(im, (1600.0, 770.0)) is None
    cv2.circle(im, (1545, 810), 12, (250, 250, 250), -1)  # a white blot of a figure's size
    assert SI.charges(im, (1600.0, 770.0)) is None and SI.charges(im, (5000.0, 770.0)) is None


# ---------------------------------------------------------------- a tower is no post


@pytest.mark.parametrize("red, found", [((58, 50, 210), 1), ((66, 70, 200), 0)])
def test_a_towers_paler_red_is_no_posts(red, found):
    im = GRASS.copy()
    cv2.rectangle(im, (497, 297), (730, 316), (12, 14, 12), -1)
    cv2.rectangle(im, (500, 300), (727, 313), red, -1)  # 228 x 14 px beside a hero's 206
    sat = float(np.median(cv2.cvtColor(im[302:311, 510:720], cv2.COLOR_BGR2HSV)[..., 1]))
    assert (sat > SI.TOWER_SAT) == bool(found) and len(SI.post_bars(im, 206.0)) == found
