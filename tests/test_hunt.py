"""The basic attack and the jungle's monsters: what Kill and 清兵 do while no skill can be cast ("it should used up all CDs
and then 普工 to fill gap", the user, 2026-12-22), and with no enemy and no minion in reach (enemy, then minion, then
monster, 2026-12-21)."""

import math
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from hok.live import aim as A
from hok.live import rotation as RO
from hok.live import sight as SI

FRAME = np.zeros((1200, 1920, 3), np.uint8)
HERO = "干将莫邪"
READY = {"2": True, "3": True, "ult": True}


def at(d: float, phi: float) -> tuple[float, float]:
    return d * math.cos(math.radians(phi)), d * math.sin(math.radians(phi))


def a_monster(kind: str, d: float, phi: float = 0.0, left: float | None = None) -> dict:
    from hok.mainview.jungle import NAMES

    x, y = at(d, phi)
    return {"kind": kind, "name": NAMES[kind], "ground": (960.0 + 374.0 * x, 626.0 + 256.0 * y), "world": (x, y), "d": d, "left": left, "conf": 0.9, "big": kind in ("red", "blue", "tyrant", "overlord")}


def an_aim(monkeypatch, enemies=(), minions=(), monsters=(), ready=None, camp=True, locked=False, left=None):
    """An aim on a picture with these about the hero, and the list of what it did to the glass."""
    aim, did = A.Aim.__new__(A.Aim), []
    aim.lock, aim.last, aim.hero, aim.monsters, aim.known, aim.me = threading.Lock(), (0.0, ""), HERO, [], None, None
    aim.names, aim.tracks, aim.screen = [], [], None
    aim.open = lambda: None
    aim._picture = lambda: FRAME
    aim.camp = lambda frame: camp
    aim.panel_open = lambda frame: False
    foes = []
    for d, phi, *what in enemies:
        x, y = at(d, phi)
        foes.append({"what": (what or ["hero"])[0], "d": d, "phi": phi, "world": (x, y), "ground": (960.0 + x, 626.0 + y), "box": (0, 0, 1, 1), "conf": 0.9, "mark": 0, "hidden": 0.0, "spot": (0, 0, 1, 1), "ways": [w.__dict__ for w in SI.solve(x, y)]})
    aim.view = lambda frame, posts=False, boxes=None, whole=False: {"me": {"ground": [960.0, 626.0], "box": (857, 500, 1063, 520)}, "enemies": [dict(f) for f in foes]}
    aim.ready = lambda frame, calib, hero: dict(ready or READY)
    monkeypatch.setattr(SI, "charges", lambda frame, centre: None if left is None else (left, 0.99))
    aim.fling = lambda skill, deg, calib, gesture=None: did.append(("cast", skill, round(deg))) or (time.monotonic(), [])
    aim.tap = lambda name, calib, hold=0.04: did.append(("tap", name)) or time.monotonic()
    aim.settle_mark = aim.settle_wave = aim.settle_strike = aim.settle_hunt = lambda pending: None
    aim.keep_unseen = lambda frame, where=A.WAVE_UNSEEN: did.append(("kept", where.name))

    def beasts(frame, v):
        did.append(("looked for monsters",))
        return sorted((dict(m) for m in monsters), key=lambda m: m["d"])

    aim.beasts = beasts
    aim.bodies = lambda frame: did.append(("looked for bodies",)) or [SimpleNamespace(x0=b[0], y0=b[1], x1=b[2], y1=b[3]) for b in (m.get("body") for m in monsters) if b]
    monkeypatch.setattr(SI, "minion_bars", lambda frame, bar_w, window=None: [(*at(d, phi), 0.0, 0.0, 1.0) for d, phi in minions])
    monkeypatch.setattr(SI, "minion_ground", lambda bar, bar_w: (bar[0], bar[1]))
    monkeypatch.setattr(SI.Ground, "to_world", lambda self, px, origin, fw=1920.0: (px[0], px[1]))
    monkeypatch.setattr(SI, "locked_digits", lambda frame: np.zeros((34, 195), np.float32) if locked else None)
    monkeypatch.setattr(SI, "locked_left", lambda frame: (0.5 if locked is True else locked) if locked else None)
    return aim, did


def glass(did: list) -> list:
    return [d for d in did if d[0] in ("cast", "tap")]


def ago(aim: A.Aim, **secs) -> None:
    """Each of these ("s2" for skill 2, "a" for the attack) was last pressed so many seconds ago."""
    now = time.monotonic()
    aim._cast_at = {k.removeprefix("s"): now - s for k, s in secs.items() if k != "a"}
    aim._swing_at = now - secs["a"] if "a" in secs else -1e9


NONE = {"2": False, "3": False, "ult": False}


# ---------------------------------------------------------------- an enemy beside the hero


@pytest.mark.parametrize("d", [0.05, 0.12, 0.2, 0.26])
def test_an_enemy_beside_the_hero_gets_the_skills_first(monkeypatch, d):
    aim, did = an_aim(monkeypatch, enemies=((d, 30.0),))
    got = aim.cast()
    assert got["ok"] and got["skill"] in ("2", "3") and glass(did)[0][0] == "cast"


def test_an_enemy_beside_the_hero_is_hit_with_the_attack_once_the_skills_are_spent(monkeypatch):
    aim, did = an_aim(monkeypatch, enemies=((0.2, 30.0),), ready=NONE)
    got = aim.cast()
    assert got["ok"] and got["skill"] == "a" and got["kind"] == "attack" and got["note"] == "普攻"
    assert glass(did) == [("tap", "hero")]


def test_there_is_no_distance_at_which_no_sword_reaches():
    for d in (0.02, 0.05, 0.1, 0.13, 0.18, 0.25, 0.3, 0.45, 0.6, 0.8, 1.0, 1.19):
        for phi in range(0, 360, 15):
            assert SI.solve(*at(d, phi)), (d, phi)


def test_a_skill_that_reaches_somebody_comes_before_the_attack(monkeypatch):
    aim, did = an_aim(monkeypatch, enemies=((0.2, 180.0), (0.9, 0.0)))
    got = aim.cast()
    assert got["skill"] in ("2", "3") and glass(did)[0][0] == "cast"


def test_with_the_skills_used_up_the_ult_comes_before_the_attack(monkeypatch):
    aim, did = an_aim(monkeypatch, enemies=((0.2, 180.0), (0.9, 0.0)), ready={"2": False, "3": False, "ult": True})
    assert aim.cast()["skill"] == "ult" and glass(did) == [("tap", "ult")]


def test_with_nothing_to_cast_the_near_one_is_hit_instead_of_waiting(monkeypatch):
    aim, did = an_aim(monkeypatch, enemies=((0.2, 180.0), (0.9, 0.0)), ready={"2": False, "3": False, "ult": False})
    assert aim.cast()["skill"] == "a" and glass(did) == [("tap", "hero")]


def test_presses_in_a_row_spend_the_store_then_the_ult_then_the_store_again(monkeypatch):
    """The number on the buttons is late (0.2 s after a cast, 0.45 s after the ult): what the hand did is counted along."""
    aim, did = an_aim(monkeypatch, enemies=((0.2, 0.0),), left=2)
    slept = []
    monkeypatch.setattr(A.time, "sleep", lambda s: slept.append(s))
    first, second = aim.cast()["skill"], aim.cast()["skill"]
    assert {first, second} == {"2", "3"} and aim._left_own[0] == 0
    ago(aim, s2=0.2, s3=0.1)
    assert aim.cast()["skill"] == "ult" and aim._left_own[0] == 2  # both spent, though the picture still says 2
    ago(aim, s2=0.8, s3=0.7, ult=0.35)
    assert {aim.cast()["skill"], aim.cast()["skill"]} == {"2", "3"}
    assert [d[0] for d in glass(did)] == ["cast", "cast", "tap", "cast", "cast"] and slept == []


def test_an_own_press_is_counted_only_until_the_number_follows(monkeypatch):
    aim, _ = an_aim(monkeypatch, enemies=((0.2, 0.0),), left=3)
    calib = A.DEFAULT_CALIB[HERO]
    assert aim.casts_left(FRAME, calib) == 3
    aim.pressed("2")
    assert aim.casts_left(FRAME, calib) == 2
    aim._left_own = (2, time.monotonic() - 0.01)
    assert aim.casts_left(FRAME, calib) == 3  # the game did not take it: the number is right


def test_between_two_casts_of_the_same_skill_the_near_one_is_hit(monkeypatch):
    aim, did = an_aim(monkeypatch, enemies=((0.2, 180.0), (0.9, 0.0)), ready={"2": False, "3": True, "ult": False})
    ago(aim, s3=0.3)
    assert aim.cast()["skill"] == "a"  # skill 3 is not taken again before 1.6 s
    ago(aim, s3=RO.SAME_S + 0.01)
    assert aim.cast()["skill"] == "3"
    assert [d[0] for d in glass(did)] == ["tap", "cast"]


def test_a_press_a_moment_too_early_is_held_and_then_looks_again(monkeypatch):
    aim, did = an_aim(monkeypatch, enemies=((1.05, 0.0),), left=2)
    ago(aim, s3=RO.SAME_S - 0.25)
    slept, pictures = [], []

    def sleep(secs):
        slept.append(secs)
        aim._cast_at = {k: t - secs for k, t in aim._cast_at.items()}

    monkeypatch.setattr(A.time, "sleep", sleep)
    aim._picture = lambda: pictures.append(1) or FRAME
    got = aim.cast()
    assert got["ok"] and got["skill"] == "3" and glass(did) == [("cast", "3", 0)]
    assert len(slept) == 1 and 0.2 < slept[0] < 0.26 and len(pictures) == 2 and got["ms"]["held"] == pytest.approx(250, abs=10)


def test_a_press_far_too_early_is_answered_at_once(monkeypatch):
    aim, did = an_aim(monkeypatch, enemies=((1.05, 0.0),), left=2)
    ago(aim, s3=0.2)
    monkeypatch.setattr(A.time, "sleep", lambda s: pytest.fail("held"))
    got = aim.cast()
    assert not got["ok"] and got["note"] == "冷却中" and "1.6" in got["why"] and glass(did) == []


def test_presses_while_one_is_held_do_not_queue_up(monkeypatch):
    aim, did = an_aim(monkeypatch, enemies=((1.05, 0.0),), left=2)
    aim._holding = True
    got = aim.cast()
    assert not got["ok"] and got["note"] == "连招中" and did == []


def test_a_held_press_is_dropped_when_the_picture_is_no_longer_the_camp(monkeypatch):
    aim, did = an_aim(monkeypatch, enemies=((1.05, 0.0),), left=2)
    ago(aim, s3=RO.SAME_S - 0.2)
    monkeypatch.setattr(A.time, "sleep", lambda s: setattr(aim, "camp", lambda frame: False))
    got = aim.cast()
    assert not got["ok"] and got["note"] == "只在训练营" and glass(did) == [] and aim._holding is False


@pytest.mark.parametrize("pull, dashed", [(210.0, True), (260.0, True), (150.0, True), (30.0, False), (120.0, False), (None, False)])
def test_skill_one_only_while_the_player_pulls_away_from_him(monkeypatch, pull, dashed):
    aim, did = an_aim(monkeypatch, enemies=((0.2, 30.0),), ready={"2": False, "3": False, "ult": False, "1": True}, left=0)
    monkeypatch.setattr(SI, "stick_dir", lambda frame: None if pull is None else (pull, 0.9))
    got = aim.cast()
    assert got["ok"] and glass(did) == ([("cast", "1", 30)] if dashed else [("tap", "hero")])
    if dashed:
        assert got["note"] == "技1 推开" and aim.cast()["ok"] is False  # and no blow after him while he flies


def test_skill_one_comes_after_every_sword_and_the_ult(monkeypatch):
    for left, ult, want in ((1, True, "cast"), (0, True, "tap")):
        aim, did = an_aim(monkeypatch, enemies=((0.2, 30.0),), ready={"2": True, "3": True, "ult": ult, "1": True}, left=left)
        monkeypatch.setattr(SI, "stick_dir", lambda frame: (210.0, 0.9))
        assert aim.cast()["skill"] != "1" and glass(did)[0][0] == want


def test_nobody_beyond_the_attacks_reach_is_walked_up_to(monkeypatch):
    # the hero walks to a target beyond his reach by himself: so the button is not pressed for one
    aim, did = an_aim(monkeypatch, enemies=((0.4, 0.0),), ready={"2": False, "3": False, "ult": False})
    got = aim.cast()
    assert not got["ok"] and got["note"] == "冷却中" and glass(did) == []


@pytest.mark.parametrize("asked", [{"what": "hero"}, {"first": (960.0, 600.0)}])
def test_the_bench_never_becomes_an_attack_or_a_dash(monkeypatch, asked):
    aim, did = an_aim(monkeypatch, enemies=((0.2, 30.0),), ready=NONE | {"1": True}, left=0)
    monkeypatch.setattr(SI, "stick_dir", lambda frame: (210.0, 0.9))
    got = aim.cast(**asked)
    assert not got["ok"] and got["note"] == "冷却中" and glass(did) == []


@pytest.mark.parametrize("skill", ["2", "3"])
def test_a_skill_asked_for_by_name_is_cast_as_asked(monkeypatch, skill):
    aim, did = an_aim(monkeypatch, enemies=((0.2, 30.0),), ready=NONE, left=0)
    ago(aim, s2=0.3, s3=0.3)
    assert aim.cast(skill=skill)["skill"] == skill and [d[:2] for d in glass(did)] == [("cast", skill)]


def test_a_dry_press_says_what_it_would_do_and_touches_nothing(monkeypatch):
    aim, did = an_aim(monkeypatch, enemies=((0.2, 30.0),), ready=NONE)
    got = aim.cast(dry=True)
    assert got["ok"] and got["dry"] and got["skill"] == "a" and glass(did) == []
    aim, did = an_aim(monkeypatch, enemies=((1.05, 0.0),), left=2)
    ago(aim, s3=RO.SAME_S - 0.2)
    got = aim.cast(dry=True)  # it does not wait either
    assert not got["ok"] and got["note"] == "连招中" and glass(did) == []


# ---------------------------------------------------------------- minions beside the hero


@pytest.mark.parametrize("button", [None, "farm"])
def test_a_minion_beside_the_hero_gets_a_skill_and_then_the_small_attack_button(monkeypatch, button):
    aim, did = an_aim(monkeypatch, minions=((0.15, 0.0),))
    assert aim.cast(skill=button)["skill"] in ("2", "3")
    aim, did = an_aim(monkeypatch, minions=((0.15, 0.0),), ready=NONE)
    got = aim.cast(skill=button)
    assert got["ok"] and got["note"] == "普攻 小兵" and glass(did) == [("tap", "wave")]


def test_a_wave_in_the_swords_reach_is_still_cast_at(monkeypatch):
    aim, did = an_aim(monkeypatch, minions=((0.15, 180.0), (0.7, 0.0), (0.72, 3.0)))
    assert aim.cast(skill="farm")["skill"] in ("2", "3") and glass(did)[0][0] == "cast"


def test_with_no_skill_ready_a_minion_near_enough_is_hit(monkeypatch):
    aim, did = an_aim(monkeypatch, minions=((0.15, 180.0), (0.7, 0.0)), ready={"2": False, "3": False, "ult": True})
    assert aim.cast(skill="farm")["note"] == "普攻 小兵" and glass(did) == [("tap", "wave")]


# ---------------------------------------------------------------- the jungle


@pytest.mark.parametrize("button", [None, "farm"])
def test_with_no_enemy_and_no_minion_the_press_goes_to_a_monster(monkeypatch, button):
    aim, did = an_aim(monkeypatch, monsters=(a_monster("blue", 0.7),))
    got = aim.cast(skill=button)
    assert got["ok"] and got["skill"] in ("2", "3") and "蓝buff" in got["note"] and got["beasts"] == 1
    assert [d[0] for d in glass(did)] == ["cast"]


def test_enemy_then_minion_then_monster(monkeypatch):
    everything = {"minions": ((0.7, 90.0),), "monsters": (a_monster("red", 0.7, 180.0),)}
    aim, did = an_aim(monkeypatch, enemies=((0.7, 0.0),), **everything)
    assert aim.cast()["what"] == "hero"
    aim, did = an_aim(monkeypatch, enemies=((2.0, 0.0),), **everything)  # an enemy out of reach is no target
    got = aim.cast()
    assert got["target"] == "小兵" and glass(did) == [("cast", got["skill"], round(got["bearing"]))]
    aim, did = an_aim(monkeypatch, enemies=((2.0, 0.0),), minions=((2.0, 90.0),), monsters=everything["monsters"])
    assert "红buff" in aim.cast()["note"]


def test_a_lone_minions_bar_on_a_monsters_body_is_the_monsters_own(monkeypatch):
    """A monster's bar with something across it is as long as a minion's: the press is one at the monster."""
    here = a_monster("red", 0.7, 90.0) | {"body": (-60.0, 0.5, 60.0, 90.0)}  # (px, about the bar at 0.0, 0.7 of the fake picture)
    aim, did = an_aim(monkeypatch, minions=((0.7, 90.0),), monsters=(here,))
    got = aim.cast()
    assert got["ok"] and "红buff" in got["note"] and got["target"] == "野怪"
    aside = here | {"body": (400.0, 0.5, 520.0, 90.0)}
    aim, did = an_aim(monkeypatch, minions=((0.7, 90.0),), monsters=(aside,))
    assert aim.cast()["target"] == "小兵"


def test_a_wave_of_three_is_not_held_against_the_monsters(monkeypatch):
    here = a_monster("red", 0.7, 90.0) | {"body": (-900.0, -900.0, 900.0, 900.0)}
    aim, did = an_aim(monkeypatch, minions=((0.7, 80.0), (0.7, 90.0), (0.7, 100.0)), monsters=(here,))
    assert aim.cast()["target"] == "小兵" and [d[0] for d in did] == ["cast"]


def test_one_picture_is_read_for_monsters_once():
    aim, reads = A.Aim.__new__(A.Aim), []

    class Detector:
        def find(self, frame):
            reads.append(1)
            return []

    aim._beast_det, aim._det_lock = Detector(), threading.Lock()
    v = {"me": {"ground": [960.0, 626.0], "box": (857, 500, 1063, 520)}, "enemies": []}
    pic = FRAME.copy()
    assert aim.bodies(pic) == aim.beasts(pic, v) == [] and len(reads) == 1
    aim.beasts(FRAME.copy(), v)
    assert len(reads) == 2


def test_a_bar_belongs_to_the_body_it_hangs_over():
    body = (900.0, 500.0, 1020.0, 640.0)
    assert SI.over_monster((900, 470, 980, 480, 0.5), body, 206.0)  # just above it, a little to the side
    assert SI.over_monster((930, 560, 1010, 570, 0.5), body, 206.0)  # across it: the body sees the hero's side of the camp
    assert not SI.over_monster((900, 700, 980, 710, 0.5), body, 206.0)  # at its feet: somebody nearer the camera
    assert not SI.over_monster((1180, 480, 1260, 490, 0.5), body, 206.0)


def test_a_monster_beside_the_hero_is_hit_with_the_attack_once_the_skills_are_spent(monkeypatch):
    aim, did = an_aim(monkeypatch, monsters=(a_monster("wolf", 0.15, left=0.6),), ready=NONE)
    got = aim.cast()
    assert got["note"] == "普攻 狼" and glass(did) == [("tap", "wave")]


def test_at_a_big_monster_blows_go_between_the_casts(monkeypatch):
    aim, did = an_aim(monkeypatch, monsters=(a_monster("tyrant", 0.32, left=0.9),), left=3)
    a, b = aim.cast()["skill"], aim.cast()["skill"]
    assert {a, b} == {"2", "3"}
    assert aim.cast()["skill"] == "a"  # one cast is left, and neither skill is taken again yet
    ago(aim, s2=RO.SAME_S + 0.1, s3=RO.SAME_S + 0.1, a=0.1)
    slept = []
    monkeypatch.setattr(A.time, "sleep", lambda s: slept.append(s) or setattr(aim, "_swing_at", aim._swing_at - s))
    assert aim.cast()["skill"] in ("2", "3")  # the blow lands first: a cast now would call it off
    assert len(slept) == 1 and 0.25 < slept[0] < 0.31
    assert [d[0] for d in glass(did)] == ["cast", "cast", "tap", "cast"]


def test_tapping_on_does_not_start_the_blow_anew(monkeypatch):
    aim, _ = an_aim(monkeypatch, monsters=(a_monster("tyrant", 0.2, left=0.9),), ready=NONE)
    aim.cast()
    first = aim._swing_at
    aim.cast()
    assert aim._swing_at == first
    aim._swing_at -= A.SWING_S
    aim.cast()
    assert aim._swing_at > first


def test_the_ult_is_never_spent_on_a_monster(monkeypatch):
    aim, did = an_aim(monkeypatch, monsters=(a_monster("blue", 0.8),), ready={"2": False, "3": False, "ult": True})
    got = aim.cast()
    assert not got["ok"] and got["note"] == "冷却中" and glass(did) == []


def test_the_one_being_fought_comes_before_a_sleeping_camp(monkeypatch):
    asleep = (a_monster("boar", 0.7, 0.0), a_monster("boar", 0.72, 4.0))  # two for one cast, but unhurt
    aim, did = an_aim(monkeypatch, monsters=(*asleep, a_monster("red", 0.8, 180.0, left=0.4)))
    assert "红buff" in aim.cast()["note"]


def test_the_one_beside_the_hero_comes_before_a_hurt_one_far_off(monkeypatch):
    aim, did = an_aim(monkeypatch, monsters=(a_monster("chicken", 0.4, 0.0, left=0.5), a_monster("tyrant", 1.1, 180.0, left=0.7)))
    assert "火鸡" in aim.cast()["note"]


def test_a_locked_one_beside_the_hero_is_the_one_being_fought_though_its_bar_is_covered(monkeypatch):
    aim, did = an_aim(monkeypatch, monsters=(a_monster("chicken", 0.4, 0.0), a_monster("tyrant", 1.1, 180.0, left=0.7)), locked=True)
    assert "火鸡" in aim.cast()["note"]


def test_a_boss_with_all_its_health_is_not_being_fought(monkeypatch):
    aim, did = an_aim(monkeypatch, monsters=(a_monster("tyrant", 1.0, 180.0, left=0.98), a_monster("boar", 0.7, 0.0), a_monster("boar", 0.72, 4.0)))
    assert aim.cast()["n"] == 2  # so the pair, two for one cast, comes first


def test_two_of_a_camp_are_taken_together(monkeypatch):
    aim, did = an_aim(monkeypatch, monsters=(a_monster("boar", 0.7, 0.0), a_monster("boar", 0.72, 4.0)))
    got = aim.cast()
    assert got["n"] == 2 and got["note"].endswith("野猪×2")


def test_one_hidden_under_the_heros_own_bar_is_hit_as_long_as_the_game_has_it_locked(monkeypatch):
    aim, did = an_aim(monkeypatch, monsters=(a_monster("parrot", 0.9),), locked=True)
    assert aim.cast()["skill"] == "a" and glass(did) == [("tap", "hero")]  # and the sleeping camp near by is left alone


@pytest.mark.parametrize("button", [None, "farm"])
def test_a_lock_left_on_a_monster_that_is_whole_again_is_no_reason_to_strike_the_air(monkeypatch, button):
    # the user, 2026-12-22: "its not casting anything its just showing普攻 然后原地挥拳" -- the game still had the red buff locked, 0.86 away
    aim, did = an_aim(monkeypatch, monsters=(a_monster("red", 0.86),), locked=1.0)
    got = aim.cast(skill=button)
    assert got["target"] == "野怪" and [d[0] for d in glass(did)] == ["cast"]
    aim, did = an_aim(monkeypatch, locked=1.0)  # and with nobody about, a press says so
    assert not aim.cast(skill=button)["ok"] and glass(did) == []


def test_after_a_blow_that_changed_nothing_the_locked_one_is_not_here(monkeypatch):
    aim, did = an_aim(monkeypatch, monsters=(a_monster("red", 0.86),), locked=True)
    assert aim.cast()["skill"] == "a"
    aim._vain = np.zeros((34, 195), np.float32)  # what `settle_strike` keeps when the figures stayed as they were
    aim._swing_at = -1e9
    assert aim.cast()["skill"] in ("2", "3")
    aim._vain = np.ones((34, 195), np.float32)  # they have changed since: he is losing health after all
    assert aim.cast()["skill"] == "a"


def test_a_locked_enemy_who_got_away_is_not_run_after(monkeypatch):
    # the game keeps him locked; the attack button would walk the hero up to him
    aim, did = an_aim(monkeypatch, enemies=((1.35, 0.0),), locked=True)
    got = aim.cast()
    assert not got["ok"] and got["note"] == "太远" and glass(did) == []


def test_nothing_anywhere_is_said_so(monkeypatch):
    aim, did = an_aim(monkeypatch)
    assert aim.cast()["note"] == "没认出敌人" and glass(did) == []
    got = aim.cast(skill="farm")
    assert got["note"] == "没有小兵" and "野怪" in got["why"]


@pytest.mark.parametrize("button", [None, "farm"])
def test_outside_the_camp_neither_the_attack_nor_the_hunt_is_there(monkeypatch, button):
    aim, did = an_aim(monkeypatch, enemies=((0.2, 0.0),), minions=((0.2, 90.0),), monsters=(a_monster("blue", 0.2),), camp=False, locked=True)
    assert not aim.cast(skill=button)["ok"] and did == []


# ---------------------------------------------------------------- the buttons' colour


def a_status(aim: A.Aim, monkeypatch) -> dict:
    aim.screen, aim._status_lock = None, threading.Lock()
    aim._shot = lambda: (time.monotonic(), FRAME)
    monkeypatch.setattr(SI, "stick_dir", lambda frame: None)
    return aim.status()


@pytest.mark.parametrize("who, auto, farm", [
    ({}, False, False),
    ({"enemies": ((0.05, 0.0),)}, True, False),  # on top of the hero
    ({"enemies": ((0.2, 0.0),)}, True, False),
    ({"minions": ((0.15, 0.0),)}, True, True),
    ({"monsters": (("blue", 0.8),)}, True, True),
    ({"monsters": (("blue", 1.6),)}, False, False),
    ({"monsters": (("wolf", 0.15),)}, True, True),
])
def test_the_buttons_say_whether_a_press_would_hit_anybody(monkeypatch, who, auto, farm):
    who = {k: tuple(a_monster(*m) for m in v) if k == "monsters" else v for k, v in who.items()}
    aim, _ = an_aim(monkeypatch, **who)
    got = a_status(aim, monkeypatch)
    assert (got["auto"], got["farm"]) == (auto, farm)


def test_the_colour_does_not_ask_for_monsters_at_every_look(monkeypatch):
    aim, did = an_aim(monkeypatch, monsters=(a_monster("blue", 0.8),))
    for _ in range(5):
        a_status(aim, monkeypatch)
    assert did.count(("looked for monsters",)) == 1


# ---------------------------------------------------------------- the bars


def a_bar(im: np.ndarray, x: int, y: int, w: int, left: float) -> None:
    """A hurt monster's bar in the px and the colours it has on the tablet: red, then black; three px of black;
    a grey line of six px, the whole width; and black all round."""
    cv2.rectangle(im, (x - 3, y - 2), (x + w + 2, y + 20), (12, 20, 15), -1)
    cv2.rectangle(im, (x, y), (x + round(w * left) - 1, y + 9), (72, 86, 224), -1)
    cv2.rectangle(im, (x, y + 13), (x + w - 1, y + 18), (131, 133, 144), -1)


GRASS = np.full((1200, 1920, 3), (60, 100, 65), np.uint8)


@pytest.mark.parametrize("left", [1.0, 0.4, 0.05])
@pytest.mark.parametrize("w, kind, drop", [(150, "camp", 80), (189, "buff", 99)])
def test_a_hurt_monsters_bar_says_where_it_stands_and_how_much_it_has_left(left, w, kind, drop):
    im = GRASS.copy()
    a_bar(im, 1000, 700, w, left)
    got = SI.monster_bars(im, 206.0)
    assert len(got) == 1 and got[0][5] == kind and abs(got[0][4] - left) < 0.03
    x, y = SI.monster_ground(got[0], 206.0)
    assert abs(x - (1000 + w / 2)) <= 3 and abs(y - (700 + drop)) <= 3


def test_the_birds_bar_hangs_lower_over_it():
    im = GRASS.copy()
    a_bar(im, 1000, 700, 150, 0.5)
    bar = SI.monster_bars(im, 206.0)[0]
    assert SI.monster_ground(bar, 206.0)[1] - SI.monster_ground(bar, 206.0, "parrot")[1] == pytest.approx(33.0, abs=0.5)


def test_a_monsters_bar_is_no_minions():
    im = GRASS.copy()
    a_bar(im, 1000, 700, 150, 0.5)
    a_bar(im, 400, 300, 189, 0.4)
    assert SI.minion_bars(im, 206.0) == []


@pytest.mark.parametrize("d, after, hit, gone", [(0.9, None, True, 1), (0.3, None, False, 0), (0.9, 0.4, False, 0), (0.9, 0.2, True, 0)])
def test_a_monster_whose_bar_is_gone_was_killed_unless_the_heros_own_bar_may_cover_it(monkeypatch, d, after, hit, gone):
    aim = A.Aim.__new__(A.Aim)
    aim._picture = lambda: FRAME
    monkeypatch.setattr(A, "WAVE_LOG", A.Path("/dev/null"))
    monkeypatch.setattr(SI, "monster_bars", lambda frame, bar_w, window=None: [] if after is None else [(1000.0, 520.0, 1150.0, 540.0, after, "camp")])
    monkeypatch.setattr(SI, "boss_bars", lambda frame, bar_w, window=None: [])
    beast = {"kind": "boar", "hit": "purple", "d": d, "left": 0.4, "ground": (1075.0, 600.0)}
    got = aim.settle_hunt({"t": 0.0, "up": time.monotonic() - 9.0, "skill": "3", "deg": 10.0, "bar_w": 206.0, "before": None, "aimed": [beast]})
    assert (got["hit"], got["gone"]) == (hit, gone)


def figures(im: np.ndarray, x: int, y: int, w: int, text: str) -> None:
    """The health in white figures on dark, over a monster's bar whose red begins at (x, y)."""
    cv2.rectangle(im, (x + w // 2 - 45, y - 28), (x + w // 2 + 45, y - 3), (25, 35, 28), -1)
    cv2.putText(im, text, (x + w // 2 - 34, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


@pytest.mark.parametrize("line", ["patience gone", "under the hero's own bar"])
@pytest.mark.parametrize("w, kind", [(150, "camp"), (189, "buff")])
def test_a_monsters_bar_is_found_without_its_grey_line_by_its_length_and_its_figures(line, w, kind):
    # the line is the monster's patience: dark red when it goes home; and the player's own bar often lies over it
    im = GRASS.copy()
    a_bar(im, 1000, 700, w, 0.6)
    figures(im, 1000, 700, w, "5016")
    if line == "patience gone":
        cv2.rectangle(im, (1000, 713), (1000 + w - 1, 718), (28, 25, 120), -1)
    else:
        cv2.rectangle(im, (980, 712), (1186, 728), (50, 200, 90), -1)
    got = SI.monster_bars(im, 206.0)
    assert [(round(b[0]), b[5]) for b in got] == [(1000, kind)] and abs(got[0][4] - 0.6) < 0.03
    assert SI.minion_bars(im, 206.0) == []


def a_minion(im: np.ndarray, x: int, y: int, w: int, left: float) -> None:
    """A lane minion's bar with the tick it has 5 px from its left end."""
    cv2.rectangle(im, (x, y), (x + w - 1, y + 7), (12, 14, 12), -1)
    cv2.rectangle(im, (x, y), (x + round(w * left) - 1, y + 7), (88, 80, 182), -1)
    cv2.rectangle(im, (x + 5, y), (x + 6, y + 7), (38, 32, 108), -1)


def test_a_minions_bar_with_a_tick_is_one_bar_from_its_very_beginning():
    im = GRASS.copy()
    a_minion(im, 500, 400, 75, 0.6)
    a_minion(im, 800, 400, 99, 0.7)
    got = sorted(SI.minion_bars(im, 206.0))
    assert [(round(b[0]), round(b[2] - b[0])) for b in got] == [(500, 75), (800, 99)]
    assert [round(b[4], 1) for b in got] == [0.6, 0.7]


def test_a_minion_before_something_dark_is_no_monster():
    # the dark disc of a hero's level right behind a minion's bar makes the two as long as a monster's
    im = GRASS.copy()
    a_minion(im, 500, 400, 75, 0.6)
    cv2.circle(im, (610, 405), 36, (20, 16, 14), -1)
    assert SI.monster_bars(im, 206.0) == [] and [round(b[0]) for b in SI.minion_bars(im, 206.0)] == [500]


def test_a_minions_bar_over_anothers_is_not_taken_for_one_long_bar():
    im = GRASS.copy()
    a_minion(im, 500, 400, 75, 0.9)
    a_minion(im, 540, 400, 75, 0.5)
    got = [b[0] for b in SI.minion_bars(im, 206.0)]  # the one under it, with no black end to be seen, may be left out: it stands right beside
    assert any(abs(x - 540) <= 8 for x in got) and SI.monster_bars(im, 206.0) == []


def test_a_towers_bar_cut_short_by_a_button_is_no_monster():
    im = GRASS.copy()
    cv2.rectangle(im, (1000, 700), (1149, 709), (72, 86, 224), -1)
    cv2.rectangle(im, (997, 697), (1152, 699), (12, 20, 15), -1)
    assert SI.monster_bars(im, 206.0) == []


def test_the_river_bosses_bar_is_found_hurt_or_not_and_is_neither_a_monsters_nor_a_minions():
    im = GRASS.copy()
    for x, left in ((300, 1.0), (1100, 0.45)):
        cv2.rectangle(im, (x - 4, 496), (x + 305, 526), (190, 160, 150), -1)  # the light frame
        cv2.rectangle(im, (x, 500), (x + 301, 522), (12, 14, 12), -1)
        cv2.rectangle(im, (x, 501), (x + round(302 * left) - 1, 517), (78, 88, 214), -1)
    got = sorted(SI.boss_bars(im, 206.0))
    assert [round(b[4], 2) for b in got] == [1.0, 0.45] and abs(SI.boss_ground(got[0], 206.0)[0] - 451) <= 2
    assert SI.monster_bars(im, 206.0) == [] and SI.minion_bars(im, 206.0) == []


def test_figures_that_change_are_told_from_figures_that_do_not():
    def shown(text: str) -> np.ndarray:
        im = np.zeros((1200, 1920, 3), np.uint8)
        cv2.rectangle(im, (990, 10), (1270, 38), (50, 50, 190), -1)
        cv2.putText(im, text, (1035, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        return SI.locked_digits(im)

    assert SI.same_figures(shown("12368/15000"), shown("12368/15000"))
    assert not SI.same_figures(shown("12368/15000"), shown("11497/15000"))
    assert SI.locked_digits(np.zeros((1200, 1920, 3), np.uint8)) is None


@pytest.mark.parametrize("left", [0.23, 0.49, 0.72, 1.0])
def test_how_much_health_the_locked_one_has_left(left):
    im = np.full((1200, 1920, 3), 70, np.uint8)
    cv2.rectangle(im, (988, 11), (988 + round(287 * left), 37), (50, 50, 160), -1)
    cv2.putText(im, "10850/15000", (1040, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.circle(im, (1297, 34), 32, (40, 40, 200), -1)
    assert SI.locked_left(im) == pytest.approx(left, abs=0.02)
    assert SI.locked_left(np.zeros((1200, 1920, 3), np.uint8)) is None
