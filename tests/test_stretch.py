"""A press with the enemy a little beyond the swords' far end: the user's rule of 2026-12-21 (`aim.STRETCH`)."""

import math
import time
from types import SimpleNamespace

import numpy as np

from hok.live import aim as A
from hok.live import sight as SI

FAR = SI.PASS["3"][-1][0]
CALIB = {"device": (2800, 1752), "buttons": {"2": (2140, 1320), "3": (2333, 1128), "ult": (2596, 1095)}}
FRAME = np.zeros((1200, 1920, 3), np.uint8)


def enemy(d: float, phi: float = -90.0, what: str = "hero") -> dict:
    x, y = d * math.cos(math.radians(phi)), d * math.sin(math.radians(phi))
    return {"what": what, "d": d, "phi": phi, "world": (x, y), "ground": (960.0 + 374.0 * x, 626.0 + 256.0 * y), "hidden": 0.0, "mark": 0, "box": (0, 0, 10, 10), "spot": (0, 0, 10, 10)}


def a_shooter(enemies: list[dict], ready: dict | None = None) -> tuple[A.Aim, list]:
    aim = A.Aim.__new__(A.Aim)
    did: list = []
    aim.look = lambda frame, posts=True, ms=None, at=None: {"me": {"ground": [960.0, 626.0], "box": (857, 537, 1063, 557)}, "enemies": sorted(enemies, key=lambda e: e["d"])}
    aim.ready = lambda frame, calib, hero: dict(ready or {"2": True, "3": True, "ult": True})

    def fling(skill, deg, calib, gesture=None):
        did.append(("cast", skill, round(deg, 1)))
        return time.monotonic(), []

    aim.fling = fling
    aim.tap = lambda name, calib, hold=0.04: did.append(("tap", name)) or time.monotonic()
    aim.settle_mark = lambda pending: did.append(("judge", pending["kind"], pending["stale"]))
    return aim, did


def press(aim: A.Aim, **kw) -> dict:
    got = aim.aimed(FRAME, "干将莫邪", CALIB, camp=True, **kw)
    if getattr(aim, "_settling", None) is not None:
        aim._settling.join(2.0)
    return got


def test_an_enemy_a_little_beyond_the_far_end_is_shot_at_straight_with_the_long_skill():
    aim, did = a_shooter([enemy(FAR + 0.05, -60.0)])
    got = press(aim)
    assert got["ok"] and got["skill"] == "3" and got["kind"] == "far" and got["note"] == "技3 远射" and got["bearing"] == -60.0
    assert did[0] == ("cast", "3", -60.0)


def test_such_a_shot_is_not_judged_as_an_aim():
    aim, did = a_shooter([enemy(FAR + 0.05)])
    assert press(aim)["stale"] is True and ("judge", "far", True) in did


def test_the_far_end_plus_the_stretch_is_the_last_place_shot_at():
    aim, did = a_shooter([enemy(FAR + A.STRETCH)])
    assert press(aim)["ok"] and did[0][:2] == ("cast", "3")
    aim, did = a_shooter([enemy(FAR + A.STRETCH + 0.01)])
    got = press(aim)
    assert not got["ok"] and got["note"] == "太远" and did == []


def test_an_enemy_within_reach_is_shot_as_before():
    aim, did = a_shooter([enemy(FAR - 0.02)])
    got = press(aim)
    assert got["ok"] and got["kind"] in ("cross", "arc") and got["stale"] is False


def test_one_within_reach_comes_before_one_beyond_it():
    aim, did = a_shooter([enemy(FAR + 0.03, -60.0), enemy(0.7, -120.0, "post")])
    got = press(aim)
    assert got["ok"] and got["kind"] != "far" and got["d"] == 0.7


def test_beyond_the_end_a_hero_comes_before_a_post():
    aim, did = a_shooter([enemy(FAR + 0.02, -120.0, "post"), enemy(FAR + 0.07, -60.0)])
    assert press(aim)["bearing"] == -60.0


def test_with_the_long_skill_not_ready_nothing_is_cast_and_the_short_ones_charge_is_kept():
    aim, did = a_shooter([enemy(FAR + 0.05)], ready={"2": True, "3": False, "ult": True})
    got = press(aim)
    assert not got["ok"] and got["note"] == "冷却中" and did == []


def test_a_press_that_names_the_short_skill_is_not_stretched():
    aim, did = a_shooter([enemy(FAR + 0.05)])
    got = press(aim, skill="2")
    assert not got["ok"] and got["note"] == "太远" and did == []


def test_the_ult_is_not_spent_on_one_beyond_the_end():
    aim, did = a_shooter([enemy(FAR + 0.05)], ready={"2": False, "3": False, "ult": True})
    got = press(aim)
    assert not got["ok"] and got["note"] == "冷却中" and did == []


def test_no_enemy_is_too_near():
    for d in (0.03, 0.1, 0.15, 0.25):
        aim, did = a_shooter([enemy(d)])
        got = press(aim)
        assert got["ok"] and got["skill"] in ("2", "3") and did[0][0] == "cast"


def test_a_dry_press_says_the_long_shot_and_touches_nothing():
    aim, did = a_shooter([enemy(FAR + 0.05)])
    got = press(aim, dry=True)
    assert got["ok"] and got["dry"] and got["kind"] == "far" and did == []


# ---------------------------------------------------------------- the wave button


def a_farmer(monkeypatch, minions: list[tuple[float, float]]) -> tuple[A.Aim, list]:
    """An aim whose picture holds enemy minions at these places (reaches from the hero)."""
    aim, did = a_shooter([])
    aim.look = lambda frame, posts=True, ms=None, at=None: {"me": {"ground": [960.0, 626.0], "box": (857, 500, 1063, 520)}, "enemies": []}
    aim.keep_unseen = lambda frame, where=A.WAVE_UNSEEN: did.append(("kept", where.name))
    aim.settle_wave = lambda pending: did.append(("judge", len(pending["aimed"])))
    monkeypatch.setattr(SI, "reach_window", lambda origin, shape, pad=0.0: None)
    monkeypatch.setattr(SI, "minion_bars", lambda frame, bar_w, window=None: [(x, y, 0.0, 0.0, 1.0) for x, y in minions])
    monkeypatch.setattr(SI, "minion_ground", lambda bar, bar_w: (bar[0], bar[1]))
    monkeypatch.setattr(SI, "GROUND", SimpleNamespace(alpha=SI.GROUND.alpha, to_world=lambda ground, origin, fw: (ground[0], ground[1])))
    return aim, did


def at(d: float, phi: float) -> tuple[float, float]:
    return d * math.cos(math.radians(phi)), d * math.sin(math.radians(phi))


def test_a_wave_a_little_beyond_the_far_end_is_shot_at_with_the_long_skill(monkeypatch):
    aim, did = a_farmer(monkeypatch, [at(FAR + 0.05, -30.0), at(FAR + 0.06, -31.0)])
    got = aim.farm(FRAME, "干将莫邪", CALIB)
    assert got["ok"] and got["skill"] == "3" and got["n"] == 2 and abs(got["bearing"] - -30.5) <= 3.0
    assert did[0][:2] == ("cast", "3")


def test_a_wave_beyond_the_stretch_is_out_of_reach_as_before(monkeypatch):
    aim, did = a_farmer(monkeypatch, [at(FAR + A.STRETCH + 0.02, -30.0)])
    got = aim.farm(FRAME, "干将莫邪", CALIB)
    assert not got["ok"] and got["note"] == "够不着" and did == []


def test_a_wave_within_reach_is_aimed_where_it_stands(monkeypatch):
    aim, did = a_farmer(monkeypatch, [at(1.0, -30.0)])
    assert aim.farm(FRAME, "干将莫邪", CALIB)["ok"]
    assert A.stretched(*at(1.0, -30.0)) == at(1.0, -30.0)


def test_a_place_beyond_the_end_is_pulled_in_along_its_own_bearing():
    x, y = A.stretched(*at(FAR + 0.08, 140.0))
    assert abs(math.hypot(x, y) - FAR) < 0.002 and abs(math.degrees(math.atan2(y, x)) - 140.0) < 1e-6
    assert A.stretched(*at(FAR + A.STRETCH + 0.01, 140.0)) == at(FAR + A.STRETCH + 0.01, 140.0)


def test_the_wave_press_says_what_the_cross_takes_and_what_the_sides_do(monkeypatch):
    clump = [at(1.08, -30.0), at(1.10, -28.0)]
    loner = at(0.70, -28.0 - SI.pass_deg("3", 0.70))  # on the purple sword's way for a finger at -28
    aim, did = a_farmer(monkeypatch, clump + [loner])
    got = aim.farm(FRAME, "干将莫邪", CALIB)
    assert got["ok"] and got["skill"] == "3" and (got["both"], got["n"], got["swords"]) == (2, 3, 5)
    assert got["note"] == "技3 叉2带1"
    assert did[0][:2] == ("cast", "3") and did[-1] == ("judge", 3)


def test_the_wave_press_without_a_cross_says_how_many_it_clears(monkeypatch):
    aim, did = a_farmer(monkeypatch, [at(0.85, -30.0)])
    got = aim.farm(FRAME, "干将莫邪", CALIB)
    assert got["ok"] and got["both"] == 0 and got["note"] == f"技{got['skill']} 清1兵"


def test_the_wave_press_casts_at_the_clump_when_the_loner_is_worth_as_much(monkeypatch):
    aim, did = a_farmer(monkeypatch, [at(0.72, 19.0), at(0.74, 22.0), at(1.12, 0.0)])
    got = aim.farm(FRAME, "干将莫邪", CALIB)
    assert got["ok"] and got["skill"] == "2" and got["note"] == "技2 叉2" and did[0][:2] == ("cast", "2")
