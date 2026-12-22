"""Every way to a cast is for the training camp, and the Kill button with no enemy to hit clears the wave."""

import math
import threading

import numpy as np
import pytest

from hok.live import aim as A
from hok.live import sight as SI

FRAME = np.zeros((1200, 1920, 3), np.uint8)
HERO = "干将莫邪"


def at(d: float, phi: float) -> tuple[float, float]:
    return d * math.cos(math.radians(phi)), d * math.sin(math.radians(phi))


def an_aim(monkeypatch, camp: bool = True, enemies: tuple = (), minions: tuple = (), ready: dict | None = None):
    """An aim on a picture that is (or is not) the camp, with enemies and minions at these places (distance, bearing)."""
    aim = A.Aim.__new__(A.Aim)
    did: list = []
    aim.lock, aim.last, aim.hero, aim.monsters, aim.known, aim.me = threading.Lock(), (0.0, ""), HERO, [], None, None
    aim.names, aim.tracks, aim.screen = [], [], None
    aim.open = lambda: None
    aim._picture = lambda: FRAME
    aim.camp = lambda frame: camp
    foes = []
    for d, phi in enemies:
        x, y = at(d, phi)
        foes.append({"what": "hero", "d": d, "phi": phi, "world": (x, y), "ground": (960.0 + x, 626.0 + y), "box": (0, 0, 1, 1), "conf": 0.9, "mark": 0, "hidden": 0.0, "spot": (0, 0, 1, 1),
                     "ways": [w.__dict__ for w in SI.solve(x, y)]})
    aim.view = lambda frame, posts=False, boxes=None, whole=False: did.append(("read",)) or {"me": {"ground": [960.0, 626.0], "box": (857, 500, 1063, 520)}, "enemies": [dict(f) for f in foes]}
    aim.ready = lambda frame, calib, hero: dict(ready or {"2": True, "3": True, "ult": True})
    aim.fling = lambda skill, deg, calib, gesture=None: did.append(("cast", skill, round(deg))) or (0.0, [])
    aim.tap = lambda name, calib, hold=0.04: did.append(("tap", name)) or 0.0
    aim.drag = lambda *a, **k: did.append(("drag",))
    aim.settle_mark = lambda pending: None
    aim.settle_wave = lambda pending: None
    aim.keep_unseen = lambda frame, where=A.WAVE_UNSEEN: did.append(("kept", where.name))
    aim.see = lambda frame=None: (HERO, (0.5, 0.5), [("韩信", 0.55, 0.5)])  # the minimap has an enemy close by: the old aim would shoot
    monkeypatch.setattr(SI, "minion_bars", lambda frame, bar_w, window=None: [(*at(d, phi), 0.0, 0.0, 1.0) for d, phi in minions])
    monkeypatch.setattr(SI, "minion_ground", lambda bar, bar_w: (bar[0], bar[1]))
    monkeypatch.setattr(SI.Ground, "to_world", lambda self, px, origin, fw=1920.0: (px[0], px[1]))
    return aim, did


def touched(did: list) -> list:
    return [d for d in did if d[0] in ("cast", "tap", "drag")]


# ---------------------------------------------------------------- the camp and nowhere else


@pytest.mark.parametrize("asked", [None, "2", "3", "farm", "counter"])
@pytest.mark.parametrize("dry", [False, True])
def test_no_button_casts_anything_outside_the_training_camp(monkeypatch, asked, dry):
    # an enemy and a wave both in reach, every skill ready: in the camp each of these presses would cast
    aim, did = an_aim(monkeypatch, camp=False, enemies=((1.0, 0.0),), minions=((0.7, 40.0), (0.72, 42.0)))
    got = aim.cast(skill=asked, dry=dry)
    assert not got["ok"] and got["note"] == "只在训练营"
    assert touched(did) == []


def test_a_tap_on_the_glass_casts_nothing_outside_the_training_camp(monkeypatch):
    aim, did = an_aim(monkeypatch, camp=False, enemies=((1.0, 0.0),))
    aim.known, aim.me = (HERO, (0.5, 0.5), [("韩信", 0.55, 0.5)]), (0.5, 0.5)
    got = aim.cast_toward(1700.0, 900.0)
    assert not got["ok"] and got["note"] == "只在训练营" and touched(did) == []


def test_a_miss_is_not_fired_again_outside_the_training_camp(monkeypatch):
    aim, did = an_aim(monkeypatch, camp=False, enemies=((1.0, 0.0),))
    got = aim.cast(skill="3", retry=0)  # how `settle` asks for the second shot
    assert not got["ok"] and touched(did) == []


def test_the_buttons_have_no_colour_outside_the_training_camp(monkeypatch):
    aim, _ = an_aim(monkeypatch, camp=False, enemies=((1.0, 0.0),), minions=((0.7, 40.0),))
    aim.screen, aim._shot = None, lambda: (0.0, FRAME)
    got = aim.status()
    assert not any(got[k] for k in ("camp", "auto", "farm", "counter", "cross"))


# ---------------------------------------------------------------- Kill with nobody to hit


def test_kill_with_no_enemy_in_the_picture_clears_the_wave(monkeypatch):
    aim, did = an_aim(monkeypatch, minions=((1.08, 0.0), (1.10, 2.0)))
    got = aim.cast()
    assert got["ok"] and got["kind"] == "wave" and got["note"] == "技3 叉2"
    assert [d[:2] for d in touched(did)] == [("cast", "3")]
    assert did.count(("read",)) == 1  # one picture, read once for both


def test_kill_with_the_enemy_out_of_reach_clears_the_wave(monkeypatch):
    aim, did = an_aim(monkeypatch, enemies=((1.9, -96.0),), minions=((0.72, 20.0),))
    got = aim.cast()
    assert got["ok"] and got["kind"] == "wave" and len(touched(did)) == 1


def test_an_enemy_in_reach_comes_before_any_wave(monkeypatch):
    aim, did = an_aim(monkeypatch, enemies=((1.08, 90.0),), minions=((1.08, -90.0), (1.10, -88.0), (1.06, -92.0)))
    got = aim.cast()
    assert got["ok"] and got["kind"] == "cross" and got["d"] == 1.08
    assert touched(did) == [("cast", "3", 90)]


def test_an_enemy_in_reach_with_the_skills_cooling_is_waited_for(monkeypatch):
    # he is the target: the press says so, and no other skill is spent on the wave meanwhile
    aim, did = an_aim(monkeypatch, enemies=((1.08, 90.0),), minions=((0.72, 20.0),), ready={"2": True, "3": False, "ult": False})
    got = aim.cast()
    assert not got["ok"] and touched(did) == []


def test_kill_with_nobody_at_all_says_what_it_always_said(monkeypatch):
    aim, did = an_aim(monkeypatch)
    got = aim.cast()
    assert not got["ok"] and got["note"] == "没认出敌人" and touched(did) == []
    kept = [d for d in did if d[0] == "kept"]
    assert kept == [("kept", "kill_none")]  # its picture is kept, to see whether he was in it -- and not among those of the wave button
    aim, did = an_aim(monkeypatch)
    aim.cast(dry=True)
    assert not [d for d in did if d[0] == "kept"]  # asking what a press would do keeps nothing
    aim, did = an_aim(monkeypatch, enemies=((1.9, -96.0),), minions=((1.7, 20.0),))
    assert aim.cast()["note"] == "太远" and touched(did) == []


def test_the_ult_is_not_spent_on_a_wave_by_kill_either(monkeypatch):
    aim, did = an_aim(monkeypatch, minions=((0.72, 20.0),), ready={"2": False, "3": False, "ult": True})
    got = aim.cast()
    assert not got["ok"] and got["note"] == "冷却中" and touched(did) == []


@pytest.mark.parametrize("ask", [{"skill": "3"}, {"skill": "2"}, {"what": "hero"}, {"what": "post"}, {"first": (900.0, 600.0)}])
def test_only_the_kill_button_turns_to_the_wave(monkeypatch, ask):
    aim, did = an_aim(monkeypatch, minions=((1.08, 0.0), (1.10, 2.0)))
    got = aim.cast(**ask)  # the bench, a skill asked for by name, an enemy pointed at: these are about him
    assert not got["ok"] and got["note"] == "没认出敌人" and touched(did) == []


def test_kill_is_lit_when_only_a_wave_is_in_reach(monkeypatch):
    aim, _ = an_aim(monkeypatch, minions=((1.08, 0.0), (1.10, 2.0)))
    aim.screen, aim._shot = None, lambda: (0.0, FRAME)
    got = aim.status()
    assert got["camp"] and got["auto"] and got["farm"] and got["farm_gold"] and got["cross"] == ""


# ---------------------------------------------------------------- an enemy whose body is below the screen


def test_an_enemy_whose_body_is_off_the_picture_does_not_break_the_press():
    # his bar on the bottom edge (a real picture's numbers): every press failed while he stood there
    box = (1590.0, 1154.0, 1795.0, 1200.0)
    spot = SI.mark_at(box, (857.0, 500.0, 1063.0, 520.0))
    assert spot[1] >= 1200  # the place his mark would show lies under the picture
    assert SI.purple(FRAME, spot) == 0
    marks = SI.Marks(spot)
    marks.learn(FRAME)
    marks.learn(FRAME)
    assert marks.see(FRAME) == (0, 0)
    assert SI.purple(FRAME, (-80, -60, -10, -5)) == 0  # and off the other corner nothing is cut from the far side


# ---------------------------------------------------------------- the camp with its own panel open


def test_the_camp_is_known_with_its_panel_over_the_wrench(monkeypatch):
    rng = np.random.default_rng(7)
    screen = np.full((1200, 1920, 3), 60, np.uint8)
    for x0, y0, x1, y1 in A.PANEL_HEADS:
        screen[y0:y1, x0:x1] = rng.integers(0, 255, (y1 - y0, x1 - x0, 1), np.uint8)
    aim = A.Aim.__new__(A.Aim)
    aim._camp_ref = rng.integers(0, 255, (60, 60, 3), np.uint8)  # a wrench that is not on this picture
    aim._panel_ref = np.asarray(screen[:330, :800, 0])
    assert aim.camp(screen)
    assert aim.camp(np.kron(screen[::2, ::2], np.ones((1, 1, 1), np.uint8))) in (True, False)  # another size is read, not refused with an error
    for x0, y0, x1, y1 in A.PANEL_HEADS:  # one heading missing: something else that happens to look alike
        other = screen.copy()
        other[y0:y1, x0:x1] = 60
        assert not aim.camp(other)
    aim._panel_ref = False  # no picture of the panel kept on this machine: the wrench alone decides
    assert not aim.camp(screen)


def test_the_touchscreen_is_written_to_only_in_the_training_camp(monkeypatch):
    # not even the frame that is no touch (`finger.no_touch`), which a press sends ahead of itself
    class Screen:
        def __init__(self, did):
            self.did = did

        def nudge(self, after=0.0):
            self.did.append(("nudge", after))

    for camp in (False, True):
        aim, did = an_aim(monkeypatch, camp=camp, enemies=((1.0, 0.0),))
        aim.screen = Screen(did)
        aim.cast(dry=True)
        assert ("nudge", 0.0) not in did
        aim.last = (0.0, "")
        aim.cast()
        assert (("nudge", 0.0) in did) is camp
        if camp:  # ahead of the touch, while the picture is being read
            assert did.index(("nudge", 0.0)) < min(i for i, d in enumerate(did) if d[0] == "cast")


@pytest.mark.parametrize("there, lost", [(("friendly",), True), (("friendly", "enemy"), None), ((), None)])
def test_a_cast_at_an_enemy_who_went_out_of_sight_is_neither_hit_nor_miss(monkeypatch, tmp_path, there, lost):
    # 2026-12-22: the puppet stood 1.14 reaches off, a little further than the hero sees, and was gone from the
    # picture 0.3 s after the release; the swords met where she had stood and there was no mark to be read
    import itertools
    import json

    class Screen:
        n = itertools.count(1)

        def frame(self):
            return (next(self.n), FRAME)

    aim = A.Aim.__new__(A.Aim)
    aim.screen, aim.detect = Screen(), lambda frame: [(side, 0, 0, 1, 1, 0.9) for side in there]
    monkeypatch.setattr(A, "WATCH_S", 0.25)
    monkeypatch.setattr(A, "LEARN_S", 0.05)
    monkeypatch.setattr(A, "_log_path", lambda hero: tmp_path / "log.json")
    monkeypatch.setattr(A, "BENCH", tmp_path)
    p = {"spot": (900, 300, 960, 360), "learn": [FRAME], "up": A.time.monotonic(), "what": "hero", "box": (800, 200, 1000, 215), "stale": False, "kind": "cross", "skill": "3", "hero": HERO,
         "dx": 0.0, "dy": -350.0, "deg": -88.0, "off": 0.0, "d": 1.143, "phi": -88.0, "hidden": 0.0}
    got = aim.settle_mark(p)
    assert got["hit"] is False and got.get("lost") is lost
    assert json.loads((tmp_path / "log.json").read_text(encoding="utf-8"))[-1].get("lost") is lost


def test_with_the_hero_nowhere_in_the_picture_nothing_is_cast_by_the_old_aim(monkeypatch):
    # the older aim works from the minimap and the bars alone, by numbers never measured with these swords; a press
    # in the camp went out that way whenever a burst covered the hero's bar (2026-12-21, 23:58:26)
    aim, did = an_aim(monkeypatch, enemies=((1.0, 0.0),))
    aim.view = lambda frame, posts=False, boxes=None, whole=False: {"me": None, "enemies": []}
    aim.on_screen = lambda *a, **k: did.append(("old aim",)) or []
    for asked in (None, "2", "3", "farm"):
        aim.last = (0.0, "")
        got = aim.cast(skill=asked)
        assert not got["ok"] and got["note"] == "没认出自己"
    assert touched(did) == [] and ("old aim",) not in did
