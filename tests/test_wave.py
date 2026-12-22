"""The wave button's reckoning: who is in the wave, how many swords each still takes, what is already on its way, and the
cast after which the fewest more are needed ("用越少技能清空越好", the user, 2026-12-22)."""

import itertools
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest
from test_hunt import FRAME, a_monster, ago, an_aim, glass

from hok.live import aim as A
from hok.live import sight as SI
from hok.live import wave as W

BAR_W = 206.0


def at(d: float, phi: float) -> tuple[float, float]:
    return d * math.cos(math.radians(phi)), d * math.sin(math.radians(phi))


def body(x: float, y: float, what: str = "melee") -> SimpleNamespace:
    return SimpleNamespace(ground=(x, y), what=what, x0=x - 20.0, y0=y - 55.0, x1=x + 20.0, y1=y + 4.0)


def bar_over(x: float, y: float, left: float, w: float = 75.0) -> tuple:
    """The health bar of a minion that stands at (x, y)."""
    low = y - 0.19 * BAR_W
    return (x - w / 2, low - 8.0, x + w / 2, low, left)


# ---------------------------------------------------------------- who is there


def test_a_minion_with_no_bar_has_all_its_health():
    got = W.muster([body(900, 500), body(960, 520, "cart")], [], BAR_W)
    assert [(m.kind, m.left) for m in got] == [("melee", 1.0), ("cart", 1.0)]


def test_a_bar_says_how_much_is_left_of_the_body_under_it():
    got = W.muster([body(900, 500), body(980, 500, "ranged")], [bar_over(983, 497, 0.4)], BAR_W)
    assert [(m.kind, m.left) for m in got] == [("melee", 1.0), ("ranged", 0.4)] and len(got) == 2


def test_in_a_clump_each_bar_goes_to_its_own_body():
    places = [(900, 500), (928, 512), (955, 498)]
    got = W.muster([body(*p) for p in places], [bar_over(x + 2, y + 1, left) for (x, y), left in zip(places, (0.3, 0.6, 0.9))], BAR_W)
    assert [m.left for m in got] == [0.3, 0.6, 0.9]


def test_a_bar_with_nobody_seen_under_it_is_still_a_minion():
    got = W.muster([body(900, 500)], [bar_over(1200, 500, 0.7), bar_over(700, 500, 0.5, w=99.0)], BAR_W)
    assert [(m.kind, m.left) for m in got] == [("melee", 1.0), ("", 0.7), ("cart", 0.5)]
    assert got[1].ground == pytest.approx((1200, 500), abs=0.5)


# ---------------------------------------------------------------- how many swords


def test_what_a_sword_takes_is_learnt_from_those_that_lived():
    toll = W.Toll()
    for before, after in ((1.0, 0.5), (0.9, 0.42), (1.0, 0.52)):
        toll.note("melee", 1, before, after)
    assert toll.share("melee") == pytest.approx(0.48, abs=0.01)
    assert toll.need("melee", 1.0) == 2 and toll.need("melee", 0.45) == 1  # 0.96 of 1.0: the bar is not read finer than that
    assert toll.need("cart", 1.0) == W.Toll().need("cart", 1.0)  # another kind learns nothing from it


def test_a_kill_raises_the_guess_and_never_lowers_it():
    toll = W.Toll()
    toll.note("ranged", 2, 0.3, None)  # two swords on one with little left say nothing
    assert toll.share("ranged") == W.Toll.START["ranged"]
    toll.note("ranged", 1, 1.0, None)  # one sword killed a fresh one
    assert toll.share("ranged") == 1.0 and toll.need("ranged", 1.0) == 1


def test_a_sword_that_missed_teaches_nothing():
    toll = W.Toll()
    toll.note("melee", 2, 0.8, 0.8)
    assert toll.share("melee") == W.Toll.START["melee"]


def test_the_newest_casts_count_so_a_level_up_is_followed():
    toll = W.Toll()
    for _ in range(W.Toll.KEEP):
        toll.note("melee", 1, 1.0, 0.7)
    for _ in range(W.Toll.KEEP):
        toll.note("melee", 1, 1.0, 0.4)
    assert toll.share("melee") == pytest.approx(0.6)


# ---------------------------------------------------------------- what is on its way


def test_swords_on_their_way_are_counted_until_they_have_landed():
    f = W.Flight()
    f.cast(100.0, [((0.5, 0.0), 2), ((0.8, 0.0), 1), ((0.9, 0.9), 0)])
    here = [(0.52, 0.01), (0.8, 0.02), (-0.5, 0.0)]
    assert f.due(100.3, here) == [2, 1, 0]
    assert f.due(100.0 + f.LAND_S, here) == [0, 0, 0]
    f.cast(100.4, [((0.5, 0.0), 1)])
    assert f.due(100.5, here) == [3, 1, 0]  # both casts at the first one


def test_one_that_was_killed_outright_is_known_by_the_swords_that_reached_it():
    f = W.Flight()
    f.cast(100.0, [((0.5, 0.0), 2)])
    assert f.landed(100.5, [(0.5, 0.0)]) == [0]
    assert f.landed(100.0 + f.LAND_S + 0.1, [(0.5, 0.0), (0.8, 0.0)]) == [2, 0]
    assert f.landed(100.01 + f.LAND_S + W.LIES_S, [(0.5, 0.0)]) == [0]  # whoever stands there now is another one


# ---------------------------------------------------------------- the dead


def test_a_body_without_a_bar_where_a_hurt_one_stood_is_dead():
    f = W.Fallen()
    assert f.look(10.0, [(0.5, 0.0), (0.7, 0.0)], [True, False]) == [False, False]
    assert f.look(10.3, [(0.51, 0.0), (0.7, 0.0)], [False, False]) == [True, False]
    assert f.look(11.0, [(0.51, 0.0), (0.7, 0.0)], [False, False]) == [True, False]  # it still lies there
    assert f.look(10.0 + W.LIES_S + 0.1, [(0.51, 0.0)], [False]) == [False]  # and now somebody else has come


def test_the_hurt_one_that_still_has_its_bar_is_not_the_dead_one():
    f = W.Fallen()
    f.look(10.0, [(0.50, 0.0), (0.55, 0.0)], [True, False])
    assert f.look(10.3, [(0.55, 0.0), (0.51, 0.0)], [False, True]) == [False, False]


def test_two_hurt_ones_and_one_dies():
    f = W.Fallen()
    f.look(10.0, [(0.50, 0.0), (0.56, 0.0), (0.62, 0.0)], [True, True, False])
    assert f.look(10.3, [(0.50, 0.0), (0.56, 0.0), (0.62, 0.0)], [True, False, False]) == [False, True, False]


# ---------------------------------------------------------------- the cast to make


def test_a_minion_with_little_health_gets_a_side_and_not_the_cross():
    # One at skill 3's cross needs two swords; the clump at skill 2's cross dies of one sword each. Swords alone would
    # send the cross to the two (four swords); what is needed is one sword each there.
    clump = [at(0.72, 19.0), at(0.74, 22.0)]
    fresh = at(1.12, 0.0)
    best = SI.solve_wave([*clump, fresh], need=[1, 1, 2])[0]
    assert best.skill == "3" and best.hits[2] == "both" and all(best.hits[:2]) and best.casts == 1


def test_the_casts_are_counted_until_the_whole_wave_is_dead():
    cart, others = at(1.08, 0.0), [at(1.06, 40.0), at(1.07, 43.0)]
    best = SI.solve_wave([cart, *others], need=[4, 2, 2])[0]
    assert best.casts == 3  # two crosses for the cart and one for the pair


def test_without_the_needs_every_sword_counts_as_before():
    foes = [at(0.72, 19.0), at(0.74, 22.0), at(1.12, 0.0)]
    best = SI.solve_wave(foes)[0]
    assert (best.skill, best.both, best.casts) == ("2", 2, 0)


def test_one_out_of_reach_does_not_count():
    best = SI.solve_wave([at(1.08, 0.0), at(3.0, 90.0)], need=[2, 5])[0]
    assert best.casts == 1 and best.hits == ["both", ""]
    assert SI.solve_wave([at(3.0, 90.0)], need=[2]) == []


def test_the_plan_is_the_shortest_there_is():
    rng = np.random.default_rng(7)
    for _ in range(25):
        n = int(rng.integers(1, 5))
        mid = rng.uniform(-0.8, 0.8, 2)
        foes = [tuple(map(float, mid + rng.normal(size=2) * 0.25)) for _ in range(n)]
        need = [int(v) for v in rng.integers(1, 4, n)]
        ways = {tuple(SI.SWORDS[h] for h in w.hits) for w in SI.wave_ways(foes)}
        got = SI.solve_wave(foes, need=need)
        if not ways:
            assert got == []
            continue
        owed = [v if any(w[i] for w in ways) else 0 for i, v in enumerate(need)]
        least = next((k for k in range(1, SI.AHEAD + 1) if any(all(sum(w[i] for w in c) >= owed[i] for i in range(n)) for c in itertools.combinations_with_replacement(ways, k))), None)
        assert got[0].casts == least if least else got[0].casts > SI.AHEAD


# ---------------------------------------------------------------- the press


def seen(aim, *minions) -> None:
    """The trained detector sees these bodies: (distance, bearing, kind) -- on the tests' glass a px is a reach."""
    out = []
    for d, phi, kind in minions:
        x, y = at(d, phi)
        out.append(SimpleNamespace(ground=(x, y), what=kind.partition("_")[2], side=kind.partition("_")[0], minion=not kind.endswith(("tower", "base")), x0=x, y0=y, x1=x, y1=y))
    aim.lane = lambda frame, window=None: out


@pytest.mark.parametrize("button", [None, "farm"])
def test_a_fresh_wave_without_a_single_bar_is_cast_at_and_not_the_monster_beside_it(monkeypatch, button):
    aim, did = an_aim(monkeypatch, monsters=(a_monster("red", 0.7, 180.0),))
    seen(aim, (1.05, 0.0, "red_melee"), (1.08, 3.0, "red_ranged"), (1.10, -3.0, "red_cart"))
    got = aim.cast(skill=button)
    assert got["ok"] and got["target"] == "小兵" and got["seen"] == 3 and got["both"] == 3 and got["note"] == "技3 叉3"
    assert [d[0] for d in glass(did)] == ["cast"]


def test_our_own_minions_and_the_towers_are_no_targets(monkeypatch):
    aim, did = an_aim(monkeypatch)
    seen(aim, (0.7, 0.0, "blue_melee"), (0.8, 10.0, "blue_cart"), (0.9, 20.0, "red_tower"))
    got = aim.cast(skill="farm")
    assert not got["ok"] and got["note"] == "没有小兵" and glass(did) == []


def test_with_a_wave_a_step_out_of_reach_no_sleeping_monster_is_woken(monkeypatch):
    aim, did = an_aim(monkeypatch, monsters=(a_monster("red", 0.7, 180.0),))
    seen(aim, (A.NEAR_WAVE - 0.05, 0.0, "red_melee"))
    got = aim.cast()
    assert not got["ok"] and got["note"] == "够不着" and glass(did) == []
    seen(aim, (A.NEAR_WAVE + 0.05, 0.0, "red_melee"))  # farther off than that it is another matter
    aim._wave_of = None
    assert aim.cast()["target"] == "野怪"


def test_a_monster_that_is_being_fought_is_finished_with_a_wave_near(monkeypatch):
    aim, did = an_aim(monkeypatch, monsters=(a_monster("red", 0.7, 180.0, left=0.5), a_monster("blue", 0.7, 90.0)))
    seen(aim, (A.NEAR_WAVE - 0.05, 0.0, "red_melee"))
    got = aim.cast()
    assert got["ok"] and got["target"] == "野怪" and "红buff" in got["note"]


def test_the_next_press_spares_those_who_die_of_the_swords_on_their_way(monkeypatch):
    aim, did = an_aim(monkeypatch)
    seen(aim, (1.05, 0.0, "red_melee"), (0.73, 120.0, "red_melee"))
    aim.toll, aim.flight, aim.fallen = W.Toll(), W.Flight(), W.Fallen()
    aim.toll.note("melee", 1, 1.0, 0.45)  # one sword takes more than half: two kill
    first = aim.cast(skill="farm")
    aim._wave_of = None  # the next picture: nobody has lost anything yet
    second = aim.cast(skill="farm")
    assert first["both"] == second["both"] == 1 and {round(d[2] / 120) for d in glass(did)} == {0, 1}
    ago(aim, s2=2.0, s3=2.0)
    aim._wave_of = None
    third = aim.cast(skill="farm", dry=True)
    assert not third["ok"] and third["note"] == "剑在路上" and 0 < third["wait"] <= W.Flight.LAND_S and len(glass(did)) == 2


def test_the_body_of_a_dead_one_is_not_cast_at(monkeypatch):
    aim, did = an_aim(monkeypatch, minions=((1.05, 0.0),))
    seen(aim, (1.05, 0.0, "red_melee"))
    v = aim.view(FRAME)
    assert [m["kind"] for m in aim.wave(FRAME, v)] == ["melee"]
    monkeypatch.setattr(SI, "minion_bars", lambda frame, bar_w, window=None: [])  # its bar is gone, the body lies there
    aim._wave_of = None
    assert aim.wave(FRAME, v) == [] and aim.cast(skill="farm")["note"] == "没有小兵"


def test_what_a_cast_did_is_kept_minion_by_minion_and_teaches_what_a_sword_takes(monkeypatch, tmp_path):
    aim, _ = an_aim(monkeypatch, minions=((1.05, 0.0), (0.8, 40.0)))
    monkeypatch.setattr(A.time, "sleep", lambda s: None)
    monkeypatch.setattr(A, "WAVE_LOG", tmp_path / "wave.jsonl")
    seen(aim, (1.05, 0.0, "red_melee"), (0.8, 40.0, "red_melee"), (0.6, 200.0, "red_ranged"))
    aim.toll, aim.flight, aim.fallen = W.Toll(), W.Flight(), W.Fallen()
    monkeypatch.setattr(SI, "minion_bars", lambda frame, bar_w, window=None: [(*at(1.05, 0.0), 0.0, 0.0, 0.3), (*at(0.8, 40.0), 0.0, 0.0, 0.66)])
    aimed = [
        {"kind": "melee", "left": 1.0, "hit": "both", "spot": at(1.05, 0.0)},
        {"kind": "melee", "left": 1.0, "hit": "purple", "spot": at(0.8, 40.0)},
        {"kind": "ranged", "left": 0.3, "hit": "red", "spot": at(0.5, -90.0)},  # nobody is there any more
    ]
    up = time.monotonic() - 2.0
    got = A.Aim.settle_wave(aim, {"t": 1.0, "up": up, "alone": True, "skill": "3", "deg": 0.0, "seen": 3, "casts": 2, "aimed": aimed})
    assert (got["aimed"], got["hurt"], got["gone"]) == (3, 2, 1)
    assert got["each"] == [["melee", "both", 1.0, 0.3], ["melee", "purple", 1.0, 0.66], ["ranged", "red", 0.3, None]]
    assert aim.toll.share("melee") == pytest.approx(0.345, abs=0.006)
    assert (tmp_path / "wave.jsonl").read_text().count('"each"') == 1
    A.Aim.settle_wave(aim, {"t": 1.0, "up": up, "alone": False, "skill": "3", "deg": 0.0, "seen": 3, "casts": 2, "aimed": aimed})
    assert len(aim.toll.seen["melee"]) == 2  # with other swords in the air nobody knows whose doing it was


@pytest.mark.parametrize(("casts", "waits"), [((1, 2), True), ((2, 2), False), ((0, 0), False)])
def test_the_better_skill_is_waited_for_when_that_saves_a_cast(monkeypatch, casts, waits):
    aim, _ = an_aim(monkeypatch)
    ago(aim, s2=A.RO.SAME_S - 0.3, s3=9.0)  # skill 2 is taken again in 0.3 s, skill 3 at once
    better, other = (SI.Shot(k, 0.0, "wave", 0.0, 5.0, ["both", "red"] if k == "2" else ["both", ""], c, u) for k, c, u in (("2", casts[0], 3.0), ("3", casts[1], 2.0)))
    shot, soon = aim.choose([better, other], {"2": True, "3": True}, 3)
    assert (shot is None and 0 < soon <= 0.31) if waits else (shot is other and soon == 0.0)
