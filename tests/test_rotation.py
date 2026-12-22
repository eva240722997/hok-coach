"""The Kill button's order of things (`hok.live.rotation`), played against a toy of the game: what it takes and when, as
measured in the training camp on 2026-12-22."""

import pytest

from hok.live import rotation as RO
from hok.live.rotation import Move, Situation, next_move

NEAR = (("2", "arc"), ("3", "arc"))  # on top of the hero: one sword of either skill
MIDDLE = (("2", "cross"), ("3", "arc"))  # where skill 2's swords meet
FAR = (("3", "cross"),)  # where only skill 3 gets


class Game:
    """What the game does with a press. Times are when the finger lifts."""

    def __init__(self, store: int = 3, ult: bool = True, back: float = 3.2):
        self.t, self.left, self.cap, self.ult_at, self.back = 0.0, store, 3, 0.0 if ult else 1e9, back
        self.locks, self.after_ult, self.next_back = {"2": -9.0, "3": -9.0}, -9.0, back if store < 3 else None
        self.did, self.lost, self.since, self.blow = [], [], {}, None

    def tick(self, dt: float) -> None:
        self.t += dt
        if self.next_back is not None and self.t >= self.next_back:
            self.left += 1
            self.next_back = self.next_back + self.back if self.left < self.cap else None
        if self.blow is not None and self.t >= self.blow + 0.38:  # it has left his hands
            self.did.append((round(self.blow, 2), "a"))
            self.blow = None

    def press(self, m: Move) -> None:
        self.blow = None if m.what in ("cast", "ult", "dash") else self.blow  # a skill calls the blow off
        if m.what == "cast":
            ok = self.left > 0 and self.t >= self.locks[m.skill] + 1.55 and self.t >= self.after_ult + 0.26
            if ok:
                self.left, self.locks[m.skill] = self.left - 1, self.t
                self.next_back = self.t + self.back if self.next_back is None else self.next_back
            self.since[m.skill] = self.t
        elif m.what == "ult":
            ok = self.t >= self.ult_at and self.t >= max(self.locks.values()) + 0.06
            if ok:
                self.left, self.ult_at, self.after_ult, self.locks = self.left + 2, self.t + 27.0, self.t, {"2": -9.0, "3": -9.0}
                self.next_back = None if self.left >= self.cap else self.next_back
            self.since["ult"] = self.t
        elif m.what == "dash":
            ok, self.since["1"] = True, self.t
        else:
            ok = True
            if self.blow is None and self.t >= self.since.get("a", -9.0) + RO.SWING_S - 0.05:
                self.blow = self.since["a"] = self.t
            return
        (self.did if ok else self.lost).append((round(self.t, 2), m.skill or m.what))

    def situation(self, ways, **more) -> Situation:
        return Situation(ways=ways, left=self.left, ready={"ult": self.t >= self.ult_at}, since={k: self.t - at for k, at in self.since.items()}, **more)


def mash(game: Game, ways, secs: float, every: float = 0.13, **more) -> Game:
    """The button pressed over and over; a press that is held back is held back, as `Aim.cast` does."""
    end, due, step, held = game.t + secs, game.t, 0.01, None
    while game.t < end:
        if held is not None and game.t >= held:
            m, held = next_move(game.situation(ways, **more)), None
        elif held is None and game.t >= due:
            due, m = game.t + every, next_move(game.situation(ways, **more))
        else:
            game.tick(step)
            continue
        if m.what == "wait":
            held = game.t + m.secs
        elif m.what != "none":
            game.press(m)
            game.tick(0.06)  # a gesture's own time
        game.tick(step)
    return game


def names(game: Game) -> list:
    return [w for _, w in game.did]


@pytest.mark.parametrize("ways", [NEAR, MIDDLE, (("2", "cross"), ("3", "cross"))])
def test_a_full_store_goes_out_in_about_a_second(ways):
    game = mash(Game(), ways, 1.2)
    assert names(game) == ["2", "3", "ult", "2", "3"] and game.did[-1][0] < 1.05 and game.lost == []


def test_no_press_is_ever_lost_however_fast_the_button_is_tapped():
    for every in (0.05, 0.12, 0.2, 0.33, 0.5):
        for ways in (NEAR, MIDDLE, FAR):
            for store in (0, 1, 2, 3):
                game = mash(Game(store), ways, 12.0, every=every, swing=ways is NEAR)
                assert game.lost == [], (every, ways, store, game.lost)


def test_every_cast_goes_out_before_the_attack_and_the_attack_fills_the_rest():
    game = mash(Game(), NEAR, 8.0, swing=True)
    order = names(game)
    assert order[:5] == ["2", "3", "ult", "2", "3"]
    blows = [t for t, w in game.did if w == "a"]
    assert len(blows) >= 5 and min(blows) > game.did[4][0]
    # what the store gives back is cast as soon as it is there: 3 at first, 2 from the ult, 2 or 3 come back in 8 s
    assert sum(w in ("2", "3") for w in order) >= 6


def test_the_attack_costs_no_cast_any_time():
    # with blows in between, the skills go out as fast as without
    plain, mixed = mash(Game(), NEAR, 9.0), mash(Game(), NEAR, 9.0, swing=True)
    casts = [[t for t, w in g.did if w in ("2", "3")] for g in (plain, mixed)]
    assert len(casts[0]) == len(casts[1]) and all(b - a < 0.45 for a, b in zip(*casts))


def test_far_off_the_one_skill_that_gets_there_is_cast_as_often_as_the_game_takes_it():
    game = mash(Game(), FAR, 7.0)
    assert names(game)[:4] == ["3", "3", "ult", "3"] and game.lost == []
    t = [t for t, _ in game.did]
    assert t[1] < 1.75 and t[2] - t[1] < 0.25 and t[3] - t[2] < 0.45


def test_the_ult_wastes_no_cast():
    for ways in (NEAR, MIDDLE, FAR):
        for store in (0, 1, 2, 3):
            game = Game(store)
            for _ in range(60):
                m = next_move(game.situation(ways))
                if m.what == "ult":
                    assert game.left + RO.BACK <= game.cap
                    break
                game.press(m)
                game.tick(0.07 + m.secs)
            else:
                raise AssertionError("the ult never came")


def test_the_last_cast_goes_out_before_the_ult_if_it_can_soon():
    # one cast left, and its skill free again in 0.2 s: that one first (the user's rule)
    s = Situation(ways=FAR, left=1, ready={"ult": True}, since={"3": RO.SAME_S - 0.2})
    assert next_move(s).what == "wait"
    s = Situation(ways=FAR, left=1, ready={"ult": True}, since={"3": 0.2})
    assert next_move(s).what == "ult"


def test_the_ult_is_not_spent_on_somebody_out_of_reach():
    s = Situation(ways=(("3", "far"),), left=0, ready={"ult": True})
    assert next_move(s).what == "none"


def test_a_skill_that_lands_both_swords_goes_first():
    assert next_move(Situation(ways=MIDDLE, left=3)) == Move("cast", "2")
    assert next_move(Situation(ways=(("3", "cross"), ("2", "arc")), left=3)) == Move("cast", "3")


def test_the_number_counts_and_not_the_look_of_the_button():
    # after the ult both buttons glow and match no picture of a ready one
    dim = {"2": False, "3": False, "ult": False}
    assert next_move(Situation(ways=NEAR, left=3, ready=dim, since={"ult": 0.4})) == Move("cast", "2")
    # with no number to go by the look has to do
    assert next_move(Situation(ways=NEAR, left=None, ready=dim, since={"ult": 9.0})).what == "none"
    assert next_move(Situation(ways=NEAR, left=None, ready={"2": False, "3": True})) == Move("cast", "3")


def test_a_button_that_looks_spent_is_not_waited_for_when_there_is_no_number():
    s = Situation(ways=NEAR, left=None, ready={"2": False, "3": True}, since={"3": 0.3}, swing=True)
    assert next_move(s) == Move("attack")
    assert RO.due(("2", "3"), None, {"2": False, "3": True}, {"3": 0.3}) == pytest.approx(RO.SAME_S - 0.3)
    assert RO.due(("2", "3"), None, {"2": False, "3": False}, {}) == RO.due(("2", "3"), 0, {}, {}) == RO.LONG_AGO
    assert RO.due(("2", "3"), 1, {"2": False, "3": False}, {"3": 0.3}) == 0.0  # the number counts, not the look


def test_a_blow_under_way_lands_first():
    m = next_move(Situation(ways=NEAR, left=1, since={"a": 0.1}, swing=True))
    assert m.what == "wait" and 0.25 < m.secs < 0.35


def test_skill_one_comes_last_and_the_swords_wait_until_he_has_come_to_rest():
    assert next_move(Situation(ways=NEAR, left=2, ready={"ult": True}, dash=True)).what == "cast"
    assert next_move(Situation(ways=NEAR, left=0, ready={"ult": True}, since={"3": 0.3}, dash=True)).what == "ult"
    assert next_move(Situation(ways=NEAR, left=0, dash=True, swing=True)).what == "dash"
    assert next_move(Situation(ways=NEAR, left=0, dash=False, swing=True)).what == "attack"
    after = next_move(Situation(ways=FAR, left=1, since={"1": 1.1}))
    assert after.what == "wait" and after.secs == pytest.approx(RO.SLIDE_S - 1.1)


def test_nobody_is_struck_or_shot_at_while_skill_one_carries_him_off():
    # the picture still shows him beside the hero for a moment: a blow then makes the hero run after him
    for t in (0.05, 0.4, 0.8):
        assert next_move(Situation(ways=NEAR, left=0, since={"1": t}, swing=True)).what == "none"
        assert next_move(Situation(ways=NEAR, left=2, since={"1": t}, swing=True)).what in ("none", "wait")
    assert next_move(Situation(ways=NEAR, left=2, since={"1": RO.SLIDE_S})).what == "cast"


def test_a_press_too_early_is_told_how_long():
    m = next_move(Situation(ways=FAR, left=2, since={"3": 0.1}))
    assert m.what == "none" and m.secs == pytest.approx(RO.SAME_S - 0.1) and "1.6" in m.why
