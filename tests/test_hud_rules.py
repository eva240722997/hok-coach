"""The rules the HUD reader leans on: the clock runs with the video, kills never go down."""

import math

from hok.hud.digits import Digit
from hok.hud.read import _never_down, _no_spikes, changes, clean, fit_timeline, game_time, parse_clock, parse_kda, parse_score


def digits(text: str, x0: float = 100.0, step: float = 12.0, gaps: dict[int, float] | None = None) -> list[Digit]:
    out, x = [], x0
    for i, ch in enumerate(text):
        x += (gaps or {}).get(i, 0.0)
        out.append(Digit(int(ch), 0.9, x, 50.0, 10.0, 20.0))
        x += step
    return out


def records(clock_at, fps: float = 2.0, seconds: float = 120.0) -> list[dict]:
    """One record per sample; `clock_at(t)` is the clock on screen at video time t, or None."""
    none = {"v": None, "conf": 0.0}
    return [{"t": i / fps, "clock": {"v": clock_at(i / fps), "conf": 0.9}, "score": none, "kda": none, "gold": none} for i in range(int(seconds * fps))]


def test_clock_needs_four_digits_and_real_seconds():
    assert parse_clock(digits("0230")).v == 150
    assert parse_clock(digits("230")).v is None
    assert parse_clock(digits("0275")).v is None


def test_score_splits_at_the_middle_of_the_field():
    ds = digits("12", 100) + digits("7", 180)
    assert parse_score(ds, (90, 40, 110, 30)).v == [12, 7]
    assert parse_score(digits("12", 100), (90, 40, 110, 30)).v is None  # one side missing


def test_kda_is_three_numbers_apart():
    assert parse_kda(digits("1203", gaps={2: 40, 3: 40})).v == [12, 0, 3]
    assert parse_kda(digits("12", gaps={1: 40})).v is None


def test_timeline_finds_the_start_within_its_stated_error():
    start = 45.3
    tl = fit_timeline(records(lambda t: math.floor(t - start) if t >= start else None), 2.0)
    (m,) = tl["matches"]
    (seg,) = m["segments"]
    assert abs(seg["offset_s"] - start) <= seg["offset_err_s"] + 1e-6
    assert seg["agree"] == 1.0
    assert game_time(tl, 100.0)[1] == 100.0 - seg["offset_s"]


def test_timeline_ignores_scattered_misreads():
    start = 10.0

    def clock(t):
        if t < start:
            return None
        return 777 if t in (30.0, 61.5) else math.floor(t - start)

    tl = fit_timeline(records(clock), 2.0)
    (seg,) = tl["matches"][0]["segments"]
    assert abs(seg["offset_s"] - start) <= 0.5
    assert seg["agree"] > 0.98


def test_a_frozen_picture_is_one_stretch():
    # running from 10 s, the picture stops at game 0:40 for 20 s, then runs on
    def clock(t):
        if t < 10:
            return None
        return math.floor(min(t, 50.0) - 10) if t < 70 else math.floor(t - 30)

    tl = fit_timeline(records(clock), 2.0)
    kinds = [bool(s.get("frozen")) for s in tl["matches"][0]["segments"]]
    assert kinds == [False, True, False]
    frozen = tl["matches"][0]["segments"][1]
    assert frozen["clock_s"] == 40 and frozen["video_end"] - frozen["video_start"] >= 15
    assert game_time(tl, 60.0) == (1, 40.0)
    assert abs(game_time(tl, 100.0)[1] - 70.0) <= 0.5


def test_a_clock_that_starts_over_is_a_new_match():
    tl = fit_timeline(records(lambda t: math.floor(t - 5) if 5 <= t < 60 else math.floor(t - 70) if t >= 70 else None), 2.0)
    assert [m["match"] for m in tl["matches"]] == [1, 2]


def test_kills_never_go_down():
    seen = [(0, 0)] * 5 + [(1, 0)] * 4 + [(11, 0)] * 3 + [(1, 0)] * 2 + [None] + [(2, 0)] * 4
    got = _never_down(seen)
    assert (11, 0) not in got
    assert got[9:12] == [(1, 0)] * 3  # the misread stretch holds the value before it
    assert got[-1] == (2, 0)


def test_gold_digit_slips_go_and_real_swings_stay():
    assert _no_spikes([340, 343, 346, 34, 352, 355]) == [340, 343, 346, None, 352, 355]
    assert _no_spikes([56, 59, 59, 52, 62, 65]) == [56, 59, 59, None, 62, 65]  # the tens digit lags in the video
    bought = [500, 503, 800, 20, 23, 26]  # a kill, then a purchase
    assert _no_spikes(bought) == bought


def test_changes_lists_each_step_once():
    start = 0.0
    recs = records(lambda t: math.floor(t - start), 2.0, 20.0)
    for r in recs:
        r["score"] = {"v": [0, 0] if r["t"] < 8 else [1, 0], "conf": 0.9}
        r["kda"] = {"v": [0, 0, 0] if r["t"] < 8 else [1, 0, 0], "conf": 0.9}
    tl = fit_timeline(recs, 2.0)
    steps = changes(clean(recs, tl))
    assert [(s["field"], s["to"]) for s in steps] == [("score", [1, 0]), ("kda", [1, 0, 0])]
    assert all(s["t"] == 8.0 for s in steps)


def test_a_misread_just_before_a_cut_does_not_hide_what_follows():
    def clock_at(t: float) -> int:
        if t < 40:
            return math.floor(t - 10.0) if t >= 10 else None
        if t == 40.0:
            return 26  # one wrong reading (the clock shows 30), then the video cuts ahead by 50 seconds
        return math.floor(t - 10.0) + 50

    tl = fit_timeline(records(clock_at), 2.0)
    (match,) = tl["matches"]
    assert [(g["clock_start"], g["clock_end"]) for g in match["segments"]] == [(0, 29), (80, 159)]


def test_gold_with_its_last_digit_covered_is_dropped_and_a_purchase_is_not():
    covered = [228, 230, 233, 23, 23, 23, 23, 24, 24, 24, 241, 243]  # a panel hides the last digit for three seconds
    assert _no_spikes(covered) == [228, 230, 233, None, None, None, None, None, None, None, 241, 243]
    bought = [228, 230, 233, 23, 25, 27, 29, 31, 33, 36, 38, 40]  # an item bought: gold goes on from the new value
    assert _no_spikes(bought) == bought


def test_a_sped_up_video_keeps_game_time_within_a_second():
    # the match starts at video 10 s and plays at 1.2 times real speed, then cuts ahead by 100 game seconds at video 70 s
    def game(t: float) -> float:
        return 1.2 * (t - 10.0) + (100.0 if t >= 70.0 else 0.0)

    tl = fit_timeline(records(lambda t: math.floor(game(t)) if t >= 10 else None), 2.0)
    (match,) = tl["matches"]
    assert [("knots" in g) for g in match["segments"]] == [True, True]
    for t in (12.0, 30.25, 69.0, 71.0, 100.5, 118.0):
        assert abs(game_time(tl, t)[1] - game(t)) <= 1.0, t
    assert abs(match["game_start_video_s"] - 10.0) <= 1.0



def test_gold_under_a_panel_or_read_unsurely_is_not_a_reading():
    import numpy as np

    from hok.hud.layout import Layout
    from hok.hud.read import parse

    layout = Layout(clock=(1389, 4, 93, 42), score=(1327, 28, 217, 56), kda=(1544, 28, 289, 56), gold=(3, 515, 124, 47), frames_checked=1, frames_in_game=1)
    fields = {"clock": [], "score": [], "kda": [], "gold": digits("300", x0=40.0)}
    play = np.full((1200, 1920, 3), 60, np.uint8)
    play[470:510, 45:85] = (60, 190, 240)  # the money bag over the number, in blue, green, red
    shop = np.full((1200, 1920, 3), (120, 80, 40), np.uint8)  # the shop's panel over it all: nothing gold where the bag is
    assert parse(fields, layout, play)["gold"].v == 300
    assert parse(fields, layout, shop)["gold"].v is None  # what shows through the panel is not the counter
    assert parse(fields, layout)["gold"].v == 300  # digits alone, with no picture to look at
    unsure = [Digit(d.d, 0.3 if i == 0 else d.conf, d.x, d.y, d.w, d.h) for i, d in enumerate(fields["gold"])]
    assert parse(fields | {"gold": unsure}, layout, play)["gold"].v is None  # 850 was read so, at 0.30, where 50 stood
