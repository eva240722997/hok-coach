"""A countdown is a number whose readings all point at one moment: video time + value."""

from hok.hud.timers import classify, countdowns, cut_before, find_zones


def frames_of(placed: dict[tuple[int, int], dict[float, float]], seconds: int = 200) -> list[dict]:
    """A text sweep in which each place shows its value at the given times."""
    out = []
    for t in range(seconds):
        texts = [[f"{v[float(t)]:g}", 1.0, x - 10, y - 12, 20, 24] for (x, y), v in placed.items() if float(t) in v]
        out.append({"t": float(t), "texts": texts})
    return out


def falling(start_t: float, start_v: int, skip: tuple[float, ...] = ()) -> dict[float, float]:
    return {start_t + i: float(start_v - i) for i in range(start_v + 1) if start_t + i not in skip}


def test_a_number_standing_still_is_not_a_countdown():
    assert countdowns([(float(t), 5.0) for t in range(40)]) == []


def test_a_countdown_survives_missed_seconds():
    (run,) = countdowns(sorted(falling(100.0, 30, skip=(103.0, 104.0, 105.0, 117.0)).items()))
    assert run["t_zero"] == 130.0 and run["v_first"] == 30.0


def test_two_countdowns_in_a_row_stay_apart():
    pts = sorted((falling(10.0, 10) | falling(21.0, 10)).items())
    assert [r["t_zero"] for r in countdowns(pts)] == [20.0, 31.0]


def test_zones_are_named_by_what_their_countdowns_follow():
    deaths = [20.0, 90.0, 150.0]
    enemy_kills = deaths + [60.0, 120.0]  # the two more are teammates dying
    placed = {
        (960, 120): falling(22.0, 12) | falling(92.0, 20) | falling(152.0, 28),  # the player's own respawn
        (500, 150): falling(61.0, 15) | falling(121.0, 25),  # a teammate's
        (1400, 700): falling(5.0, 10) | falling(35.0, 10) | falling(70.0, 10) | falling(105.0, 10) | falling(135.0, 10),  # a ten-second skill
        (1600, 140): {float(t): 3.0 for t in range(200)},  # a number that just sits there
    }
    frames = frames_of(placed)
    zones = find_zones(frames)
    own = classify(zones, frames, deaths, [], enemy_kills, None)
    kinds = {(round(z.cx), round(z.cy)): z.kind for z in zones}
    assert kinds == {(960, 120): "own_respawn", (500, 150): "ally_respawn", (1400, 700): "cooldown", (1600, 140): "other"}
    assert [r["seconds"] for r in own["respawns"]] == [14.0, 22.0, 30.0]


def test_a_misread_does_not_cut_a_countdown_in_two():
    pts = sorted(falling(100.0, 30).items()) + [(110.0, 2.0), (110.5, 71.0), (118.0, 1.0)]
    (run,) = countdowns(pts)
    assert run["t_zero"] == 130.0 and run["v_first"] == 30.0 and run["v_last"] == 0.0


def test_one_place_read_at_two_widths_is_one_zone():
    frames = []
    for t in range(60):
        v = 20 - t % 21
        wide = t % 2 == 0  # every other second the number is read together with a mark beside it
        x, w = (1290, 60) if wide else (1317, 24)
        frames.append({"t": float(t), "texts": [[str(v), 1.0, x, 850, w, 32], ["7", 1.0, 400, 140, 14, 22], ["9", 1.0, 455, 140, 14, 22]]})
    zones = find_zones(frames)
    assert sorted(len(z.points) for z in zones) == [60, 60, 60]  # the button once; two slots 55 px apart stay two


def test_a_wandering_number_is_not_a_countdown():
    # read twice a second, mostly rising, with three readings ten seconds apart that happen to line up
    pts = [(t / 2, 150.0 + (t * 7) % 23) for t in range(200)]
    pts += [(20.25, 80.0), (25.25, 75.0), (30.25, 70.0)]
    assert countdowns(pts) == []


def test_two_readings_of_one_moment_are_one_number():
    # a countdown ends at 70.9 and a short one runs from 75.5; at 70.0 one reader says 0.9 and the other 9
    pts = [(68.0, 3.0), (68.5, 3.0), (69.0, 2.0), (70.0, 0.9), (70.5, 0.3), (70.0, 9.0)]
    pts += [(75.5, 3.0), (76.0, 3.0), (77.0, 2.0), (77.5, 0.9), (78.0, 0.4)]
    assert [r["t_first"] for r in countdowns(pts)] == [68.0, 75.5]


def test_a_respawn_first_seen_after_a_cut_still_follows_its_death():
    # on the game clock: the player dies at 100, the video cuts from 101 to 120 and shows the countdown from 15 down
    deaths = [100.0, 300.0]
    placed = {(960, 30): falling(120.0, 15) | falling(301.0, 30)}
    zones = find_zones(frames_of(placed, seconds=400))
    own = classify(zones, frames_of(placed, seconds=400), deaths, [], deaths, None, gaps=[(101.0, 120.0)])
    assert [r["seconds"] for r in own["respawns"]] == [35.0, 31.0]
    assert classify(find_zones(frames_of(placed, seconds=400)), frames_of(placed, seconds=400), deaths, [], deaths, None) is None  # without the cut it would not be one


def test_the_place_under_the_death_replay_label_is_the_own_respawn():
    # one death at 100; the row of teammates to watch shows a dead teammate's seconds from the same moment
    placed = {(960, 90): falling(101.0, 30), (900, 775): falling(101.0, 37)}
    frames = frames_of(placed, seconds=300)
    for f in frames:
        if 101.0 <= f["t"] <= 131.0:
            f["texts"].append(["查者死亡回放", 0.5, 905, 55, 110, 20])
    own = classify(find_zones(frames), frames, [100.0], [], [], None)
    assert own["zone"] == [960, 90] and [r["seconds"] for r in own["respawns"]] == [31.0]
    # without the label one death cannot tell the two places apart, and neither is named
    bare = frames_of(placed, seconds=300)
    assert classify(find_zones(bare), bare, [100.0], [], [], None) is None


def test_a_death_first_seen_right_after_a_cut_is_marked():
    timeline = {"matches": [{"match": 1, "segments": [
        {"video_start": 10.0, "video_end": 60.0, "clock_start": 0, "clock_end": 50},
        {"video_start": 60.5, "video_end": 90.0, "clock_start": 70, "clock_end": 99},  # twenty seconds of the game cut out
        {"video_start": 90.5, "video_end": 120.0, "clock_start": 100, "clock_end": 129},  # no game time missing
    ]}]}
    assert cut_before(timeline, 61.0) == 50.0
    assert cut_before(timeline, 63.0) is None and cut_before(timeline, 91.0) is None
