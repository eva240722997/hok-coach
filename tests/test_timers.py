"""A countdown is a number whose readings all point at one moment: video time + value."""

from hok.hud.timers import classify, countdowns, find_zones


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
