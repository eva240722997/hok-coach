import cv2
import numpy as np

from hok.minimap import layers as L


def seq(*parts):
    """("up", 5), (None, 2), ("down", 6) -> readings one second apart."""
    out, g = [], 0.0
    for state, n in parts:
        for _ in range(n):
            out.append((g, state))
            g += 1.0
    return out


def test_fall_is_between_the_last_standing_and_the_first_down_reading():
    f = L.fall(seq(("up", 20), (None, 4), ("down", 10)))
    assert (f["after"], f["by"]) == (19.0, 24.0)


def test_low_counts_as_standing_and_a_tower_that_only_drains_never_fell():
    assert L.fall(seq(("up", 20), ("low", 60))) is None
    f = L.fall(seq(("up", 10), ("low", 30), ("down", 8)))
    assert (f["after"], f["by"]) == (39.0, 40.0)


def test_a_few_down_readings_are_not_a_fall():
    assert L.fall(seq(("up", 30), ("down", 4))) is None


def test_one_stray_reading_does_not_move_the_fall():
    stray_down = seq(("up", 10), ("down", 1), ("up", 10), ("down", 12))
    assert L.fall(stray_down)["after"] == 20.0
    stray_up = seq(("up", 20), ("down", 6), ("up", 1), ("down", 12))
    assert L.fall(stray_up)["by"] == 20.0


def test_low_since_is_the_first_low_after_the_last_up():
    r = seq(("up", 10), ("low", 2), ("up", 5), ("low", 8), ("down", 6))
    fell = L.fall(r)
    assert L.low_since(r, fell) == 17.0
    assert L.low_since(seq(("up", 10), ("low", 2)), None) is None  # two readings: a minion wave over the icon


def test_runs_drop_short_ones_and_keep_the_state():
    rs = L.runs(seq(("up", 5), ("down", 1), ("up", 4), ("down", 6)))
    assert [r["state"] for r in rs] == ["up", "down"]


def test_countdowns_agree_on_the_moment_of_zero():
    readings = [(100.0 + i, 15 - i) for i in range(10)] + [(104.5, 71)]  # one misread
    cs = L.countdowns(readings)
    assert len(cs) == 1 and abs(cs[0]["zero"] - 115.0) <= 1.0


def test_on_lane_runs_from_own_base_to_the_enemy_base():
    lane, near = L.on_lane(0.30, 0.70)
    assert lane == "mid" and 0.2 < near < 0.5
    assert L.on_lane(0.70, 0.30)[1] > near
    assert L.on_lane(0.5, 0.2) is None  # jungle


def test_untint_takes_a_wash_off_and_refuses_another_picture():
    rng = np.random.default_rng(0)
    ref = cv2.resize(rng.integers(30, 200, (30, 30, 3), dtype=np.uint8), (L.SIDE, L.SIDE), interpolation=cv2.INTER_NEAREST)
    washed = np.clip(ref.astype(np.float32) * 0.6 + np.array([10, 10, 70], np.float32), 0, 255).astype(np.uint8)
    clean, share = L.untint(washed, ref)
    assert clean is not None and share > 0.9
    assert np.abs(clean.astype(int) - ref).mean() < 4
    other = cv2.resize(rng.integers(30, 200, (30, 30, 3), dtype=np.uint8), (L.SIDE, L.SIDE), interpolation=cv2.INTER_NEAREST)
    assert L.untint(other, ref)[0] is None


def _map_with_towers(sites=L.SITES):
    """A flat map with a full red tower at every enemy place and a blue one at every ally place."""
    ref = np.full((L.SIDE, L.SIDE, 3), (90, 70, 60), np.uint8)
    for s in sites:
        if s.kind != "tower":
            continue
        cx, cy = round(s.x * L.SIDE), round(s.y * L.SIDE)
        colour = (40, 40, 230) if s.team == "enemy" else (230, 140, 20)
        cv2.rectangle(ref, (cx - 4, cy - 10), (cx + 4, cy + 10), colour, -1)
    return ref


def test_the_first_towers_of_the_side_lanes_are_read_where_this_game_draws_them():
    assert L.sites_on(_map_with_towers()) is L.SITES
    turned = _map_with_towers(L.TURNED)  # the map as the other side sees it: 发育路 below
    sites = L.sites_on(turned)
    assert sites is L.TURNED and [s.name for s in sites] == [s.name for s in L.SITES]
    moved = {s.name for a, s in zip(L.SITES, sites) if (a.x, a.y) != (s.x, s.y)}
    assert moved == {"ally_top_1", "enemy_top_1", "ally_bot_1", "enemy_bot_1"}  # nothing else stands elsewhere
    here, tones = L.TowerIcons(turned, sites), L.tower_tones(turned)
    for s in sites:
        if s.name in moved:
            assert here.read(s, tones) == "up" and L.clear(s, turned, turned)
    gone = turned.copy()  # one of the four fell early and is plain map in the clean picture: the other three decide
    s = next(x for x in sites if x.name == "enemy_bot_1")
    cv2.rectangle(gone, (round(s.x * L.SIDE) - 6, round(s.y * L.SIDE) - 12), (round(s.x * L.SIDE) + 6, round(s.y * L.SIDE) + 12), (90, 70, 60), -1)
    assert L.sites_on(gone) is L.TURNED


def _map_seen_from(side, fallen=()):
    """The map as a player of this side sees it: his towers blue, the enemy's red, each in its own side's shape."""
    ref = np.full((L.SIDE, L.SIDE, 3), (90, 70, 60), np.uint8)
    w, h = L.ICON
    for s in L.SITES:
        if s.kind != "tower" or s.name in fallen:
            continue
        blue_side = (s.team == "ally") == (side == "blue")
        cy, cx = np.nonzero(L._icon(L.BLADES if blue_side else L.FIGURE) > 0)
        y, x = cy + round(s.y * L.SIDE) - 1 - h // 2, cx + round(s.x * L.SIDE) - w // 2
        on = (y >= 0) & (y < L.SIDE) & (x >= 0) & (x < L.SIDE)
        ref[y[on], x[on]] = (40, 40, 230) if s.team == "enemy" else (230, 140, 20)
    return ref


def test_the_players_side_is_told_by_the_shape_of_the_towers_not_by_their_colour():
    assert L.own_side(_map_seen_from("blue")) == "blue"
    assert L.own_side(_map_seen_from("red")) == "red"
    few = {s.name for s in L.SITES if s.kind == "tower" and s.name not in ("ally_mid_3", "enemy_top_3", "enemy_mid_3")}
    assert L.own_side(_map_seen_from("red", few)) == "red"  # late in a game three towers are enough
    assert L.own_side(np.full((L.SIDE, L.SIDE, 3), (90, 70, 60), np.uint8)) is None


def test_tower_icon_full_drained_and_gone():
    ref = _map_with_towers()
    icons = L.TowerIcons(ref)
    site = L.BY_NAME["enemy_mid_2"]
    cx, cy = round(site.x * L.SIDE), round(site.y * L.SIDE)
    assert icons.read(site, L.tower_tones(ref)) == "up"

    foot = ref.copy()  # health nearly gone: the foot is still red, the rest a dark red outline
    cv2.rectangle(foot, (cx - 4, cy - 10), (cx + 4, cy + 5), (90, 70, 60), -1)
    cv2.rectangle(foot, (cx - 4, cy - 10), (cx + 4, cy + 5), (30, 30, 110), 1)
    assert icons.read(site, L.tower_tones(foot)) == "low"

    outline = ref.copy()  # no health shown at all: only the dark red outline
    cv2.rectangle(outline, (cx - 4, cy - 10), (cx + 4, cy + 10), (90, 70, 60), -1)
    cv2.rectangle(outline, (cx - 4, cy - 10), (cx + 4, cy + 10), (30, 30, 110), 1)
    assert icons.read(site, L.tower_tones(outline)) == "low"

    gone = ref.copy()
    cv2.rectangle(gone, (cx - 9, cy - 13), (cx + 9, cy + 13), (90, 70, 60), -1)
    assert icons.read(site, L.tower_tones(gone)) == "down"

    minion = gone.copy()  # a minion on the ruin is neither a tower nor an empty place
    cv2.circle(minion, (cx, cy), 3, (60, 60, 240), -1)
    assert icons.read(site, L.tower_tones(minion)) is None


def test_minion_dots_count_on_the_map_and_not_on_a_panel():
    crop = np.full((L.SIDE, L.SIDE, 3), (90, 70, 60), np.uint8)
    x, y = round(0.30 * L.SIDE), round(0.70 * L.SIDE)
    cv2.circle(crop, (x, y), 2, (250, 220, 120), -1)  # an ally dot on the middle lane
    masks = L.colours(crop)
    flat = np.zeros((L.SIDE, L.SIDE), np.int16)
    assert len(L.read_minions(masks, [], changed=flat)["mid"]["ally"]) == 1
    panel = np.full((L.SIDE, L.SIDE), 80, np.int16)  # everything around the dot differs from the map
    assert L.read_minions(masks, [], changed=panel)["mid"]["ally"] == []
    assert L.read_minions(masks, [(x, y, 12.0)], changed=flat)["mid"]["ally"] == []  # inside an avatar


def test_a_countdown_over_a_pale_river_icon_is_not_a_live_monster():
    top = next(s for s in L.SITES if s.name == "river_top")

    def read(**px) -> str | None:  # so many pixels of each colour at the pit
        masks = {k: np.zeros((L.SIDE, L.SIDE), bool) for k in ("gold", "beige", "magenta", "lilac")}
        for k, n in px.items():
            view = masks[k][L._window(top)]
            view[np.unravel_index(np.arange(n), view.shape)] = True
        return L.read_site(top, masks)

    assert read(gold=400, beige=30) == "beast:alive" and read(magenta=300, lilac=60) == "dragon:alive"
    assert read(beige=240) == "beast:away" and read(lilac=400) == "dragon:away"
    # the minute before it comes: its countdown, printed in its bright colour over the pale icon
    assert read(gold=120, beige=100) == "beast:away" and read(gold=45, beige=200) == "beast:away"
    assert read(magenta=95, lilac=270) == "dragon:away"
    assert read(gold=160, beige=100) is None and read(gold=300, beige=300) is None  # between the two, and both in full: something lies over the place
    assert read() is None
