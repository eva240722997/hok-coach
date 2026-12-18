import json
import math
from collections import Counter
from datetime import datetime

from hok import library
from hok import state as S
from hok.schema.state import EventType, Team, Vis
from hok.schema.video import Source, StageRecord, VideoKind, VideoMeta

ROSTER = {"ally": ["澜", "瑶"], "enemy": ["米莱狄", "李信"], "me": "澜"}
SITES = {"enemy_mid_1": (0.6, 0.4)}
KINDS = {"enemy_mid_1": "tower", "ally_buff_top": "buff", "river_top": "river"}


def fuser() -> S.Fuser:
    return S.Fuser("v", 1, ROSTER, SITES, KINDS)


def frame(t: float, heroes=(), sites=None, count=None, lanes=None, ok=True) -> dict:
    return {"t": t, "m": 1, "g": t - 20, "ok": ok, "heroes": list(heroes), "sites": sites or {}, "count": count or {}, "lanes": lanes or {}}


def hero(team: str, name: str, x: float, y: float) -> dict:
    return {"team": team, "hero": name, "x": x, "y": y, "conf": 0.9, "hero_conf": 0.9}


def clean(t: float, **kw) -> dict:
    return {"match": 1, "game_s": t - 20, "score": [0, 0], "kda": [0, 0, 0], "gold": 300, **kw}


def test_slots_follow_the_roster_and_the_player_is_marked():
    s = fuser().state(30.0, clean(30.0), None, {})
    assert [(h.slot, h.team, h.hero, h.is_self) for h in s.heroes] == [(0, Team.ALLY, "澜", True), (1, Team.ALLY, "瑶", False), (5, Team.ENEMY, "米莱狄", False), (6, Team.ENEMY, "李信", False)]
    assert s.pov.self_slot == 0 and s.heroes[0].pos.v is None and s.heroes[0].pos.state is Vis.UNKNOWN


def test_an_enemy_keeps_its_last_place_with_its_age_and_is_reported_missing_once_then_back():
    fu = fuser()
    fu.minimap(frame(30, [hero("enemy", "米莱狄", 0.5, 0.25), hero("self", "澜", 0.2, 0.8), hero("enemy", "不在名单", 0.1, 0.1)]))
    s = fu.state(30.0, clean(30.0), None, {})
    assert s.heroes[2].pos.state is Vis.SEEN and (s.heroes[2].pos.v.x, s.heroes[2].pos.v.y) == (0.5, 0.75)  # own base at (0, 0): the picture's y is turned over
    assert s.heroes[0].pos.v is not None and fu.unknown == 1
    for t in range(31, 45):
        fu.minimap(frame(t, [hero("self", "澜", 0.2, 0.8)]))
        s = fu.state(float(t), clean(t), None, {})
    assert s.heroes[2].pos.state is Vis.INFERRED and s.heroes[2].pos.age_s == 14.0 and (s.heroes[2].pos.v.x, s.heroes[2].pos.v.y) == (0.5, 0.75)
    assert [e.type for e in s.recent_events] == [EventType.ENEMY_MISSING] and s.derived["enemies_missing"] == [{"hero": "米莱狄", "unseen_s": 14.0}]
    fu.minimap(frame(45, [hero("enemy", "米莱狄", 0.6, 0.3)]))
    s = fu.state(45.0, clean(45.0), None, {})
    assert [e.type for e in s.recent_events] == [EventType.ENEMY_MISSING, EventType.ENEMY_SPOTTED] and "enemies_missing" not in s.derived


def test_one_place_a_hero_and_a_jump_across_the_map_only_when_seen_twice():
    fu = fuser()
    where = lambda: (fu.seen[0][1], fu.seen[0][2])  # noqa: E731
    fu.minimap(frame(30, [hero("self", "澜", 0.20, 0.80)]))
    fu.minimap(frame(31, [hero("self", "澜", 0.95, 0.10), hero("self", "澜", 0.22, 0.80)]))  # named at two places: the one beside where it was
    assert where() == (0.22, 0.80)
    fu.minimap(frame(32, [hero("self", "澜", 0.95, 0.10)]))  # across the map in a second, once: not believed
    assert where() == (0.22, 0.80) and fu.seen[0][0] == 31
    fu.minimap(frame(33, [hero("self", "澜", 0.24, 0.80)]))
    assert where() == (0.24, 0.80)
    fu.minimap(frame(34, [hero("self", "澜", 0.10, 0.90)]))  # a recall: the same far place twice
    fu.minimap(frame(35, [hero("self", "澜", 0.10, 0.91)]))
    assert where() == (0.10, 0.91)
    fu.minimap(frame(50, [hero("self", "澜", 0.60, 0.30)]))  # after a while off the map it can be anywhere
    assert where() == (0.60, 0.30)


def test_a_hero_in_one_of_its_forms_is_the_hero_of_the_roster():
    fu = S.Fuser("v", 1, {"ally": ["元流之子", "瑶"], "enemy": ["李信"], "me": "瑶"}, SITES, KINDS)
    fu.minimap(frame(30, [hero("ally", "元流之子(辅助)", 0.3, 0.3), hero("ally", "元流之子(法师)", 0.31, 0.3)]))
    assert 0 in fu.seen and fu.unknown == 0


def test_places_have_a_coarse_name_from_the_shape_of_the_map():
    assert [S.area(*p) for p in ((0.05, 0.1), (0.95, 0.9), (0.3, 0.75), (0.75, 0.3), (0.2, 0.5), (0.5, 0.2), (0.5, 0.8), (0.8, 0.5))] == [
        "own_base", "enemy_base", "river_top", "river_bot", "own_side_top", "own_side_bot", "enemy_side_top", "enemy_side_bot",
    ]  # fmt: skip


def test_a_tower_falls_after_five_down_readings_in_a_row_not_after_one():
    fu = fuser()
    readings = ["up", "down", "up", "low", None, "down", "down", "down", "down"]
    for i, v in enumerate(readings):
        fu.minimap(frame(30 + i, sites={"enemy_mid_1": v}))
    s = fu.state(38.0, clean(38.0), None, {})
    assert s.map.towers[0].alive.v is True and not s.recent_events
    fu.minimap(frame(39, sites={"enemy_mid_1": "down"}))
    s = fu.state(39.0, clean(39.0), None, {})
    assert s.map.towers[0].alive.v is False and (s.map.towers[0].team, s.map.towers[0].lane, s.map.towers[0].tier) == (Team.ENEMY, "mid", 1)
    (e,) = s.recent_events
    assert e.type is EventType.TOWER_DESTROYED and e.game_time_s == 15.0 and e.video_time_s == 39 and e.detail == {"tower": "enemy_mid_1"}  # fell at the first of the five, known at the fifth


def test_a_low_tower_is_listed_and_a_buff_is_taken_after_two_readings_with_its_countdown():
    fu = fuser()
    for t, tower, buff in ((30, "low", "up"), (31, "low", "up"), (32, "low", "down")):
        fu.minimap(frame(t, sites={"enemy_mid_1": tower, "ally_buff_top": buff}))
    s = fu.state(32.0, clean(32.0), None, {})
    assert s.derived["towers_low"] == ["enemy_mid_1"] and s.map.camps[0].alive.v is True and not s.recent_events  # one reading is not enough
    fu.minimap(frame(33, sites={"ally_buff_top": "down"}, count={"ally_buff_top": 60}))
    assert fu.state(33.0, clean(33.0), None, {}).map.camps[0].respawn_in_s.v is None  # one reading of a countdown is not believed
    fu.minimap(frame(34, sites={"ally_buff_top": "down"}, count={"ally_buff_top": 59}))
    s = fu.state(40.0, clean(40.0), None, {})
    assert s.map.camps[0].alive.v is False and s.map.camps[0].respawn_in_s.v == 53.0
    assert [(e.type, e.game_time_s) for e in s.recent_events] == [(EventType.CAMP_TAKEN, 12.0)]
    b = S.brief(s)
    assert b["camps_back_in_s"] == {"ally_blue_buff": 53.0} and b["last_minute"] == ["0:12 ally_blue_buff taken"]  # the buff by its colour: the top one of the player's side is the blue


CAMPS = {"ally_camp_1": "camp", "ally_camp_2": "camp", "ally_buff_top": "buff", "enemy_camp_1": "camp"}


def test_a_camp_of_the_players_side_is_due_back_by_the_games_rule_and_an_enemy_one_is_not_reckoned():
    fu = S.Fuser("v", 1, ROSTER, SITES, CAMPS)
    for t in range(100, 111):
        fu.minimap(frame(t, sites=dict.fromkeys(CAMPS, "up" if t < 102 else "down")))
        if t == 105:
            assert "camps_back_est_s" not in S.brief(fu.state(105.0, clean(105.0), None, {}))  # away three seconds: a marker a hero stands on reads the same
    s = fu.state(110.0, clean(110.0), None, {})  # all went at game time 82
    back = {c.id: (c.respawn_in_s.v, c.respawn_in_s.src) for c in s.map.camps}
    assert back == {"ally_camp_1": (62.0, "rule.respawn"), "ally_camp_2": (62.0, "rule.respawn"), "ally_buff_top": (82.0, "rule.respawn"), "enemy_camp_1": (None, back["enemy_camp_1"][1])}
    b = S.brief(s)
    assert b["camps_back_est_s"] == {"ally_camp_1": 62.0, "ally_camp_2": 62.0, "ally_blue_buff": 82.0} and "camps_back_in_s" not in b
    fu.minimap(frame(120, sites={"ally_camp_1": "down"}, count={"ally_camp_1": 50}))
    fu.minimap(frame(121, sites={"ally_camp_1": "down"}, count={"ally_camp_1": 49}))
    b = S.brief(fu.state(121.0, clean(121.0), None, {}))
    assert b["camps_back_in_s"] == {"ally_camp_1": 49.0} and "ally_camp_1" not in b["camps_back_est_s"]  # the map's own countdown is believed first
    late = {c.id: c.respawn_in_s.v for c in fu.state(180.0, clean(180.0), None, {}).map.camps}
    assert late["ally_camp_2"] is None and late["ally_buff_top"] == 12.0  # eight seconds overdue and still away: taken again unseen, or covered
    for t in (190, 191):
        fu.minimap(frame(t, sites={"ally_buff_top": "up"}))
    assert "ally_blue_buff" in S.brief(fu.state(191.0, clean(191.0), None, {}))["camps_up"] and "ally_buff_top" not in fu.taken
    first = S.Fuser("v", 1, ROSTER, SITES, CAMPS)
    for t in (40, 41):
        first.minimap(frame(t, sites=dict.fromkeys(CAMPS, "down")))
    assert S.brief(first.state(41.0, clean(41.0), None, {}))["camps_back_est_s"] == {"ally_camp_1": 9.0, "ally_camp_2": 9.0, "ally_blue_buff": 9.0, "enemy_camp_1": 9.0}  # every camp first comes at 0:30


def test_the_enemys_mid_laner_and_jungler_are_worked_out_from_who_holds_which_lane():
    on = {"海月": Counter(mid=40), "亚连": Counter(bot=30), "孙尚香": Counter(top=35, mid=3), "盾山": Counter(top=20, mid=6), "露娜": Counter(bot=4, mid=5)}
    assert S._roles(on) == {"mid": "海月", "jungle": "露娜"}  # one in the middle, one alone on a side lane, two on the other: the fifth holds no lane
    assert S._roles({h: Counter() for h in on}) == {}  # nobody seen yet, nobody named
    assert S._roles(on | {"露娜": Counter(bot=25)}) == {"mid": "海月"}  # on the lone lane nearly as often as its holder: which of the two is the jungler is not said
    assert S._roles({h: on[h] for h in list(on)[:4]}) == {}  # the fit is of five
    assert [S._lane_of(z) for z in ("mid_lane", "near_enemy_top_2", "near_ally_buff_top", "near_river_top", "own_side_bot", None)] == ["mid", "top", None, None, None, None]


def test_the_two_are_marked_among_the_enemies_and_watched_with_the_walk_to_the_player():
    fu = S.Fuser("v", 1, {"ally": ["澜", "瑶"], "enemy": ["海月", "亚连", "孙尚香", "盾山", "露娜"], "me": "澜"}, SITES, KINDS)
    put = lambda team, name, lane, far=0.5: hero(team, name, S._along(lane, far)[0], 1 - S._along(lane, far)[1])  # noqa: E731
    for g in range(30, 60):
        fu.minimap(frame(g + 20.0, [put("self", "澜", "mid", 0.3), put("enemy", "海月", "mid"), put("enemy", "亚连", "bot"), put("enemy", "孙尚香", "top"), put("enemy", "盾山", "top", 0.45)]))
        s = fu.state(g + 20.0, clean(g + 20.0), None, {})
        if g < 33 + S.ROLES_LEAD_S - 1:
            assert "enemy_roles" not in s.derived  # counted from 0:33, when the first waves meet, and named once the fit leads by enough
            early = s
    guess = S.brief(early)  # until the lanes say, the two are who usually plays there by the game's own hero list, and marked as a guess
    assert [(h["hero"], h["role"], h["role_by"]) for h in guess["enemies"] if "role" in h] == [("海月", "mid", "usual"), ("露娜", "jungle", "usual")]
    assert [(h["hero"], h["role_by"]) for h in guess["watch"]] == [("露娜", "usual"), ("海月", "usual")]
    assert s.derived["enemy_roles"] == {"mid": "海月", "jungle": "露娜"} and fu.on_lane["海月"] == {"mid": 27} and fu.on_lane["露娜"] == {}
    b = S.brief(s)
    assert [(h["hero"], h.get("role")) for h in b["enemies"]] == [("海月", "mid"), ("亚连", None), ("孙尚香", None), ("盾山", None), ("露娜", "jungle")]
    walk = round(math.dist(S._along("mid", 0.3), S._along("mid", 0.5)) / S.WALK)
    assert b["watch"] == [{"hero": "露娜", "role": "jungle", "pos": None, "class": ["刺客", "法师"]}, {"hero": "海月", "role": "mid", "zone": "mid_lane", "class": ["法师"], "walk_to_me_s": walk}]  # the jungler first; never seen, so no walk. Read off the lanes now: no longer a guess
    for g in range(60, 75):  # the mid laner leaves the map: how long ago, and from where he could have walked
        fu.minimap(frame(g + 20.0, [put("self", "澜", "mid", 0.3)]))
        s = fu.state(g + 20.0, clean(g + 20.0), None, {})
    assert S.brief(s)["watch"][1] == {"hero": "海月", "role": "mid", "zone": "mid_lane", "class": ["法师"], "unseen_s": 15.0, "walk_to_me_s": walk}
    late = fu.state(300.0, clean(300.0), None, {})
    assert late.derived["enemy_roles"] == {"mid": "海月", "jungle": "露娜"} and fu.counted < S.ROLES_UNTIL_S  # after the laning phase nothing more is counted: the two stay who they were


def test_until_four_minutes_the_state_says_the_towers_are_protected_and_for_how_long():
    shown = lambda g: S.brief(fuser().state(g + 20.0, clean(g + 20.0), None, {})).get("towers_protected_s")  # noqa: E731
    assert (shown(1), shown(65), shown(239)) == (239, 175, 1)  # the player's word: "before minute 4, tower has protection"
    assert shown(240) is None and shown(600) is None  # gone: the coach may call for a tower again


def test_the_wave_clock_who_is_beside_the_player_and_the_sources_of_gold_soonest_first():
    wave = lambda g: S.brief(fuser().state(g + 20.0, clean(g + 20.0), None, {}))["wave"]  # noqa: E731
    assert wave(10) == {"next_in_s": 5, "at_mid_lane_in_s": 23}  # the first wave leaves at 0:15 and is at the middle of its lane 18 s later
    assert wave(20) == {"left_s_ago": 5, "next_in_s": 28, "at_mid_lane_in_s": 13} and wave(40) == {"left_s_ago": 25, "next_in_s": 8, "at_mid_lane_in_s": 26}
    at = S.sites_pov()
    put = lambda team, name, site, dx=0.0: hero(team, name, at[site]["x"] + dx, 1 - at[site]["y"])  # noqa: E731
    fu = S.Fuser("v", 1, ROSTER, SITES, CAMPS)
    for t in range(100, 112):
        heroes = [put("self", "澜", "ally_camp_1", 0.04), put("ally", "瑶", "ally_camp_1", 0.06), put("enemy", "米莱狄", "ally_buff_top")]
        fu.minimap(frame(t, heroes, sites={n: "down" if t >= 102 and n in ("ally_camp_2", "enemy_camp_1") else "up" for n in CAMPS}, lanes={"mid": {"ally": [0.30], "enemy": [0.40]}}))
    b = S.brief(fu.state(111.0, clean(111.0), None, {}))
    far = math.dist((at["ally_camp_1"]["x"] + 0.04, at["ally_camp_1"]["y"]), (at["ally_buff_top"]["x"], at["ally_buff_top"]["y"]))
    assert b["near_me"] == {"allies": ["瑶"], "enemies": ["米莱狄"] if far <= S.AROUND else []}
    farm = {x["what"]: x for x in b["farm"]}
    assert b["farm"][0] == {"what": "ally_camp_1", "walk_s": 1, "allies": ["瑶"]}  # 0.04 of the map away, a second's walk, and the teammate is at it
    assert farm["ally_blue_buff"]["enemies"] == ["米莱狄"] and farm["ally_camp_2"]["back_in_s"] == 61 and "wave_mid" in farm
    assert "enemy_camp_1" not in farm  # gone, and nobody knows since when
    soonest = [max(x["walk_s"], x.get("back_in_s", 0)) for x in b["farm"]]
    assert soonest == sorted(soonest)  # the longer of the walk and the wait
    dead = S.brief(fu.state(111.0, clean(111.0), (105.0, 20.0), {}))
    assert "near_me" not in dead and {x["what"]: x for x in dead["farm"]}["ally_camp_1"]["walk_s"] == round(math.dist((at["ally_base"]["x"], at["ally_base"]["y"]), (at["ally_camp_1"]["x"], at["ally_camp_1"]["y"])) / S.WALK)  # from the base he comes back at


def test_river_monsters_are_named_by_their_icon_and_the_lanes_by_the_river():
    fu = fuser()
    for t in range(30, 40):
        fu.minimap(frame(t, sites={"river_top": "beast:away" if t != 35 else "dragon:away"}))  # one odd reading in ten
        b = S.brief(fu.state(float(t), clean(float(t)), None, {}))
        assert b["river"] == {"小龙": {"pit": "river_top", "state": "away"}}  # the gold icon is the Tyrant, whatever one frame says
        assert b["lane_names"] == {"top": "发育路", "bot": "对抗路"}  # the marksmen's lane is beside the Tyrant
    other = fuser()
    other.minimap(frame(30, sites={"river_top": "dragon:alive"}))
    b = S.brief(other.state(30.0, clean(30.0), None, {}))
    assert b["river"] == {"大龙": {"pit": "river_top", "state": "alive"}} and b["lane_names"] == {"bot": "发育路", "top": "对抗路"}  # a player of the other side
    assert S.label("near_enemy_buff_top") == "near_enemy_red_buff" and S.label("ally_camp_3") == "ally_camp_3"
    assert {n: v["label"] for n, v in S.sites_pov().items() if v["kind"] == "buff"} == {"ally_buff_top": "ally_blue_buff", "ally_buff_bot": "ally_red_buff", "enemy_buff_top": "enemy_red_buff", "enemy_buff_bot": "enemy_blue_buff"}


def test_the_lead_is_kills_and_towers():
    fu = fuser()
    for t in range(30, 36):
        fu.minimap(frame(t, sites={"enemy_mid_1": "down"}))
    s = fu.state(36.0, clean(36.0) | {"score": [7, 3]}, None, {})
    assert S.brief(s)["lead"] == {"kills": 4, "towers": 1} and S.brief(s)["towers_down"] == ["enemy_mid_1"]


def test_income_is_the_rises_of_unspent_gold_a_purchase_and_a_misread_are_not():
    fu = fuser()
    for g, gold in ((1.0, 300), (2.0, 50), (2.5, 60), (30.0, 250), (30.5, 88868), (31.0, 260)):  # the start, a purchase, a trickle, a stretch unread, a misread and back
        fu.income.read(g, gold)
    early = fu.state(51.0, clean(51.0, gold=260), None, {})
    assert early.derived["income"] == {"earned": 500} and S.brief(early)["me"]["earned"] == 500  # 300 held at the start, +10, +190; no rate before a minute is up
    for g, gold in ((61.0, 400), (62.0, 100), (62.5, 130), (62.5, None)):
        fu.income.read(g, gold)
    s = fu.state(82.5, clean(82.5, gold=130), None, {})
    assert s.derived["income"] == {"earned": 670, "per_min": 643, "last_min": 360}  # the 10 of second 2.5 is a minute old
    assert S.brief(s)["me"] | {"hero": 0, "pos": 0} == {"hero": 0, "pos": 0, "kda": [0, 0, 0], "gold": 130, "alive": True, "earned": 670, "gold_per_min": 643, "gold_last_min": 360}
    late = fuser()  # a video that joins the game at 3:20: what he made before is not known, and a sum from here would read as a poor game
    for g, gold in ((200.0, 900), (230.0, 1300), (290.0, 1500)):
        late.income.read(g, gold)
    s = late.state(310.0, clean(310.0, gold=1500), None, {})
    assert s.derived["income"] == {"earned": 1500, "since_s": 200.0, "last_min": 200} and "earned" not in S.brief(s)["me"] and "gold_per_min" not in S.brief(s)["me"]


def test_a_countdown_is_believed_once_it_ticks_down_with_the_clock():
    c = S.Countdown()
    for g in range(10, 16):  # a mark read as the same number for seconds on end is no countdown
        c.read(6, float(g))
    assert c.line is None and c.left(20.0) is None
    c.read(30, 20.0)
    c.read(29, 21.0)
    assert c.left(25.0) == 25.0
    c.read(7, 23.0)  # 27 read without its first digit, twice: the running countdown stands
    c.read(6, 24.0)
    assert c.left(25.0) == 25.0
    c.read(25, 25.0)
    assert c.line == (25, 25.0)
    for g, n in ((26.0, 60), (27.0, 59), (28.0, 58)):  # a new countdown takes three readings to replace a running one
        assert c.left(g) < 30
        c.read(n, g)
    assert c.left(30.0) == 56.0
    late = S.Countdown()
    late.read(15, 100.0)
    late.read(13, 102.0)  # two seconds on and two lower: the same countdown
    assert late.left(105.0) == 10.0


def test_the_players_kill_shows_in_score_and_kda_and_is_one_event():
    fu = fuser()
    fu.hud_change({"match": 1, "t": 50.0, "game_s": 30.0, "field": "score", "from": [0, 0], "to": [1, 0]})
    fu.hud_change({"match": 1, "t": 50.5, "game_s": 30.5, "field": "kda", "from": [0, 0, 0], "to": [1, 0, 0]})
    fu.hud_change({"match": 1, "t": 70.0, "game_s": 50.0, "field": "score", "from": [1, 0], "to": [2, 1]})
    fu.hud_change({"match": 1, "t": 70.0, "game_s": 50.0, "field": "kda", "from": [1, 0, 0], "to": [1, 1, 1]})
    s = fu.state(71.0, clean(71.0, score=[2, 1], kda=[1, 1, 1]), None, {})
    got = [(e.type, e.team, e.actors, e.victim, e.sources) for e in s.recent_events]
    assert got == [
        (EventType.KILL, Team.ALLY, [0], None, ["hud.score", "hud.kda"]),
        (EventType.KILL, Team.ALLY, [], None, ["hud.score"]),
        (EventType.KILL, Team.ENEMY, [], 0, ["hud.score", "hud.kda"]),
        (EventType.ASSIST, Team.ALLY, [0], None, ["hud.kda"]),
    ]
    assert (s.score.ally_kills.v, s.score.enemy_kills.v, s.heroes[0].kda.v) == (2, 1, (1, 1, 1))


def test_the_player_is_dead_until_the_respawn_countdown_runs_out_and_minion_dots_give_a_lane_front():
    fu = fuser()
    fu.minimap(frame(60, lanes={"mid": {"ally": [0.30, 0.42], "enemy": [0.50]}, "top": {"ally": [], "enemy": []}}))
    s = fu.state(61.0, clean(61.0), (58.0, 20.0), {"zone1": 4.0})
    me = s.heroes[0]
    assert me.alive.v is False and me.respawn_in_s.v == 17.0 and s.derived["cooldowns_s"] == {"zone1": 4.0}
    (lane,) = s.map.lanes
    assert (lane.lane, lane.front.v, lane.ally_minions.v, lane.enemy_minions.v) == ("mid", 0.46, 2, 1)
    assert fu.state(70.0, clean(70.0), None, {}).map.lanes == []  # dots that old say nothing


def test_a_state_holds_nothing_from_after_its_moment(tmp_path, monkeypatch):
    monkeypatch.setattr(library, "VIDEOS", tmp_path)

    def video(vid: str, seconds: int) -> None:
        (tmp_path / vid).mkdir()
        meta = VideoMeta(id=vid, kind=VideoKind.PRO_POV, title="t", source=Source(type="file", uri="x.mp4"), added_at=datetime(2026, 12, 16))
        meta.stages["roster"] = StageRecord(done_at=datetime(2026, 12, 16), outputs=ROSTER)
        library.save(meta)
        hud = {"fps": 2.0, "frames": [{"t": k / 2, "clean": clean(k / 2, score=[1 if k >= 60 else 0, 0], gold=300 + k)} for k in range(40, seconds * 2)], "changes": [{"match": 1, "t": 30.0, "game_s": 10.0, "field": "score", "from": [0, 0], "to": [1, 0]}]}
        mm = {"frames": [frame(t, [hero("enemy", "李信", 0.5 + t / 500, 0.5)], sites={"enemy_mid_1": "down" if t >= 33 else "up"}) for t in range(20, seconds)]}
        (tmp_path / vid / "hud.json").write_text(json.dumps(hud))
        (tmp_path / vid / "minimap.json").write_text(json.dumps(mm))

    video("pov_long", 60)
    video("pov_short", 36)  # the same game, cut off at 36 s
    long, short = S.build("pov_long"), S.build("pov_short")
    assert len(short) == 16 and len(long) == 40

    def same(a, b) -> bool:
        return a.model_dump(exclude={"video_id"}) == b.model_dump(exclude={"video_id"})

    assert all(same(a, b) for a, b in zip(long, short, strict=False))
    assert short[-1].map.towers[0].alive.v is True and long[-1].map.towers[0].alive.v is False  # the fall is known from 37 s on
    assert S.brief(long[-1])["towers_down"] == ["enemy_mid_1"] and S.brief(long[12])["last_minute"] == ["0:10 ally kill"]
    assert S.at(long, 25.0).video_time_s == 45.0
    assert (short[-1].derived["income"], long[-1].derived["income"]) == ({"earned": 370}, {"earned": 418})  # every reading up to the state's moment, and none after


def test_a_fight_around_the_player_says_who_stands_before_him_who_is_nearest_and_who_is_out_of_sight():
    put = lambda team, name, far: hero(team, name, S._along("mid", far)[0], 1 - S._along("mid", far)[1])  # noqa: E731
    roster = {"ally": ["莱西奥", "瑶", "关羽"], "enemy": ["海月", "露娜", "亚连"], "me": "莱西奥"}

    def around(*heroes) -> dict:
        fu = S.Fuser("v", 1, roster, SITES, KINDS)
        for t in range(100, 104):
            fu.minimap(frame(float(t), [put("self", "莱西奥", 0.40), *heroes]))
        return S.brief(fu.state(103.0, clean(103.0), None, {}))

    b = around(put("ally", "瑶", 0.45), put("ally", "关羽", 0.36), put("enemy", "海月", 0.50), put("enemy", "露娜", 0.53))
    f = b["fight"]
    assert (f["allies"], f["enemies"]) == (3, 2)  # the player counted
    assert f["front"] == [{"hero": "瑶", "class": ["辅助", "法师"]}]  # between him and them; the one behind him is not listed
    assert [(x["hero"], x["walk_s"]) for x in f["enemies_near"]] == [("海月", round(math.dist(S._along("mid", 0.40), S._along("mid", 0.50)) / S.WALK)), ("露娜", round(math.dist(S._along("mid", 0.40), S._along("mid", 0.53)) / S.WALK))]  # the nearest first
    assert f["enemies_near"][1]["class"] == ["刺客", "法师"] and f["unseen"] == [{"hero": "亚连", "class": ["战士", "坦克"]}]  # alive and never seen: he can come from any side
    assert around(put("ally", "关羽", 0.36), put("ally", "瑶", 0.34), put("enemy", "海月", 0.50), put("enemy", "露娜", 0.53))["fight"]["front"] == []  # both behind him: he is the foremost
    assert "fight" not in around(put("ally", "瑶", 0.45), put("enemy", "海月", 0.50), put("enemy", "露娜", 0.53))  # two against two is a lane, not a team fight
    assert "fight" not in around(put("ally", "瑶", 0.45), put("ally", "关羽", 0.36), put("enemy", "海月", 0.50), put("enemy", "露娜", 0.95))  # the second enemy is across the map
