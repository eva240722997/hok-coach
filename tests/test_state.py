import json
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
