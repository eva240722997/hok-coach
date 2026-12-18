from hok.coach import agent as A
from hok.coach import judge as J
from hok.schema.state import Event, EventType

CAMP = (0.30, 0.30)


def state(g: int) -> dict:
    """The player stands at the camp for a minute, then walks off to the right; an enemy is beside him from 0:20, a teammate too from 0:40."""
    x = 0.30 if g < 60 else round(0.30 + (g - 60) * 0.02, 3)
    near = {"allies": ["瑶"] if g >= 40 else [], "enemies": ["李信"] if g >= 20 else []}
    return {"t": 20.0 + g, "g": float(g), "m": "1", "s": {"game_time": A.clock(g), "me": {"hero": "澜", "pos": [x, 0.30], "zone": "camp" if g < 60 else "road"}, "allies": [], "enemies": [], "near_me": near}}


def record() -> J.Record:
    events = [
        Event(type=EventType.CAMP_TAKEN, game_time_s=12.0, video_time_s=32.0, detail={"camp": "ally_camp_1"}),
        Event(type=EventType.CAMP_TAKEN, game_time_s=14.0, video_time_s=34.0, detail={"camp": "enemy_camp_1"}),  # across the map: not his
        Event(type=EventType.KILL, game_time_s=48.0, video_time_s=68.0, actors=[0], victim=5),
        Event(type=EventType.KILL, game_time_s=50.0, video_time_s=70.0, actors=[1], victim=6),  # a teammate's
        Event(type=EventType.KILL, game_time_s=88.0, video_time_s=108.0, actors=[5], victim=0),
    ]
    game = A.Game("pov_00000000", "jungle", "澜", ["瑶"], ["李信"], [state(g) for g in range(0, 120)])
    return J.Record(game, events, [(11.0, 60), (12.0, 70), (48.0, 200), (70.0, 30)], 0, {"ally_camp_1": CAMP, "enemy_camp_1": (0.80, 0.80)})


class Scripted:
    """A coach that answers from a script, by game time."""

    def __init__(self, calls: dict[int, str | None]):
        self.calls, self.spans = calls, []

    def tick(self, game, t, said, span_s, mode):
        g = int(t - 20)
        self.spans.append(span_s)
        call = self.calls.get(g, "")
        if call is None:
            return {"error": "rate_limit", "message": "限流"}
        return {"speak": bool(call), "fact": "", "call": call, "read": "", "cost_usd": 0.01, "cards": []}


def test_what_the_player_did_in_the_half_minute_after_a_moment():
    a = J.after(record(), 10.0)
    assert a == {"zones": ["camp", "camp", "camp", "camp"], "took": [{"in_s": 2, "what": "ally_camp_1"}], "gold": 130}  # the camp beside him, not the one across the map; gold after the moment only
    a = J.after(record(), 45.0)
    assert a["took"] == [{"in_s": 3, "what": "kill"}] and a["zones"] == ["camp", "camp", "road", "road"] and a["gold"] == 230  # his own kill, not his teammate's
    assert J.after(record(), 80.0)["took"] == [{"in_s": 8, "what": "death"}]


def test_a_run_asks_every_step_and_the_judge_counts_the_calls_that_would_have_cost_him():
    coach = Scripted({10: "收脚边小野", 20: "撤回自家野区", 30: "撤回自家野区收小野", 40: "别追，回去刷野", 60: "撤回自家野区", 80: "", 90: "去打蓝"})
    rows = list(J.run(record(), 10.0, 90.0, 10.0, A.MODES["gold"], coach))
    assert [r["clock"] for r in rows] == ["0:10", "0:20", "0:30", "0:40", "0:50", "1:00", "1:10", "1:20", "1:30"] and set(coach.spans) == {10.0}
    assert J.line(rows[3]) == "0:40 [camp] 别追，回去刷野  | then camp > camp > camp > road | +8s kill | +230 gold in 30 s"  # the gold of the kill and of the half minute's last second
    assert J.line(rows[4]).startswith("0:50 [camp] —")
    n = J.tally(rows)
    assert (n["asks"], n["calls"], n["cost_usd"]) == (9, 6, 0.09)
    assert (n["away_even"], n["then_kill"]) == (4, 3)  # 0:20 and 0:30 at one against one, 0:40 and 1:00 at two against one; his kill at 0:48 is within 30 s of the first three
    assert n["repeats"] == 1 and n["warned"] == 0  # 0:30 says 0:20 again
    assert (n["wave"], n["to_lane"], n["held"]) == (0, 0, 0)
    assert n["died_unwarned"] == 1  # he died 8 s after 1:20, and neither that question nor the one before sent him away
    assert J.total([n, n])["away_even"] == 8 and "sent away from enemies beside him when not outnumbered: 4 (he stayed and made a kill: 3)" in J.summary(n)


def test_a_run_stops_after_three_failed_questions_and_they_are_not_counted():
    rows = list(J.run(record(), 10.0, 90.0, 10.0, A.MODES["gold"], Scripted({10: "去打蓝", 20: None, 30: None, 40: None})))
    assert [r["out"].get("error") for r in rows] == [None, "rate_limit", "rate_limit", "rate_limit"] and J.line(rows[1]).startswith("0:20 [camp] ERROR rate_limit")
    assert J.tally(rows)["asks"] == 1

    class Broke:
        def tick(self, *a, **kw):
            return {"error": "credits", "message": "余额用完了"}

    assert len(list(J.run(record(), 10.0, 90.0, 10.0, A.MODES["gold"], Broke()))) == 1  # no credit: asking again changes nothing


def test_the_judge_counts_calls_of_the_wave_calls_back_to_a_lane_and_calls_held_back():
    rows = [
        {"out": {"speak": True, "fact": "下一波兵 10 秒后到", "call": "回发育路清线", "cost_usd": 0.0}, "near": {}, "after": {"took": []}},
        {"out": {"speak": True, "fact": "三打三", "call": "退到关羽身后输出", "cost_usd": 0.0}, "near": {"allies": ["关羽", "瑶"], "enemies": ["李信", "海月", "露娜"]}, "after": {"took": []}},
        {"out": {"speak": False, "fact": "", "call": "", "held": "quiet", "unsaid": "清完中线去河道", "cost_usd": 0.0}, "near": {}, "after": {"took": []}},
    ]
    n = J.tally(rows)
    assert (n["asks"], n["calls"], n["wave"], n["to_lane"], n["held"]) == (3, 2, 1, 1, 1)  # what was held back is not counted as said
    assert n["away_even"] == 0  # a place to stand in the fight is not a call to leave it
    assert "2 calls in 3 questions ($0.00), 1 more held back; of the wave: 1; back to a lane: 1;" in J.summary(n)
