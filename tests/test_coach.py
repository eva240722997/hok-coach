from datetime import UTC, datetime
import json

import anthropic
import httpx2
import openai
import pytest

from hok.coach import agent as A
from hok.coach import knowledge as K
from hok.knowledge import playbook as P
from hok.schema.knowledge import Card, Evidence


def card(i: str, **kw) -> Card:
    ev = [Evidence(video_id="teach_a", t_start_s=83.4, t_end_s=90.0, quote="大龙刷新前三十秒要先清线")]
    return Card(id=i, title=f"标题{i}", kind=kw.pop("kind", "rule"), situation="大龙快刷新", advice="先清线再去河道", rationale=kw.pop("rationale", "有线权才打得了龙"), evidence=ev, **kw)


@pytest.fixture
def guide(monkeypatch, tmp_path):
    """A knowledge base of four cards: two general, one for 澜, one for 镜."""
    found = {"a-01": card("a-01"), "a-02": card("a-02", rationale=""), "a-03": card("a-03", heroes=["澜"]), "a-04": card("a-04", heroes=["镜"])}
    for name in ("jungle", "general"):
        (tmp_path / f"{name}.outline.txt").write_text("")
    monkeypatch.setattr(P, "BOOKS", tmp_path)
    monkeypatch.setattr(P, "outline", lambda role: P.parse({"jungle": "title: 打野手册\nsources: jungle\n## 一、节奏\n> 两位教练说法不同\na-01 a-02\n## 英雄\na-03\na-04\n", "general": "title: 通用\nsources: all_roles\n## 空\n"}[role]))
    monkeypatch.setattr(P, "pool", lambda sources: (found, []))
    monkeypatch.setattr(P.library, "load", lambda v: (_ for _ in ()).throw(FileNotFoundError(v)))
    K.forget()
    yield found
    K.forget()


def brief(g: int, enemy_x: float) -> dict:
    return {
        "game_time": A.clock(g),
        "score": {"ally": 1, "enemy": 0},
        "me": {"hero": "澜", "pos": [0.3, 0.3], "zone": "own_side_bot"},
        "allies": [{"hero": "瑶", "pos": [0.2, 0.2]}],
        "enemies": [{"hero": "李信", "role": "mid", "pos": [enemy_x, 0.5], "zone": "mid_lane"}],
        "last_minute": ["0:10 enemy kill"],
        "near_me": {"allies": ["瑶"], "enemies": []},
        "fight": {"allies": 3, "enemies": 2, "front": [], "enemies_near": [], "unseen": []},
        "watch": [{"hero": "李信", "role": "mid", "zone": "mid_lane", "walk_to_me_s": 7}],
        "farm": [{"what": "ally_red_buff", "walk_s": 2}, {"what": "ally_camp_1", "walk_s": 3}, {"what": "enemy_blue_buff", "walk_s": 9}],
        "wave": {"left_s_ago": 5, "next_in_s": 28, "at_mid_lane_in_s": 13},
        "camps_back_est_s": {"ally_camp_2": 40.0},
        "marker": f"state-of-{g}",
    }


def game() -> A.Game:
    return A.Game("pov_00000000", "jungle", "澜", ["瑶"], ["李信"], [{"t": 20.0 + g, "g": float(g), "m": "1", "s": brief(g, round(0.5 + g / 1000, 3))} for g in range(0, 120)])


def test_a_buff_is_the_junglers_a_laner_is_not_shown_one_among_his_sources_of_gold_before_six_thirty(guide):
    told = lambda g: [x["what"] for x in json.loads(A.turn(g, len(g.states) - 1, []).splitlines()[-1])["farm"]]  # noqa: E731
    jungler, laner = game(), game()
    laner.role = "mid"
    assert told(jungler) == ["ally_red_buff", "ally_camp_1", "enemy_blue_buff"]  # his own
    assert told(laner) == ["ally_camp_1"]  # the player's word: a mid laner or marksman takes only small camps early
    late = A.Game("pov_00000000", "farm", "后羿", ["瑶"], ["李信"], [{"t": 20.0 + g, "g": float(g), "m": "1", "s": brief(g, 0.5)} for g in range(380, 400)])
    assert told(late) == ["ally_red_buff", "ally_camp_1", "enemy_blue_buff"] and A.LANER_BUFF_S == 390  # from 6:30 they are listed again: the rules have him take one only if the jungler leaves it
    for words in ("# 对面中路和打野在哪（报点）", "# 打什么野看位置", "# 进不进对面野区", "# 防御塔保护（4:00 之前）", "walk_to_me_s", "towers_protected_s"):
        assert words in A.RULES


def test_the_guide_is_one_line_a_point_opens_with_the_players_hero_and_leaves_out_other_heroes(guide):
    text, index = K.digest("jungle", "澜")
    assert text.splitlines()[:7] == ["# 这一局的英雄：澜", "", "（教学视频里专讲澜的卡片，1 张，按讲的是什么分好了。）", "", "## 对线、清线和刷野", "[a-03] 标题a-03｜英雄：澜｜何时：大龙快刷新｜做：先清线再去河道｜因：有线权才打得了龙", ""]
    assert text.splitlines()[7:12] == ["# 打野手册", "", "## 一、节奏", "（两位教练说法不同）", "[a-01] 标题a-01｜何时：大龙快刷新｜做：先清线再去河道｜因：有线权才打得了龙（同一点：a-02）"]
    assert text.count("[a-03]") == 1 and "## 英雄" not in text  # his cards are in his own section, and nowhere twice
    assert "a-04" not in text and sorted(index) == ["a-01", "a-02", "a-03"]
    assert K.digest("jungle", "澜")[0] == text  # the same text every time: the model's cache of it holds
    assert "a-03" not in K.digest("jungle", None)[0] and K.digest("jungle", None)[0].startswith("# 打野手册")
    assert K.digest("jungle", "刘备")[0] == K.digest("jungle", None)[0]  # a hero no video has taught has no section
    assert (K.hero_cards("jungle", "澜"), K.hero_cards("jungle", "刘备"), K.hero_cards("jungle", None)) == ({"对线、清线和刷野": 1}, {}, {})
    assert K.taught() == {"澜": {"对线、清线和刷野": 1}, "镜": {"对线、清线和刷野": 1}}
    assert K.shown(index["a-01"]) == {"id": "a-01", "title": "标题a-01", "advice": "先清线再去河道", "quote": "大龙刷新前三十秒要先清线", "by": "teach_a", "link": ""}


def test_a_heros_section_draws_on_every_guide_and_files_each_card_under_what_it_is_about(guide, monkeypatch, tmp_path):
    found = {
        "b-01": card("b-01", heroes=["影"], roles=["clash"], kind="mechanic"),
        "b-02": card("b-02", heroes=["影"], vs_heroes=["关羽"]),
        "b-03": card("b-03", heroes=["影"], macro_actions=["team_fight", "protect_carry"]),
        "b-04": card("b-04", heroes=["影"]),
        "b-05": card("b-05", heroes=["影"]),
        "b-06": card("b-06"),
    }
    found["b-01"].title, found["b-01"].situation, found["b-01"].advice = "一技能接大招", "技能都好了", "先一技能再开大"
    found["b-03"].title, found["b-03"].situation, found["b-03"].advice = "团战从侧面进", "对面后排没人保", "绕到侧面再进场"
    found["b-04"].title, found["b-04"].situation, found["b-04"].advice = "逆风先做布甲鞋", "被压制", "把鞋子补出来"
    (tmp_path / "clash.outline.txt").write_text("")
    outlines = {"jungle": "title: 打野手册\nsources: jungle\n## 一、节奏\nb-06 b-04\n", "clash": "title: 对抗路手册\nsources: clash\n## 英雄：影\nb-01\nb-02\nb-03\n## 不收录\nb-05 : 只是这一局的临场反应\n", "general": "title: 通用\nsources: all_roles\n## 空\n"}
    monkeypatch.setattr(P, "outline", lambda role: P.parse(outlines[role]))
    monkeypatch.setattr(P, "pool", lambda sources: (found, []))
    K.forget()
    text, index = K.digest("jungle", "影")
    section = text.split("# 打野手册")[0].splitlines()
    assert [x for x in section if x.startswith("#")] == ["# 这一局的英雄：影", "## 技能和连招", "## 团战和站位", "## 出装和铭文", "## 对位"]  # the headings sort the cards, in one order
    assert section[section.index("## 技能和连招") + 1].startswith("[b-01] 一技能接大招｜位置：对抗路｜英雄：影｜")  # taught on another lane, and said so
    assert section[section.index("## 出装和铭文") + 1].startswith("[b-04] 逆风先做布甲鞋｜英雄：影｜")  # from his own role's guide, wherever it was placed there
    assert "b-05" not in text and "b-05" not in index  # what an outline left out stays out
    assert "[b-06] 标题b-06" in text.split("# 打野手册")[1] and "b-04" not in text.split("# 打野手册")[1]  # the point's other card stays in its chapter, his own went to his section
    assert K.hero_cards("jungle", "影") == {"技能和连招": 1, "团战和站位": 1, "出装和铭文": 1, "对位": 1} == K.hero_cards("clash", "影")
    assert [K.topic(found[i]) for i in ("b-01", "b-02", "b-03", "b-04", "b-06")] == ["技能和连招", "对位", "团战和站位", "出装和铭文", "对线、清线和刷野"]
    assert K.topic(card("c-01", rationale="x").model_copy(update={"title": "别急", "situation": "任何时候", "advice": "看小地图"})) == "其它"
    plain = lambda **kw: card("c-02", **{k: v for k, v in kw.items() if k in ("kind", "macro_actions", "vs_heroes")}).model_copy(update={"title": kw.get("title", "别急"), "situation": "任何时候", "advice": kw.get("advice", "看小地图")})  # noqa: E731
    assert K.topic(plain(macro_actions=["farm_own_jungle"])) == K.topic(plain(advice="刷野先打蓝")) == K.LANE == "对线、清线和刷野"  # a jungler's lane is his camps
    assert K.topic(plain(advice="空放普攻探草")) == "技能和连招"  # a basic attack is part of a combo
    assert K.topic(plain(kind="mechanic", advice="刷野或者打架时卡普攻抬手接技能", macro_actions=["farm_own_jungle"])) == "技能和连招"  # how to press the keys while clearing is a skill
    assert K.about_gear(plain(advice="直接预购魔女")) and K.about_gear(plain(title="出装：反甲")) and not K.about_gear(plain(advice="出反甲"))  # an item's name alone is not known: the card says 出装
    assert K.topic(plain(title="出装：反甲", vs_heroes=["澜"])) == "对位" and K.about_gear(plain(title="出装：反甲", vs_heroes=["澜"]))  # against one hero, and still about gear


def test_a_preset_is_a_hero_of_the_players_own_list_on_his_role(guide, monkeypatch, tmp_path):
    (tmp_path / "kb").mkdir()
    (tmp_path / "kb" / "player.yaml").write_text("heroes:\n  jungle: [澜, 刘备]\n  mid: [妲己]\n  support: [瑶]\n", encoding="utf-8")
    monkeypatch.setattr(K, "ROOT", tmp_path)
    K.forget()
    assert K.pools() == {"jungle": ("澜", "刘备"), "mid": ("妲己",)}  # a role the coach has no name for is not one
    assert K.presets() == [
        {"key": "jungle:澜", "role": "jungle", "hero": "澜", "name": "打野 澜", "cards": 1, "topics": {"对线、清线和刷野": 1}},
        {"key": "jungle:刘备", "role": "jungle", "hero": "刘备", "name": "打野 刘备", "cards": 0, "topics": {}},  # offered all the same, and said to have no cards
        {"key": "mid:妲己", "role": "mid", "hero": "妲己", "name": "中路 妲己", "cards": 0, "topics": {}},
    ]
    assert (A.role_of("刘备"), A.role_of("妲己"), A.role_of("瑶"), A.role_of(None)) == ("jungle", "mid", None, None)


def test_the_coach_is_told_what_it_knows_of_the_heros_own_and_teaches_the_hero_the_player_names(guide):
    g = game()
    first = A.turn(g, 10, []).splitlines()[0]
    assert first.startswith("对局：玩家用澜（打野，刺客）。知识库里专讲澜的卡片有 1 张，在最前面“这一局的英雄”一节（对线、清线和刷野 1）。我方：")
    named = A.Game("pov_00000000", "jungle", "刘备", ["瑶"], ["李信"], g.states, seen="澜")  # the page's preset says 刘备, the screen showed 澜
    told = A.turn(named, 10, []).splitlines()
    assert told[0].startswith("对局：玩家用刘备（打野，战士）。知识库里还没有专讲刘备的卡片：按打野的手册教，他的技能、连招、出装不要讲。我方：瑶（辅助/法师）、刘备（战士）。")
    assert told[1] == "战局里 me.hero 写的是画面上读到的澜；玩家说他用的是刘备，按刘备教。"
    assert "me.hero 写的是" not in A.turn(g, 10, []) and g.seen == "澜"  # nothing to explain when the two agree
    fixed, _ = A.Coach(client=object()).parts(named, 10, [])
    assert "# 这一局的英雄" not in fixed.split(A.KB_HEAD)[1] and "# 按这个英雄教" in A.RULES and "“这一局的英雄”" in A.RULES  # the rules name the section by its own heading
    assert A.Coach(client=object()).parts(g, 10, [])[0].split(A.KB_HEAD)[1].startswith(f"# {K.HERO_HEAD}：澜\n")


def test_dead_and_not_yet_spoken_to_the_coach_is_asked_about_the_heros_items_each_card_once_a_game(guide, monkeypatch):
    found = {"g-01": card("g-01", heroes=["澜"]), "g-02": card("g-02", heroes=["澜"]), "g-03": card("g-03", heroes=["澜"]), "g-04": card("g-04"), "g-05": card("g-05", heroes=["澜"], vs_heroes=["镜"])}
    for i, advice in (("g-01", "逆风先把鞋做出来"), ("g-02", "后期做出保命装"), ("g-05", "对上他先做出反甲")):
        found[i].advice = advice
    monkeypatch.setattr(P, "outline", lambda role: P.parse({"jungle": "title: 打野手册\nsources: jungle\n## 英雄：澜\ng-01\ng-02\ng-03\ng-05\n## 节奏\ng-04\n", "general": "title: 通用\nsources: all_roles\n## 空\n"}[role]))
    monkeypatch.setattr(P, "pool", lambda sources: (found, []))
    K.forget()
    g = game()
    for x in g.states[50:70]:  # dead from 0:50 to 1:09
        x["s"] = x["s"] | {"me": x["s"]["me"] | {"alive": False, "respawn_in_s": 20}}
    asked = "玩家阵亡了，这是他这一局里能安心买装备的空档。“这一局的英雄”一节里讲出装和铭文的卡片：g-01 g-02。按规则里“按这个英雄教”一节逐张看条件，对得上的这一次就说。"
    assert A.shopping(g, 55, []) == asked and A.turn(g, 55, []).endswith("\n\n" + asked)  # the last thing the coach reads
    assert A.shopping(g, 55, [A.Said(20.0, "去河道")]) == asked  # what was said before he died does not count
    assert A.shopping(g, 55, [A.Said(52.0, "复活后跟队友走")]) == ""  # told something since he died: once is enough
    assert A.shopping(g, 55, [A.Said(52.0, "讲解", stage="lane")]) == asked  # a briefing is not a call
    assert A.shopping(g, 55, [A.Said(20.0, "先把鞋做出来", cards=("g-01", "g-04"))]).startswith("玩家阵亡了") and "卡片：g-02。" in A.shopping(g, 55, [A.Said(20.0, "先把鞋做出来", cards=("g-01", "g-04"))])
    assert A.shopping(g, 55, [A.Said(20.0, "先把鞋做出来", cards=("g-01", "g-04"))]).endswith("这一局已经讲过、不要再讲的：g-01。")
    assert A.shopping(g, 55, [A.Said(10.0, "x", cards=("g-01",)), A.Said(20.0, "y", cards=("g-02",))]) == ""  # every item card has been used this game
    assert A.shopping(g, 40, []) == "" and A.shopping(g, 75, []) == ""  # alive: no shop to stand in
    assert A.shopping(A.Game("pov_00000000", "jungle", "镜", [], [], g.states), 55, []) == ""  # a hero with no card about items
    against = A.Game("pov_00000000", "jungle", "澜", ["瑶"], ["李信", "镜"], g.states)
    assert K.topic(found["g-05"]) == "对位" and "卡片：g-01 g-02 g-05。" in A.shopping(against, 55, [])  # an item against one enemy hero is asked about in a game that has him, and only there
    assert "玩家阵亡了，这是他这一局里能安心买装备的空档" in A.RULES and K.GEAR in K.TOPICS  # the rules explain the request by its own words
    assert all(f"“{t}”" in A.RULES for t in K.TOPICS[:-1])  # ...and name every heading of a hero's section as it is printed


def test_the_coach_is_told_every_second_since_it_last_asked_never_after(guide):
    g = game()
    i = g.at(80.0)  # video second 80 is game second 60
    said = [A.Said(30.0, "去河道"), A.Said(59.0, "回来清线"), A.Said(75.0, "这句还没说")]
    text = A.turn(g, i, said)
    rows = [json.loads(x) for x in text.splitlines() if x.startswith("{")]
    assert "游戏时间 0:56 到 1:00 每一秒的战局（5 行，最后一行是现在）" in text and [r["game_time"] for r in rows] == ["0:56", "0:57", "0:58", "0:59", "1:00"]
    assert [r["enemies"][0]["pos"][0] for r in rows] == [0.556, 0.557, 0.558, 0.559, 0.56]  # each second in full, so the way a hero moves can be read
    assert ["last_minute" in r for r in rows] == [False, False, False, False, True]  # the same list from row to row: once
    assert all([k in r for r in rows] == [False, False, False, False, True] for k in A.NOW_ONLY)  # what is worked out for the player is about now
    assert "state-of-61" not in text and "这句还没说" not in text
    assert "- 0:30 去河道" in text and "（上一句是 1 秒前说的，不到 12 秒：除非是立刻要做的事（urgency 为 now），这一次不要开口）" in text
    assert "（上一句是 30 秒前说的）" in A.turn(g, i, said[:1])  # long enough ago: nothing is added
    assert "玩家用澜（打野，刺客）。" in text and "我方：瑶（辅助/法师）、澜（刺客/战士）。敌方：李信（战士）。" in text  # each hero with his class from the game's own list
    assert "现在的阶段：对线期前半（0:30 到 2:00）。这个阶段还没有讲解。" in text and "这一次要写阶段讲解" not in text
    taught = A.turn(g, i, [A.Said(25.0, "先清线\n再去河道", "lane"), A.Said(59.0, "回来清线"), A.Said(5.0, "出门的要点", "open")], brief=A.stage_at(60.0))
    assert "这个阶段你讲过的要点：\n- 先清线\n- 再去河道\n" in taught and "出门的要点" not in taught  # the briefing of this stage, not of the one before
    assert "- 0:59 回来清线" in taught and "0:25" not in taught  # a briefing is not listed among the calls
    assert taught.endswith("这一次要写阶段讲解：「对线期前半（0:30 到 2:00）」。在 brief 里写这个阶段澜（打野）怎么打，最多 6 条，按规则里“阶段讲解”一节；提醒照常决定。")
    named = A.Game("pov_00000000", "jungle", "澜", ["瑶"], ["李信"], [{"t": 20.0, "g": 0.0, "m": "1", "s": brief(0, 0.5) | {"lane_names": {"top": "发育路", "bot": "对抗路"}, "river": {"小龙": {"pit": "river_top", "state": "away"}}}}])
    head = A.turn(named, 0, [])
    assert "这一局 top 那条边路是发育路，bot 那条是对抗路。" in head and "river_top 叫“发育路河道”，river_bot 叫“对抗路河道”" in head and head.count("；小龙在发育路河道。") == 1  # the two sides of the map by their lanes, never as upper and lower
    assert "lane_names" not in head and "上河道" not in head.split("每一秒的战局")[0]  # the same all game: said once, not on every row
    since = lambda t: [json.loads(x)["game_time"] for x in A.turn(g, i, [], t).splitlines() if x.startswith("{")]  # noqa: E731
    assert since(77.4) == ["0:58", "0:59", "1:00"] and since(80.0) == ["1:00"] and since(95.0) == ["1:00"]  # what came after the last question; never nothing, never the future
    assert len(since(0.0)) == A.SPAN_MAX_S  # and no more than a minute of it
    early = A.turn(g, g.at(21.0), [])
    assert "（2 行，最后一行是现在）" in early and "最近两分钟没有" in early
    two = A.Game("pov_00000000", "jungle", "澜", ["瑶"], ["李信"], [{"t": 20.0 + k, "g": float(k % 3), "m": str(k // 3), "s": brief(k % 3, 0.5)} for k in range(6)])
    assert two.since(4, 0.0) == 3  # a state of an earlier match is not read with this one
    assert g.at(5.0) is None and g.at_game(60.4) == 60


def fake(answer: dict | None = None, stop: str = "end_turn", status: int = 200):
    """The real SDK over a transport that answers from here: what it sends is kept in `sent`."""
    sent = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append((request, json.loads(request.content)))
        if status != 200:
            return httpx2.Response(status, json={"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}})
        content = [{"type": "thinking", "thinking": "", "signature": "s"}, {"type": "text", "text": json.dumps(answer, ensure_ascii=False)}]
        usage = {"input_tokens": 400, "output_tokens": 90, "cache_read_input_tokens": 30000, "cache_creation_input_tokens": 0}
        return httpx2.Response(200, json={"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": content, "stop_reason": stop, "stop_sequence": None, "usage": usage})

    client = anthropic.Anthropic(api_key="test", max_retries=0, http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)))
    return client, sent


def test_a_call_goes_out_cached_and_comes_back_checked(guide):
    client, sent = fake({"read": "小龙快刷新", "speak": True, "fact": "小龙 10 秒后刷新。", "call": "清完中线去下河道", "urgency": "soon", "cards": ["[a-01]", "a-01", "zz-99"]})
    said: list[A.Said] = [A.Said(100.0, "这句是之后说的")]
    out = A.Coach(client, model="claude-opus-5-5").tick(game(), 80.4, said, span_s=3.0)
    request, body = sent[0]
    assert request.url.path == "/v1/messages" and A.FALLBACK_BETA in request.headers["anthropic-beta"]
    assert body["model"] == "claude-opus-5-5" and body["fallbacks"] == "default" and "thinking" not in body
    assert body["output_config"]["effort"] == "low" and body["output_config"]["format"]["schema"]["required"] == ["read", "speak", "fact", "call", "urgency", "cards", "brief", "missing"]
    (system,) = body["system"]
    assert system["cache_control"] == {"type": "ephemeral"} and system["text"].startswith("你是《王者荣耀》的教练") and system["text"].endswith(K.digest("jungle", "澜")[0])
    assert "state-of-60" in body["messages"][0]["content"] and "state-of-61" not in json.dumps(body, ensure_ascii=False)
    assert "游戏时间 0:58 到 1:00 每一秒的战局（3 行" in body["messages"][0]["content"] and out["span"] == {"states": 3, "from_t": 78.0, "from_clock": "0:58"}  # the three seconds before 80.4
    assert (out["clock"], out["speak"], out["fact"], out["call"], out["urgency"]) == ("1:00", True, "小龙 10 秒后刷新", "清完中线去下河道", "soon")  # what happened, then what to do about it
    assert [c["id"] for c in out["cards"]] == ["a-01"] and out["unknown_cards"] == ["zz-99"]  # a card that is not in the guide is not shown as one
    assert out["usage"] == {"input": 400, "cache_read": 30000, "cache_write": 0, "output": 90} and out["cost_usd"] == round((400 * 4 + 90 * 20 + 30000 * 0.2) / 1e6, 5)
    assert said == [A.Said(60.0, "小龙 10 秒后刷新，清完中线去下河道", act="清完中线去下河道", cards=("a-01",))]  # what was said after this moment is forgotten on a jump back
    again = A.Coach(client, model="claude-opus-5-5").request(game(), game().at(81.0), said)
    assert again["system"] == [system] and "- 1:00 小龙 10 秒后刷新，清完中线去下河道" in again["messages"][0]["content"]


def test_a_stage_is_briefed_once_and_every_point_stands_on_a_card(guide):
    assert [A.stage_at(g).key for g in (0.0, 21.9, 22.0, 111.9, 112.0, 262.0, 569.0, 2000.0)] == ["open", "open", "lane", "lane", "lane2", "mid", "late", "close"]  # asked for a few seconds before the stage begins
    assert A.due(60.0, []).key == "lane" and A.due(60.0, [A.Said(25.0, "讲过了", "lane")]) is None and A.due(60.0, [A.Said(5.0, "出门的", "open")]).key == "lane"
    answer = {"read": "均势", "speak": False, "fact": "", "call": "", "urgency": "info", "cards": [], "missing": "澜一级学什么技能，知识库没有讲"}
    answer["brief"] = [{"text": "大龙刷新前先清线", "cards": ["[a-01]", "a-03"]}, {"text": "这句没有依据", "cards": []}, {"text": "这句的编号不在手册里", "cards": ["zz-9"]}]
    client, sent = fake(answer)
    coach, said = A.Coach(client, model="claude-opus-5-5"), []
    out = coach.tick(game(), 80.0, said)
    assert "这一次要写阶段讲解：「对线期前半（0:30 到 2:00）」" in sent[0][1]["messages"][0]["content"]
    assert out["brief"]["stage"] == "lane" and out["brief"]["missing"] == "澜一级学什么技能，知识库没有讲" and out["brief"]["dropped"] == 2  # a point with no card of the guide is not shown
    assert [(x["text"], [c["id"] for c in x["cards"]]) for x in out["brief"]["points"]] == [("大龙刷新前先清线", ["a-01", "a-03"])]
    assert said == [A.Said(60.0, "大龙刷新前先清线", "lane")] and out["speak"] is False
    later = coach.tick(game(), 85.0, said)
    assert "brief" not in later and "这一次要写阶段讲解" not in sent[1][1]["messages"][0]["content"]  # he has had it
    assert "这个阶段你讲过的要点：\n- 大龙刷新前先清线" in sent[1][1]["messages"][0]["content"]
    assert "brief" in coach.tick(game(), 70.0, said) and "这一次要写阶段讲解" in sent[2][1]["messages"][0]["content"]  # a jump back to before it: it was not said yet
    assert "brief" not in coach.tick(game(), 80.0, [], brief=False) and "brief" in coach.tick(game(), 90.0, said, brief=True)  # and the command line asks or not as it is told
    empty = A.Coach(fake(answer | {"brief": []})[0], model="claude-opus-5-5")
    none: list[A.Said] = []
    assert empty.tick(game(), 80.0, none)["brief"]["points"] == [] and none == []  # nothing written: asked again at the next tick


def test_the_gold_mode_adds_its_rules_and_opens_each_question_with_the_income(guide):
    g = game()
    for x in g.states:
        x["s"]["me"] |= {"gold": 120, "earned": 300 + 9 * int(x["g"])} | ({"gold_per_min": 840, "gold_last_min": 540} if x["g"] >= 60 else {})
    gold, i = A.MODES["gold"], g.at(110.0)  # game second 90
    assert A.mode_of("gold") is gold and A.mode_of(None) is A.STANDARD and A.mode_of("nonsense") is A.STANDARD and gold.gold_per_min == A.GOLD_TARGET == 1000
    plain, text = A.turn(g, i, []), A.turn(g, i, [], mode=gold)
    assert "刷钱" not in plain
    assert "模式：极速刷钱。刷钱进度（目标每分钟 1000）：现在 1:30，累计 1110，全局平均每分钟 840；按目标该有 1500，落后 390；最近一分钟赚了 540。" in text
    assert "刷钱进度（目标每分钟 1000）：现在 0:30，累计 570；按目标该有 500，领先 70。" in A.turn(g, g.at(50.0), [], mode=gold)  # no rate yet in the first minute
    assert A.progress({}, 90.0, 1000) == "刷钱进度（目标每分钟 1000）：这一刻没有读到玩家赚了多少。"
    assert "怎么刷钱最快，最多 6 条，按规则里“极速刷钱”和“阶段讲解”两节" in A.turn(g, i, [], brief=A.stage_at(90.0), mode=gold)
    coach = A.Coach(model="claude-opus-5-5")
    usual, fast = coach.parts(g, i, [])[0], coach.parts(g, i, [], mode=gold)[0]
    guide_text = K.digest("jungle", "澜")[0]
    assert usual == A.RULES + A.KB_HEAD + guide_text and fast == A.RULES + A.GOLD_RULES + A.KB_HEAD + guide_text and "# 这一局的模式：极速刷钱" in fast  # the mode's section sits with the rules, ahead of the guide: one cached text a mode
    client, sent = fake({"read": "最近一分钟 540，低于目标", "speak": True, "fact": "", "call": "清完去打蓝 buff", "urgency": "now", "cards": [], "brief": [], "missing": ""})
    out = A.Coach(client, model="claude-opus-5-5").tick(g, 110.0, [], brief=False, mode=gold)
    assert out["mode"] == "gold" and out["call"] == "清完去打蓝 buff" and sent[0][1]["system"][0]["text"] == fast and "刷钱进度" in sent[0][1]["messages"][0]["content"]
    assert A.Coach(client, model="claude-opus-5-5").tick(g, 110.0, [], brief=False)["mode"] == "coach" and sent[1][1]["system"][0]["text"] == usual


def test_silence_a_refusal_and_a_failed_sign_in_are_each_said_plainly(guide):
    said: list[A.Said] = []
    claude = lambda client: A.Coach(client, model="claude-opus-5-5")  # noqa: E731
    quiet = claude(fake({"read": "没有变化", "speak": True, "call": "  ", "urgency": "later", "cards": []})[0]).tick(game(), 80.0, said)
    assert (quiet["speak"], quiet["call"], quiet["urgency"], said) == (False, "", "info", [])
    assert claude(fake({}, stop="refusal")[0]).tick(game(), 80.0, said)["error"] == "refusal"
    assert claude(fake({"speak": True})[0]).tick(game(), 80.0, said)["error"] == "bad_answer"
    denied = claude(fake(status=401)[0]).tick(game(), 80.0, said)
    assert denied["error"] == "auth" and "ant auth login" in denied["message"] and denied["clock"] == "1:00"
    assert claude(fake({})[0]).tick(game(), 5.0, said)["error"] == "no_state"
    haiku = A.Coach(model="claude-haiku-5-5").request(game(), 60, [])
    assert "fallbacks" not in haiku and "betas" not in haiku  # that model has no server-side fallback


def fake_gpt(answer: dict | None = None, status: int = 200, state: str = "completed", refusal: bool = False):
    """The real OpenAI SDK over a transport that answers from here."""
    sent = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append((request, json.loads(request.content)))
        if status == 429:  # what OpenAI answers when an account's credit has run out: a rate limit's status, and no word of quota in the message
            return httpx2.Response(429, json={"error": {"message": "You have no credits remaining. Add credits to continue using the API.", "type": "insufficient_quota", "code": "credit_balance_exhausted"}})
        if status != 200:
            return httpx2.Response(status, json={"error": {"message": "Incorrect API key provided", "type": "invalid_request_error", "code": "invalid_api_key"}})
        part = {"type": "refusal", "refusal": "no"} if refusal else {"type": "output_text", "text": json.dumps(answer, ensure_ascii=False), "annotations": []}
        usage = {"input_tokens": 38000, "output_tokens": 70, "total_tokens": 38070, "input_tokens_details": {"cached_tokens": 36900, "cache_write_tokens": 1040}, "output_tokens_details": {"reasoning_tokens": 20}}
        body = {"id": "resp_1", "object": "response", "created_at": 1, "model": "gpt-6.2-sol", "status": state, "output": [{"id": "msg_1", "type": "message", "role": "assistant", "status": "completed", "content": [part]}], "usage": usage, "parallel_tool_calls": True, "tool_choice": "auto", "tools": []}
        return httpx2.Response(200, json=body)

    client = openai.OpenAI(api_key="test", max_retries=0, http_client=openai.DefaultHttpxClient(transport=httpx2.MockTransport(handler)))
    return client, sent


def test_a_gpt_model_is_asked_the_same_thing_through_its_own_sdk(guide):
    client, sent = fake_gpt({"read": "下河道大怪快刷新", "speak": True, "call": "清完中线去下河道", "urgency": "soon", "cards": ["a-03", "zz-99"]})
    said: list[A.Said] = []
    coach = A.Coach(client)  # the default model is a GPT one
    assert (coach.model, coach.provider, A.provider("claude-opus-5-5")) == ("gpt-6.2-sol", "openai", "anthropic")
    out = coach.tick(game(), 80.0, said)
    request, body = sent[0]
    assert request.url.path == "/v1/responses" and "instructions" not in body and body["store"] is False
    first, second = body["input"]  # the rules and guide lead as a message of their own: that is what the API caches
    assert first == {"role": "developer", "content": [{"type": "input_text", "text": A.RULES + A.KB_HEAD + K.digest("jungle", "澜")[0], "prompt_cache_breakpoint": {"mode": "explicit"}}]}
    assert body["prompt_cache_options"] == {"mode": "explicit"} and second["role"] == "user" and "state-of-60" in second["content"]  # the cache ends with the guide: the states of the moment are not written to it
    assert body["reasoning"] == {"effort": "low"} and body["text"]["format"] == {"type": "json_schema", "name": "coach_call", "schema": A.ANSWER, "strict": True}
    assert (out["call"], out["urgency"], [c["id"] for c in out["cards"]], out["unknown_cards"]) == ("清完中线去下河道", "soon", ["a-03"], ["zz-99"])
    assert out["usage"] == {"input": 60, "cache_read": 36900, "cache_write": 1040, "output": 70}  # what was read from the cache and written to it is inside input_tokens
    assert out["cost_usd"] == round((60 * 2 + 70 * 10 + 36900 * 0.1 + 1040 * 2.5) / 1e6, 5) and said == [A.Said(60.0, "清完中线去下河道", act="清完中线去下河道", cards=("a-03",))]  # with the cards of the guide it rested on, not the one that is no card
    assert coach.request(game(), 61, said)["prompt_cache_key"] == body["prompt_cache_key"]
    assert A.Coach(fake_gpt(refusal=True)[0]).tick(game(), 80.0, [])["error"] == "refusal"
    assert A.Coach(fake_gpt({"speak": True}, state="incomplete")[0]).tick(game(), 80.0, [])["message"] == "模型的回答读不出来（输出被截断）"
    denied = A.Coach(fake_gpt(status=401)[0]).tick(game(), 80.0, [])
    assert denied["error"] == "auth" and "OPENAI_API_KEY" in denied["message"]
    spent = A.Coach(fake_gpt(status=429)[0]).tick(game(), 80.0, [])
    assert spent["error"] == "credits" and "余额用完了" in spent["message"]  # not "asked too often": waiting does not bring credit back


def fake_deepseek(answer: dict | str | list | None = None, status: int = 200, finish: str = "stop"):
    """The OpenAI SDK pointed at DeepSeek, over a transport that answers from here. A list is one answer a request, the last one from then on."""
    sent = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append((request, json.loads(request.content)))
        if status != 200:
            return httpx2.Response(status, json={"error": {"message": "Insufficient Balance", "type": "unknown_error", "code": "invalid_request_error"}})
        said = answer[min(len(sent), len(answer)) - 1] if isinstance(answer, list) else answer
        text = said if isinstance(said, str) else json.dumps(said, ensure_ascii=False)
        usage = {"prompt_tokens": 45000, "completion_tokens": 300, "total_tokens": 45300, "prompt_cache_hit_tokens": 42000, "prompt_cache_miss_tokens": 3000, "prompt_tokens_details": {"cached_tokens": 42000}, "completion_tokens_details": {"reasoning_tokens": 200}}
        choice = {"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": text, "reasoning_content": "想了一下"}}
        return httpx2.Response(200, json={"id": "c1", "object": "chat.completion", "created": 1, "model": "deepseek-flash", "choices": [choice], "usage": usage})

    client = openai.OpenAI(api_key="test", base_url=A.DEEPSEEK_URL, max_retries=0, http_client=openai.DefaultHttpxClient(transport=httpx2.MockTransport(handler)))
    return client, sent


def test_a_deepseek_model_is_told_the_answers_fields_and_its_own_cache_is_counted(guide, monkeypatch):
    monkeypatch.setattr(A, "PEAK", {})  # the price of the moment is tested by itself below
    client, sent = fake_deepseek({"read": "下河道大怪快刷新", "speak": True, "call": "清完中线去下河道", "urgency": "soon"})  # no "cards": nothing holds it to the fields
    said: list[A.Said] = []
    coach = A.Coach(client, model="deepseek-flash")
    out = coach.tick(game(), 80.0, said)
    request, body = sent[0]
    assert coach.provider == "deepseek" and request.url == "https://api.deepseek.com/chat/completions"
    system, user = body["messages"]
    assert system == {"role": "system", "content": A.RULES + A.KB_HEAD + K.digest("jungle", "澜")[0] + A.shape()}  # the same text every call: what DeepSeek caches by itself
    assert user["role"] == "user" and "state-of-60" in user["content"]
    assert body["response_format"] == {"type": "json_object"} and body["reasoning_effort"] == "none" and body["max_tokens"] == A.DEEPSEEK_MAX_TOKENS  # no thinking unless it is asked for: with it a call does not fit in the tick
    assert (coach.effort, A.Coach(model="deepseek-flash", effort="low").effort, A.Coach().effort) == ("none", "low", "low")
    assert "json" in A.shape() and all(f"- {key}：" in A.shape() for key in A.ANSWER["properties"])  # its JSON mode wants the word and the fields in the prompt
    assert (out["call"], out["urgency"], out["cards"], said) == ("清完中线去下河道", "soon", [], [A.Said(60.0, "清完中线去下河道", act="清完中线去下河道")])
    assert out["usage"] == {"input": 3000, "cache_read": 42000, "cache_write": 0, "output": 300}
    assert out["cost_usd"] == round((3000 * 0.15 + 300 * 0.60 + 42000 * 0.003) / 1e6, 5)
    client, sent = fake_deepseek(["   ", {"speak": True, "call": "回城"}])  # it answers with spaces when it has no JSON: asked once more
    again = A.Coach(client, model="deepseek-flash").tick(game(), 80.0, [])
    assert (again["call"], again["asked"], len(sent)) == ("回城", 2, 2) and again["usage"] == {"input": 6000, "cache_read": 84000, "cache_write": 0, "output": 600}  # both askings are paid for
    client, sent = fake_deepseek("   ")
    lost = A.Coach(client, model="deepseek-flash").tick(game(), 80.0, [])
    assert (lost["error"], lost["raw"], len(sent)) == ("bad_answer", "   ", 2)  # and no third time
    quiet = A.Coach(fake_deepseek({"speak": False, "read": "正在打野"})[0], model="deepseek-flash").tick(game(), 80.0, [])
    assert (quiet["speak"], quiet["call"]) == (False, "") and "asked" not in quiet and "error" not in quiet  # the fields it left out are empty
    assert A.Coach(fake_deepseek(["[1]", '{"call": "回城"}'])[0], model="deepseek-flash").tick(game(), 80.0, [])["error"] == "bad_answer"  # JSON, and not an answer
    assert A.Coach(fake_deepseek({"speak": True}, finish="length")[0], model="deepseek-flash").tick(game(), 80.0, [])["message"] == "模型的回答读不出来（输出被截断）"
    broke = A.Coach(fake_deepseek(status=402)[0], model="deepseek-flash").tick(game(), 80.0, [])
    assert broke["error"] == "credits" and "DeepSeek" in broke["message"]
    denied = A.Coach(fake_deepseek(status=401)[0], model="deepseek-flash").tick(game(), 80.0, [])
    assert denied["error"] == "auth" and "DEEPSEEK_API_KEY" in denied["message"]


def test_deepseek_is_never_sent_another_providers_key_and_costs_double_at_its_peak_hours(guide, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-the-other-providers")
    out = A.Coach(model="deepseek-flash").tick(game(), 80.0, [])  # the SDK alone would have taken OPENAI_API_KEY
    assert out["error"] == "auth" and "DEEPSEEK_API_KEY" in out["message"] and not A.signed_in("deepseek-flash")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-its-own")
    assert A.signed_in("deepseek-flash") and A.Coach(model="deepseek-flash")._client().api_key == "sk-its-own"
    at = lambda day, hour: datetime(2026, 12, day, hour, 30, tzinfo=UTC)  # noqa: E731  the 17th is a Thursday
    off = (0.15, 0.60, 0.003, 0.15)
    assert A.price("deepseek-flash", at(17, 12)) == off and A.price("deepseek-flash", at(17, 4)) == off and A.price("deepseek-flash", at(19, 2)) == off  # midday, between the two peaks, a Saturday
    assert A.price("deepseek-flash", at(17, 2)) == A.price("deepseek-flash", at(17, 9)) == (0.30, 1.20, 0.006, 0.30)
    assert A.price("gpt-6.2-sol", at(17, 2)) == A.PRICE["gpt-6.2-sol"] and A.price("no-such-model") is None


def test_which_sign_in_a_model_needs(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert A.signed_in("gpt-6.2-sol") is False and "OPENAI_API_KEY" in A.sign_in("gpt-6.2-sol") and "ant auth login" in A.sign_in("claude-opus-5-5")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert A.signed_in("gpt-6.2-sol") is True


def test_a_call_too_soon_after_the_last_or_worded_like_a_recent_one_is_made_but_not_said(guide):
    said = [A.Said(40.0, "小龙 10 秒后刷新，清完中线去下河道", act="清完中线去下河道")]
    assert A.hold(60.0, "去打蓝 buff", False, said) == ""  # the last call is 20 s old
    assert A.hold(50.0, "去打蓝 buff", False, said) == "quiet" and A.hold(50.0, "一打二，撤", True, said) == ""  # 10 s: only a call for now gets through
    assert A.hold(50.0, "一打二，撤", True, [A.Said(45.0, "退到塔下", act="退到塔下", now=True)]) == "quiet"  # ...and not on the heels of another call for now
    assert A.hold(50.0, "一打三，撤", True, [A.Said(45.0, "退到塔下", act="退到塔下", now=True)], pressed=True) == ""  # ...unless he is outnumbered where he stands: that one is always said
    assert A.hold(60.0, "清完中线去下河道集合", True, said) == "repeat" and A.hold(75.0, "清完中线去下河道集合", False, said) == ""  # the same action within half a minute, urgent or not, whatever fact it hangs on
    assert A.hold(50.0, "去打蓝 buff", False, [A.Said(45.0, "先清线", "lane")]) == ""  # a briefing is not a call
    client, sent = fake({"read": "红区空了", "speak": True, "fact": "", "call": "去打蓝 buff", "urgency": "soon", "cards": []})
    said = [A.Said(55.0, "清完中线去下河道")]
    out = A.Coach(client, model="claude-opus-5-5").tick(game(), 80.4, said)
    assert (out["speak"], out["call"], out["held"], out["unsaid"]) == (False, "", "quiet", "去打蓝 buff") and said == [A.Said(55.0, "清完中线去下河道")]  # shown small on the page, and not remembered as said
    free: list[A.Said] = []
    assert "held" not in A.Coach(client, model="claude-opus-5-5").tick(game(), 80.4, free) and free == [A.Said(60.0, "去打蓝 buff", act="去打蓝 buff")]


def test_the_rules_start_from_where_the_player_stands_speak_of_the_wave_seldom_and_place_him_in_a_fight(guide):
    for heading in ("# 从他现在的位置出发", "# 兵线少说", "# 团战站位", "# 对面中路和打野在哪（报点）"):
        assert heading in A.RULES
    assert A.RULES.index("# 从他现在的位置出发") < A.RULES.index("# 对面中路和打野在哪（报点）") < A.RULES.index("# 战局 JSON 怎么读")
    assert "总是说兵线在哪，太频繁了" in A.RULES and "团战时提醒我们站位，但要根据敌我英雄位置状态来说" in A.RULES  # the player's own words, quoted
    assert "页面会自己读出来" in A.RULES and "role_by: usual" in A.RULES and "fight" in A.NOW_ONLY


def test_the_sides_of_the_map_are_named_by_their_lanes_whatever_the_model_wrote(guide):
    names = {"top": "发育路", "bot": "对抗路"}
    assert A.lane_words("赵云上河道露头，清完下路兵去上野", names) == "赵云发育路河道露头，清完对抗路兵去发育路野区"
    assert A.lane_words("敌方下半区没人，马上路过中路去下河道", names) == "敌方对抗路一侧没人，马上路过中路去对抗路河道"  # 马上 is not the top lane
    assert A.lane_words("去上河道", {"top": "对抗路", "bot": "发育路"}) == "去对抗路河道" and A.lane_words("去上河道", None) == "去上河道"  # the other way round in another game; unknown, and it is left alone
    for word in ("上河道", "下河道", "上野"):
        assert f"“{word}”" in A.RULES and all(word not in x for x in A.RULES.split("“") if "露头" in x or "去" in x[:6])  # named as words not to use, and in no example
    state = brief(60, 0.56) | {"lane_names": names}
    g = A.Game("pov_00000000", "jungle", "澜", ["瑶"], ["李信"], [{"t": 80.0, "g": 60.0, "m": "1", "s": state}])
    client, _ = fake({"read": "李信在下半区", "speak": True, "fact": "李信上河道露头", "call": "清完下路兵去上河道", "urgency": "soon", "cards": []})
    out = A.Coach(client, model="claude-opus-5-5").tick(g, 80.0, [])
    assert (out["fact"], out["call"], out["read"]) == ("李信发育路河道露头", "清完对抗路兵去发育路河道", "李信在对抗路一侧")
