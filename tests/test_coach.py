import json

import anthropic
import httpx2
import pytest

from hok.coach import agent as A
from hok.coach import knowledge as K
from hok.knowledge import playbook as P
from hok.schema.knowledge import Card, Evidence


def card(i: str, **kw) -> Card:
    ev = [Evidence(video_id="teach_a", t_start_s=83.4, t_end_s=90.0, quote="大龙刷新前三十秒要先清线")]
    return Card(id=i, title=f"标题{i}", kind="rule", situation="大龙快刷新", advice="先清线再去河道", rationale=kw.pop("rationale", "有线权才打得了龙"), evidence=ev, **kw)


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
    K.digest.cache_clear()
    yield found
    K.digest.cache_clear()


def brief(g: int, enemy_x: float) -> dict:
    return {"game_time": A.clock(g), "score": {"ally": 1, "enemy": 0}, "me": {"hero": "澜", "pos": [0.3, 0.3], "zone": "own_side_bot"}, "allies": [{"hero": "瑶", "pos": [0.2, 0.2]}], "enemies": [{"hero": "李信", "pos": [enemy_x, 0.5], "zone": "mid_lane"}], "marker": f"state-of-{g}"}


def game() -> A.Game:
    return A.Game("pov_00000000", "jungle", "澜", ["瑶"], ["李信"], [{"t": 20.0 + g, "g": float(g), "m": "1", "s": brief(g, round(0.5 + g / 1000, 3))} for g in range(0, 120)])


def test_the_guide_is_one_line_a_point_and_leaves_out_other_heroes(guide):
    text, index = K.digest("jungle", "澜")
    assert text.splitlines()[:5] == ["# 打野手册", "", "## 一、节奏", "（两位教练说法不同）", "[a-01] 标题a-01｜何时：大龙快刷新｜做：先清线再去河道｜因：有线权才打得了龙（同一点：a-02）"]
    assert "[a-03]" in text and "a-04" not in text and sorted(index) == ["a-01", "a-02", "a-03"]
    assert K.digest("jungle", "澜")[0] == text  # the same text every time: the model's cache of it holds
    assert "a-03" not in K.digest("jungle", None)[0]
    assert K.shown(index["a-01"]) == {"id": "a-01", "title": "标题a-01", "advice": "先清线再去河道", "quote": "大龙刷新前三十秒要先清线", "by": "teach_a", "link": ""}


def test_the_coach_is_told_the_moment_and_before_never_after(guide):
    g = game()
    i = g.at(80.0)  # video second 80 is game second 60
    said = [A.Said(30.0, "去河道"), A.Said(59.0, "回来清线"), A.Said(75.0, "这句还没说")]
    text = A.turn(g, i, said)
    assert "现在的战局（游戏时间 1:00）" in text and "state-of-60" in text
    assert "state-of-61" not in text and "这句还没说" not in text
    assert "- 0:30 去河道" in text and "（上一句是 1 秒前说的）" in text
    trail = json.loads(text.split("的位置：\n")[1].splitlines()[0])
    assert trail == {"me": [[0.3, 0.3], [0.3, 0.3]], "enemies": {"李信": [[0.55, 0.5], [0.555, 0.5]]}}  # ten and five seconds before
    assert "玩家用澜（打野）" in text and "敌方：李信" in text
    early = A.turn(g, g.at(23.0), [])
    assert json.loads(early.split("的位置：\n")[1].splitlines()[0])["me"] == [None, None] and "最近两分钟没有" in early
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
    client, sent = fake({"read": "下河道大怪快刷新", "speak": True, "call": "清完中线去下河道", "urgency": "soon", "cards": ["[a-01]", "a-01", "zz-99"]})
    said: list[A.Said] = [A.Said(100.0, "这句是之后说的")]
    out = A.Coach(client).tick(game(), 80.0, said)
    request, body = sent[0]
    assert request.url.path == "/v1/messages" and A.FALLBACK_BETA in request.headers["anthropic-beta"]
    assert body["model"] == "claude-opus-5-5" and body["fallbacks"] == "default" and "thinking" not in body
    assert body["output_config"]["effort"] == "low" and body["output_config"]["format"]["schema"]["required"] == ["read", "speak", "call", "urgency", "cards"]
    (system,) = body["system"]
    assert system["cache_control"] == {"type": "ephemeral"} and system["text"].startswith("你是《王者荣耀》的实时教练") and system["text"].endswith(K.digest("jungle", "澜")[0])
    assert "state-of-60" in body["messages"][0]["content"] and "state-of-61" not in json.dumps(body, ensure_ascii=False)
    assert (out["clock"], out["speak"], out["call"], out["urgency"]) == ("1:00", True, "清完中线去下河道", "soon")
    assert [c["id"] for c in out["cards"]] == ["a-01"] and out["unknown_cards"] == ["zz-99"]  # a card that is not in the guide is not shown as one
    assert out["usage"] == {"input": 400, "cache_read": 30000, "cache_write": 0, "output": 90} and out["cost_usd"] == round((400 * 4 + 90 * 20 + 30000 * 0.2) / 1e6, 5)
    assert said == [A.Said(60.0, "清完中线去下河道")]  # what was said after this moment is forgotten on a jump back
    again = A.Coach(client).request(game(), game().at(81.0), said)
    assert again["system"] == [system] and "- 1:00 清完中线去下河道" in again["messages"][0]["content"]


def test_silence_a_refusal_and_a_failed_sign_in_are_each_said_plainly(guide):
    said: list[A.Said] = []
    quiet = A.Coach(fake({"read": "没有变化", "speak": True, "call": "  ", "urgency": "later", "cards": []})[0]).tick(game(), 80.0, said)
    assert (quiet["speak"], quiet["call"], quiet["urgency"], said) == (False, "", "info", [])
    assert A.Coach(fake({}, stop="refusal")[0]).tick(game(), 80.0, said)["error"] == "refusal"
    assert A.Coach(fake({"speak": True})[0]).tick(game(), 80.0, said)["error"] == "bad_answer"
    denied = A.Coach(fake(status=401)[0]).tick(game(), 80.0, said)
    assert denied["error"] == "auth" and "ant auth login" in denied["message"] and denied["clock"] == "1:00"
    assert A.Coach(fake({})[0]).tick(game(), 5.0, said)["error"] == "no_state"
    haiku = A.Coach(model="claude-haiku-5-5").request(game(), 60, [])
    assert "fallbacks" not in haiku and "betas" not in haiku  # that model has no server-side fallback
