import json

import httpx2
import pytest

from hok.coach import voice as V

VOICES = {
    "voices": [
        {"voice_id": "v-en", "name": "Bella", "verified_languages": [{"language": "en", "model_id": "eleven_v4_turbo"}]},
        {"voice_id": "v-zh", "name": "老陈", "verified_languages": [{"language": "en"}, {"language": "zh", "model_id": "eleven_v4_turbo"}]},
        {"voice_id": "v-any", "name": "Adam"},
    ]
}


def fake(status: int = 200, body: str = "", voices: dict | int = 200):
    """ElevenLabs over a transport that answers from here: the list of voices, and a few bytes for every sentence."""
    sent = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        if request.url.path == "/v2/voices":
            return httpx2.Response(200, json=VOICES) if voices == 200 else httpx2.Response(voices, json={"detail": {"status": "missing_permissions", "message": "The API key you used is missing the permission voices_read"}})
        if status != 200:
            return httpx2.Response(status, text=body)
        return httpx2.Response(200, content=b"ID3-mp3-bytes", headers={"content-type": "audio/mpeg"})

    return httpx2.Client(base_url=V.API, transport=httpx2.MockTransport(handler)), sent


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    for name in (*V.KEYS, "HOK_VOICE"):
        monkeypatch.delenv(name, raising=False)


def test_without_a_key_it_says_so_and_nothing_is_asked_of_the_service():
    client, sent = fake()
    voice = V.Voice(client)
    assert voice.status() | {"sign_in": ""} == {"ready": False, "why": "no-key", "by": "ElevenLabs", "model": V.MODEL, "voices": [], "voice": None, "usd_per_1k": 0.04, "sign_in": ""}
    with pytest.raises(V.VoiceError) as e:
        voice.say("回城")
    assert (e.value.error, e.value.status) == ("auth", 503) and "ELEVENLABS_API_KEY" in e.value.message and sent == []


def test_a_sentence_goes_out_in_the_chosen_voice_and_comes_back_as_sound_with_its_price(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", " key-1 ")
    client, sent = fake()
    voice = V.Voice(client)
    status = voice.status()
    assert status["ready"] and status["voices"] == [{"id": "v-zh", "name": "老陈", "zh": True}, {"id": "v-any", "name": "Adam", "zh": False}, {"id": "v-en", "name": "Bella", "zh": False}]  # the one checked in Chinese first
    assert status["voice"] == "v-zh" and len(sent) == 1
    audio, took = voice.say("  孙尚香贴到敌方野区边，\n离开她，往上河道靠  ", "v-any")
    request = sent[-1]
    assert audio == b"ID3-mp3-bytes" and len(sent) == 2  # the voices were asked for once
    assert (request.method, request.url.path, request.url.params["output_format"], request.headers["xi-api-key"]) == ("POST", "/v1/text-to-speech/v-any", "mp3_44100_128", "key-1")
    assert json.loads(request.content) == {"text": "孙尚香贴到敌方野区边， 离开她，往上河道靠", "model_id": V.MODEL, "language_code": "zh", "voice_settings": V.SETTINGS}
    assert (took["chars"], took["cost_usd"], took["voice"]) == (21, round(21 * 0.04 / 1000, 5), "v-any")
    voice.say("回城", "someone-elses-voice")  # only a voice of the account: the id goes into the address of a paid call
    assert sent[-1].url.path == "/v1/text-to-speech/v-zh"
    voice.say("好" * 1000)
    assert len(json.loads(sent[-1].content)["text"]) == V.SAY_MAX
    with pytest.raises(V.VoiceError) as e:
        voice.say("   ")
    assert e.value.status == 400


def test_a_key_that_is_turned_down_is_not_sent_again_and_other_failures_are_named(monkeypatch):
    monkeypatch.setenv("XI_API_KEY", "key-2")
    monkeypatch.setenv("HOK_VOICE", "v-mine")
    client, sent = fake(status=401, body='{"detail": {"status": "invalid_api_key"}}', voices=401)  # as ElevenLabs answers a key made without the right to read voices
    voice = V.Voice(client)
    assert voice.status()["ready"] and voice.status()["voices"] == [] and voice.status()["voice"] == "v-mine"  # no list (a key that may not read voices) is not no voice
    with pytest.raises(V.VoiceError) as e:
        voice.say("回城")
    assert e.value.error == "auth" and sent[-1].url.path == "/v1/text-to-speech/v-mine"
    asked = len(sent)
    with pytest.raises(V.VoiceError):
        voice.say("回城")
    assert len(sent) == asked and voice.status()["why"] == "bad-key"
    denied = V.Voice(fake(status=401, body='{"detail": {"status": "missing_permissions"}}')[0])
    with pytest.raises(V.VoiceError) as e:
        denied.say("回城")
    assert "text_to_speech" in e.value.message and not denied.refused  # the key is good, it was made without this right
    for status, body, error in ((401, "", "auth"), (402, "", "credits"), (400, '{"detail": {"status": "quota_exceeded"}}', "credits"), (429, "", "rate_limit"), (500, "", "voice_error")):
        monkeypatch.setenv("XI_API_KEY", f"key-{status}-{error}")
        with pytest.raises(V.VoiceError) as e:
            V.Voice(fake(status=status, body=body)[0]).say("回城")
        assert e.value.error == error, (status, body)


def test_no_more_sentences_than_the_guard_allows_in_its_window(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "key-3")
    monkeypatch.setattr(V, "FRESH_MAX", 2)
    voice = V.Voice(fake()[0])
    voice.say("一")
    voice.say("二")
    with pytest.raises(V.VoiceError) as e:
        voice.say("三")
    assert (e.value.error, e.value.status) == ("rate_limit", 429)
    voice.made = [t - V.FRESH_S - 1 for t in voice.made]  # ten minutes on
    assert voice.say("三")[0]


def local(about: dict | None = None, status: int = 200):
    """The voice model's service on this machine, answering from here. `about`: what it says of itself; None: nothing listens."""
    sent, there = [], {"about": about}

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        if there["about"] is None:
            raise httpx2.ConnectError("refused")
        if request.url.path == "/voices":
            return httpx2.Response(200, json=there["about"])
        if "application/json" not in request.headers.get("content-type", ""):  # as the real one: a page's plain form post is not let in
            return httpx2.Response(403, json={"message": "not from this machine"})
        if request.url.path == "/stop":
            there["about"] = None
            return httpx2.Response(200, json={})
        if status != 200:
            return httpx2.Response(status, json={"message": "模型还没准备好"})
        return httpx2.Response(200, content=b"RIFF-wav-bytes", headers={"content-type": "audio/wav", "x-again": "1" if b"ran-on" in request.content else "0"})

    return V.LocalVoice(httpx2.Client(base_url=V.LOCAL_URL, transport=httpx2.MockTransport(handler)), url=V.LOCAL_URL), sent, there


READY = {"ready": True, "model": "Qwen3-TTS-12Hz-1.7B-Base", "voices": [{"id": "coach", "name": "教练"}, {"id": "me", "name": "我自己"}]}


def test_the_model_on_this_machine_speaks_for_nothing_in_the_voices_of_its_clips():
    voice, sent, _ = local(READY)
    assert voice.voices() == [{"id": "local:coach", "name": "教练", "zh": True, "by": "local"}, {"id": "local:me", "name": "我自己", "zh": True, "by": "local"}]
    assert voice.state() == {"state": "ready", "note": "", "model": "Qwen3-TTS-12Hz-1.7B-Base", "mine": False}
    audio, took = voice.say("  离开她，\n往上河道靠 ", "local:me")
    assert audio == b"RIFF-wav-bytes" and took | {"latency_s": 0} == {"chars": 10, "cost_usd": 0.0, "latency_s": 0, "voice": "local:me", "model": "Qwen3-TTS-12Hz-1.7B-Base", "type": "audio/wav", "again": False}
    assert json.loads(sent[-1].content) == {"text": "离开她， 往上河道靠", "voice": "me"}  # the sentence and the clip's name: nothing else of the game
    voice.say("回城", "v-somebody-elses")
    assert json.loads(sent[-1].content)["voice"] == "coach"  # a voice it does not have: its first one
    assert sum(r.url.path == "/voices" for r in sent) == 1  # asked how it is once, not before every sentence
    assert voice.say("ran-on", "local:me")[1]["again"] is True  # the service said it twice: the words beside the clip are not the clip's, and the page says so


def test_a_model_that_is_off_or_still_loading_says_so_and_the_page_falls_back():
    voice, _, _ = local(None)
    assert voice.voices() == [] and voice.state()["state"] == "off"
    with pytest.raises(V.VoiceError) as e:
        voice.say("回城")
    assert (e.value.error, e.value.status) == ("local_down", 503) and "启动本地语音" in e.value.message
    voice, sent, _ = local({"ready": False, "note": "下载模型 41%", "model": "Qwen3-TTS-12Hz-1.7B-Base", "voices": [{"id": "coach", "name": "教练"}]})
    assert voice.voices() == [] and voice.state() | {"mine": 0} == {"state": "loading", "note": "下载模型 41%", "model": "Qwen3-TTS-12Hz-1.7B-Base", "mine": 0}
    with pytest.raises(V.VoiceError) as e:
        voice.say("回城")
    assert "加载" in e.value.message and all(r.url.path == "/voices" for r in sent)  # no sentence is sent to a model that is not loaded
    voice, _, _ = local({"ready": False, "error": "内存不够", "voices": []})
    assert voice.state()["state"] == "failed" and voice.state()["note"] == "内存不够"
    voice, _, _ = local(READY, status=503)
    with pytest.raises(V.VoiceError) as e:
        voice.say("回城")
    assert (e.value.status, e.value.message) == (503, "模型还没准备好")


def test_the_service_is_started_once_and_stopped_whoever_started_it(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "VOICES", tmp_path / "voice")
    monkeypatch.setattr(V, "LOG", tmp_path / "voice" / "service.log")
    monkeypatch.setattr(V, "STOP_S", 0.2)
    voice, sent, there = local(None)
    voice.command = ["sleep", "30"]  # stands in for the program that holds the model
    assert voice.start()["state"] == "starting" and voice.proc.poll() is None
    first = voice.proc
    assert voice.start()["state"] == "starting" and voice.proc is first  # a second press starts no second one
    there["about"] = READY | {"ready": False, "note": "读入模型"}
    voice.asked = -1e9
    assert voice.state() == {"state": "loading", "note": "读入模型", "model": READY["model"], "mine": True}
    assert voice.stop()["state"] == "off" and first.wait(5) is not None  # asked to end, then ended
    assert [r.url.path for r in sent if r.method == "POST"] == ["/stop"]

    voice, sent, there = local(READY)  # one started in a terminal: nothing to start, and it is still stopped
    voice.command = ["false"]
    assert voice.start()["state"] == "ready" and voice.proc is None
    assert voice.stop()["state"] == "off" and there["about"] is None

    voice, _, _ = local(None)
    voice.command = ["sh", "-c", "echo 'error: no such model' ; exit 3"]
    voice.start()
    voice.proc.wait(5)
    assert voice.state() == {"state": "failed", "note": "error: no such model", "model": None, "mine": False}  # why it did not come up, from its log

    away = V.LocalVoice(url="http://10.0.0.5:8793")
    with pytest.raises(V.VoiceError) as e:
        away.start()
    assert e.value.error == "not_here"  # a service on another machine is not started from here


def test_the_menu_holds_both_and_the_model_on_this_machine_is_the_one_used_when_it_runs(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "key-9")
    paid, asked = fake()
    mine, sent, there = local(READY)
    voices = V.Voices(mine, V.Voice(paid))
    status = voices.status()
    assert [v["id"] for v in status["voices"]] == ["local:coach", "local:me", "v-zh", "v-any", "v-en"] and status["voice"] == "local:coach"
    assert status["ready"] and status["local"]["state"] == "ready" and status["eleven"] | {"sign_in": ""} == {"ready": True, "why": "", "model": V.MODEL, "usd_per_1k": 0.04, "sign_in": ""}
    assert voices.say("回城")[1]["cost_usd"] == 0.0 and not any(r.url.path.startswith("/v1/text-to-speech") for r in asked)  # no voice named: the one that costs nothing
    audio, took = voices.say("回城", "v-zh")
    assert audio == b"ID3-mp3-bytes" and took["type"] == "audio/mpeg" and took["cost_usd"] > 0  # ElevenLabs only when one of its voices is chosen

    there["about"] = None
    mine.asked = -1e9
    status = voices.status()
    assert status["voice"] == "v-zh" and status["local"]["state"] == "off" and [v["by"] for v in status["voices"]] == ["elevenlabs"] * 3
    with pytest.raises(V.VoiceError) as e:
        voices.say("回城", "local:coach")
    assert e.value.error == "local_down"  # its voice was asked for by name: no paid voice speaks in its place

    monkeypatch.delenv("ELEVENLABS_API_KEY")
    bare = V.Voices(local(None)[0], V.Voice(fake()[0]))
    assert bare.status()["ready"] is False and bare.status()["voice"] is None
    with pytest.raises(V.VoiceError) as e:
        bare.say("回城")
    assert e.value.status == 503 and "启动本地语音" in e.value.message


def test_a_model_on_another_computer_of_the_house_is_asked_to_start_and_sent_each_voices_clip(tmp_path, monkeypatch):
    import base64

    monkeypatch.setattr(V, "VOICES", tmp_path)
    (tmp_path / "me.wav").write_bytes(b"RIFF-my-clip")
    (tmp_path / "me.txt").write_text("这是 我的\n原话")
    (tmp_path / "service.log").write_text("not a clip")
    waiting = {"ready": False, "loaded": False, "standby": True, "note": "待命", "error": "", "model": "Qwen3-TTS-12Hz-1.7B-Base", "voices": [{"id": "theirs", "name": "theirs"}]}
    there, sent = {"about": waiting}, []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        if there["about"] is None:
            raise httpx2.ConnectError("refused")
        if there.get("gone"):
            there["gone"] -= 1
            raise httpx2.ConnectError("refused")
        if request.url.path == "/voices":
            return httpx2.Response(200, json=there["about"])
        if request.url.path == "/start":
            there["about"] = waiting | {"standby": False, "loaded": True, "ready": True, "note": ""}
            return httpx2.Response(200, json={})
        if request.url.path == "/stop":
            there["about"], there["gone"] = waiting, 2  # it ends, and what keeps it there starts it again: twice nothing answers
            return httpx2.Response(200, json={})
        return httpx2.Response(200, content=b"RIFF-wav-bytes", headers={"content-type": "audio/wav"})

    url = "http://mini.local:8793"
    voice = V.LocalVoice(httpx2.Client(base_url=url, transport=httpx2.MockTransport(handler)), url=url)
    assert voice.state() == {"state": "off", "note": "在 mini.local 上待命", "model": "Qwen3-TTS-12Hz-1.7B-Base", "mine": False, "where": "mini.local"}
    assert voice.voices() == []  # the model is not in memory: nothing can be said yet
    assert voice.start() == {"state": "ready", "note": "", "model": "Qwen3-TTS-12Hz-1.7B-Base", "mine": False, "where": "mini.local"}
    assert sent[-2].url.path == "/start" and voice.proc is None  # asked, not run: its program is that computer's to keep
    assert [v["id"] for v in voice.voices()] == ["local:me", "local:theirs"]  # this machine's own voices first, then what that computer holds
    voice.say("回城", "local:me")
    assert json.loads(sent[-1].content) == {"text": "回城", "voice": "me", "clip": base64.b64encode(b"RIFF-my-clip").decode(), "kind": ".wav", "words": "这是 我的 原话"}  # the clip goes with the sentence: the voices stay here
    voice.say("回城", "local:theirs")
    assert json.loads(sent[-1].content) == {"text": "回城", "voice": "theirs"}  # a voice of its own: by name
    monkeypatch.setattr(V.time, "sleep", lambda s: None)
    asked = len(sent)
    assert voice.stop() == {"state": "off", "note": "在 mini.local 上待命", "model": "Qwen3-TTS-12Hz-1.7B-Base", "mine": False, "where": "mini.local"}  # said once it waits again, not in the moment it was gone
    assert [r.url.path for r in sent[asked:]] == ["/stop", "/voices", "/voices", "/voices"] and there["gone"] == 0
    there["about"], voice.asked = None, -1e9
    assert voice.state() == {"state": "off", "note": "mini.local 没有回应", "model": None, "mine": False, "where": "mini.local"}
    with pytest.raises(V.VoiceError) as e:
        voice.start()  # it cannot be run from here
    assert e.value.error == "not_here" and "mini.local" in e.value.message


def test_another_computer_that_says_nothing_is_not_waited_for_and_not_asked_again_at_once(monkeypatch):
    """The Mac that held the model slept: each asking took seconds to fail, every status asked twice, and the page, which waited for the voices before showing a game, never showed one."""
    import time

    asked = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        asked.append(request.url.path)
        time.sleep(0.6)  # a name that resolves and a machine that does not answer
        raise httpx2.ConnectError("no answer")

    monkeypatch.setattr(V, "AWAY_WAIT_S", 0.05)
    voice = V.LocalVoice(httpx2.Client(base_url="http://mini.local:8793", transport=httpx2.MockTransport(handler)), url="http://mini.local:8793")
    start = time.monotonic()
    assert voice.state()["state"] == "off" and voice.voices() == [] and voice.about() is None
    assert time.monotonic() - start < 0.5 and asked == ["/voices"]  # given up on after AWAY_WAIT_S, and asked once for the three
    voice.asked -= V.AWAY_ASK_S  # half a minute on
    assert voice.about() is None and asked == ["/voices", "/voices"]

    here, sent, _ = local(None)  # the service of this machine, not running: refused at once, and asked again as before
    assert here.about() is None
    here.asked -= V.LOCAL_ASK_S
    assert here.about() is None and len(sent) == 2


def test_a_list_of_voices_that_cannot_be_had_is_not_asked_for_at_every_look(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "sk-test")
    asked = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        asked.append(request.url.path)
        raise httpx2.ConnectTimeout("no network")

    voice = V.Voice(httpx2.Client(base_url=V.API, transport=httpx2.MockTransport(handler)))
    assert voice.voices() == [] and voice.status()["voices"] == [] and len(asked) == 1  # the page looks every few seconds: one wait, not one each time
    voice.tried -= V.LIST_AGAIN_S
    assert voice.voices() == [] and len(asked) == 2

