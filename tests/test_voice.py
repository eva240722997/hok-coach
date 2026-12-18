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
