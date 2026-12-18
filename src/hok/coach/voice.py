"""The coach's voice: a call said aloud by a text-to-speech model.

The page shows a call and, when reading aloud is on, asks here for the same sentence as
sound and plays it. The service is ElevenLabs, signed with `ELEVENLABS_API_KEY` (or
`XI_API_KEY`). The key stays on this side: the page sends a sentence and gets an MP3.
Without a key the page speaks with the browser's own voice instead.

What is sent to ElevenLabs is the sentence and nothing else of the game. A sentence is
cut at `SAY_MAX` characters, and no more than `FRESH_MAX` are made in `FRESH_S` seconds:
the page asks for one or two a call, so that is a guard against a page gone wrong, not a
budget.
"""

from __future__ import annotations

import os
import threading
import time

API = "https://api.elevenlabs.io"
MODEL = "eleven_v4_turbo"  # the model ElevenLabs' own pages name for real-time use (read 2026-12-17): about 100 ms to the first sound, speaks Mandarin
FORMAT = "mp3_44100_128"
LANGUAGE = "zh"  # said to the model so a sentence with an English hero name in it is still read as Chinese; a model that does not take it ignores it
SETTINGS = {"stability": 0.5, "similarity_boost": 0.75, "speed": 1.1}  # a touch quicker than its normal pace: a call is wanted before the moment has passed
SAY_MAX = 300  # characters of one sentence
FRESH_MAX, FRESH_S = 300, 600.0
TIMEOUT_S = 15.0
KEYS = ("ELEVENLABS_API_KEY", "XI_API_KEY")
PRICE = {  # $ per 1 000 characters, ElevenLabs' list price for the API as read 2026-12-17, for the estimate shown on the page
    "eleven_v4_turbo": 0.04,
    "eleven_flash_v2_5": 0.04,
    "eleven_v3_conversational": 0.04,
    "eleven_v4": 0.08,
    "eleven_v3": 0.08,
    "eleven_multilingual_v2": 0.08,
}
SIGN_IN = "设置环境变量 ELEVENLABS_API_KEY，然后重启 hok serve。没有它时用浏览器自带的语音。"


class VoiceError(Exception):
    """Why a sentence was not said, in the player's words, and the HTTP status the page gets."""

    def __init__(self, error: str, message: str, status: int = 502):
        super().__init__(message)
        self.error, self.message, self.status = error, message, status


def key() -> str:
    return next((os.environ[k].strip() for k in KEYS if os.environ.get(k, "").strip()), "")


class Voice:
    """Says sentences through ElevenLabs. One of these serves every page."""

    def __init__(self, client=None, model: str = MODEL, voice: str | None = None):
        self.client = client
        self.model = model
        self.chosen = voice or os.environ.get("HOK_VOICE") or None  # a voice id to use when the page names none
        self.refused = ""  # a key ElevenLabs turned down: not sent again
        self.listed: list[dict] | None = None
        self.made: list[float] = []
        self.lock = threading.Lock()

    def _client(self):
        if self.client is None:  # made here: nothing but a call to the service needs it
            import httpx2

            self.client = httpx2.Client(base_url=API, timeout=TIMEOUT_S)
        return self.client

    def why(self) -> str:
        """Why it cannot speak: "no-key", "bad-key", or "" when it can try."""
        k = key()
        return "no-key" if not k else "bad-key" if k == self.refused else ""

    def voices(self) -> list[dict]:
        """The account's voices as the page lists them, those ElevenLabs has checked in Chinese first. Asked for once; a list that cannot be had is empty, and the chosen voice still speaks."""
        if self.listed is None and not self.why():
            k = key()
            try:
                r = self._client().get("/v2/voices", params={"page_size": 100}, headers={"xi-api-key": k})
            except Exception:  # noqa: BLE001  no list is not no voice
                return []
            if r.status_code == 401 and "missing_permissions" not in r.text:  # a key that may speak and may not read the list of voices is a good key
                self.refused = k
                return []
            if r.status_code != 200:
                self.listed = []
                return []
            found = []
            for v in r.json().get("voices") or []:
                zh = any(str(x.get("language") or "").lower().startswith(("zh", "cmn")) for x in v.get("verified_languages") or [])
                found.append({"id": v["voice_id"], "name": str(v.get("name") or v["voice_id"]), "zh": zh})
            self.listed = sorted(found, key=lambda v: (not v["zh"], v["name"].lower()))
        return self.listed or []

    def default(self) -> str | None:
        """The voice used when the page names none: the chosen one, or the first of the list."""
        voices = self.voices()
        return self.chosen or (voices[0]["id"] if voices else None)

    def status(self) -> dict:
        voices = self.voices()  # asked before `why`: a key turned down shows here
        why = self.why() or ("" if self.default() else "no-voice")
        return {"ready": not why, "why": why, "by": "ElevenLabs", "model": self.model, "voices": voices, "voice": self.default(), "usd_per_1k": PRICE.get(self.model), "sign_in": SIGN_IN}

    def say(self, text: str, voice: str | None = None) -> tuple[bytes, dict]:
        """One sentence as MP3, and what it took: characters, the estimate of its price, seconds."""
        text = " ".join(str(text).split())[:SAY_MAX]
        if not text:
            raise VoiceError("empty", "没有要说的话", 400)
        why = self.why()
        if why:
            raise VoiceError("auth", "没有可用的 ElevenLabs key。" + SIGN_IN if why == "no-key" else "ElevenLabs 没有接受这个 key。换一个之后重启 hok serve。", 503)
        known = {v["id"] for v in self.voices()} | ({self.chosen} if self.chosen else set())
        voice = voice if voice in known else self.default()  # only a voice of the account: the id goes into the address of a paid call
        if not voice:
            raise VoiceError("no_voice", "ElevenLabs 账户里没有可用的声音", 503)
        with self.lock:
            now = time.monotonic()
            self.made = [t for t in self.made if now - t < FRESH_S]
            if len(self.made) >= FRESH_MAX:
                raise VoiceError("rate_limit", "语音请求太密了，歇一会儿", 429)
            self.made.append(now)
        k, started = key(), time.monotonic()
        try:
            r = self._client().post(
                f"/v1/text-to-speech/{voice}",
                params={"output_format": FORMAT},
                headers={"xi-api-key": k, "accept": "audio/mpeg"},
                json={"text": text, "model_id": self.model, "language_code": LANGUAGE, "voice_settings": SETTINGS},
            )
        except Exception as e:  # noqa: BLE001  the page falls back to the browser's voice whatever went wrong
            slow = "timeout" in type(e).__name__.lower()
            raise VoiceError("timeout" if slow else "connection", "ElevenLabs 没有及时回答" if slow else "连不上 ElevenLabs", 504) from None
        if r.status_code != 200:
            said = r.text[:300].lower()
            if "missing_permissions" in said:  # ElevenLabs keys are made with a list of what they may do, and says this with a 401 too
                raise VoiceError("auth", "这把 ElevenLabs key 没有文字转语音的权限（text_to_speech）", 503)
            if r.status_code == 401 or "invalid_api_key" in said:
                self.refused = k
                raise VoiceError("auth", "ElevenLabs 没有接受这个 key。换一个之后重启 hok serve。", 503)
            if "quota" in said or "credit" in said or r.status_code == 402:
                raise VoiceError("credits", "ElevenLabs 的额度用完了", 503)
            if r.status_code == 429:
                raise VoiceError("rate_limit", "ElevenLabs 说请求太密了", 429)
            raise VoiceError("voice_error", f"ElevenLabs 返回了 {r.status_code}", 502)
        price = PRICE.get(self.model)
        return r.content, {"chars": len(text), "cost_usd": round(len(text) * price / 1000, 5) if price else None, "latency_s": round(time.monotonic() - started, 2), "voice": voice, "model": self.model}
