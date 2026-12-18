"""The coach's voice: a call said aloud by a text-to-speech model.

The page shows a call and, when reading aloud is on, asks here for the same sentence as
sound and plays it. There are two services, and the page's 声音 menu holds the voices of
both (`Voices`):

- The voice model on this machine (`LocalVoice`): Qwen3-TTS, in a program of its own
  (`tools/qwen_voice.py`, with its own dependencies) that the page's button or
  `uv run hok voice` starts and stops. It speaks in the voices of the reference clips
  under `data/voice/`. Nothing leaves the machine and nothing is paid. It is the one
  used when it is running.
- ElevenLabs (`Voice`), signed with `ELEVENLABS_API_KEY` (or `XI_API_KEY`). The key
  stays on this side: the page sends a sentence and gets an MP3. What is sent to
  ElevenLabs is the sentence and nothing else of the game.

With neither, the page speaks with the browser's own voice. A sentence is cut at
`SAY_MAX` characters, and no more than `FRESH_MAX` are made in `FRESH_S` seconds: the
page asks for one or two a call, so that is a guard against a page gone wrong, not a
budget.
"""

from __future__ import annotations

import base64
import os
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from ..paths import DATA, ROOT

API = "https://api.elevenlabs.io"
MODEL = "eleven_flash_v2_5"  # the player's choice (2026-12-17: "ue flash"), and the quicker of the two real-time models when timed from here that day: a 16-character call back whole in 0.25-0.32 s, against 0.57-0.60 s for eleven_v4_turbo at the same price. Speaks Mandarin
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
LOCAL_URL = "http://127.0.0.1:8793"  # where `hok voice` listens; HOK_VOICE_URL names another, also on another computer of the house (`tools/voice_host.sh`)
CLIP_KINDS = (".wav", ".mp3", ".m4a", ".flac")  # as the voice program's own list
LOCAL = "local:"  # what a local voice's id begins with in the page's menu
LOCAL_ASK_S = 3.0  # the local service is asked how it is no more often than this
AWAY_ASK_S = 30.0  # another computer that did not answer is asked again no sooner than this
AWAY_WAIT_S = 2.0  # and is waited for no longer, whatever the request's own time limits come to: a Mac that slept took 6 to 8 s to say nothing (each of its addresses is tried in turn), every status asked twice, and the page waited behind all of them
LIST_AGAIN_S = 30.0  # ElevenLabs is asked for the list of voices again no sooner than this after it could not be reached
LIST_TIMEOUT_S = 5.0
LOCAL_TIMEOUT_S = 30.0  # a sentence is made on this machine: seconds, and more while the model is still loading
START_LOCAL = "本地语音没开：按页面上的「启动本地语音」，或在终端运行 uv run hok voice（第一次会下载模型）。"
SERVICE = ROOT / "tools" / "qwen_voice.py"  # the program that holds the model; its dependencies are written in it and uv makes their environment
VOICES = DATA / "voice"  # the reference clips it speaks in, and its log
LOG = VOICES / "service.log"
STOP_S = 5.0  # how long a service asked to stop is given before it is ended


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
        self.tried = -1e9  # when the list was last asked for and could not be had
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
        if self.listed is None and not self.why() and time.monotonic() - self.tried >= LIST_AGAIN_S:
            k = key()
            try:
                r = self._client().get("/v2/voices", params={"page_size": 100}, headers={"xi-api-key": k}, timeout=LIST_TIMEOUT_S)
            except Exception:  # noqa: BLE001  no list is not no voice; and the page asks every few seconds, so a service that cannot be reached is not waited for each time
                self.tried = time.monotonic()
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
        return r.content, {"chars": len(text), "cost_usd": round(len(text) * price / 1000, 5) if price else None, "latency_s": round(time.monotonic() - started, 2), "voice": voice, "model": self.model, "type": "audio/mpeg"}


def own_clips() -> dict[str, Path]:
    """The voices of this machine's folder, by name: each one's clip."""
    return {p.stem: p for p in sorted(VOICES.iterdir()) if p.is_file() and p.suffix.lower() in CLIP_KINDS and not p.name.startswith(".")} if VOICES.is_dir() else {}


class LocalVoice:
    """Says sentences through the voice model running on this machine (`hok voice`), or on another computer of the house that `HOK_VOICE_URL` names.

    Another computer only does the work: the voices stay here, and each sentence goes with its voice's clip. Its program is kept running there and waits without the model; starting and stopping it from here is asking it to load the model and to let it go."""

    def __init__(self, client=None, url: str | None = None, command=None):
        self.client = client
        self.url = (url or os.environ.get("HOK_VOICE_URL") or LOCAL_URL).rstrip("/")
        self.remote = not self.url.startswith(("http://127.0.0.1:", "http://localhost:"))
        host = urlsplit(self.url).netloc.rsplit("@", 1)[-1]
        self.where = (host[: host.index("]") + 1] if host.startswith("[") else host.rsplit(":", 1)[0]) if self.remote else ""  # the other computer's name as it was written, for the page
        self.sent: dict[Path, tuple[float, str]] = {}  # a clip as it is sent, by when it was last changed
        self.command = command  # what starts the service, for a test; `uv run --script` of `SERVICE` otherwise
        self.asked = -1e9
        self.said: dict | None = None  # what the service last said of itself; None while it does not answer
        self.proc: subprocess.Popen | None = None  # the service, when this side started it
        self.lock = threading.Lock()

    def _client(self):
        if self.client is None:
            import httpx2

            self.client = httpx2.Client(base_url=self.url, timeout=LOCAL_TIMEOUT_S)
        return self.client

    def about(self) -> dict | None:
        """The service's own account of itself ({"ready", "model", "voices": [{"id", "name"}], ...}), or None when it is not running. Asked at most every few seconds."""
        with self.lock:
            silent = self.remote and self.said is None and self.asked > -1e9  # another computer that said nothing last time
            if time.monotonic() - self.asked >= (AWAY_ASK_S if silent else LOCAL_ASK_S):
                self.said = self._ask()
                self.asked = time.monotonic()  # counted from the answer, not from the asking
            return self.said

    def _ask(self) -> dict | None:
        def get() -> dict | None:
            try:
                r = self._client().get("/voices", timeout=2.0 if self.remote else 1.0)
                return r.json() if r.status_code == 200 else None
            except Exception:  # noqa: BLE001  not running is the usual case, not an error
                return None

        if not self.remote:
            return get()
        got: list[dict | None] = []
        asking = threading.Thread(target=lambda: got.append(get()), daemon=True)
        asking.start()
        asking.join(AWAY_WAIT_S)
        return got[0] if got else None  # an answer that comes later is not waited for

    def voices(self) -> list[dict]:
        """Its voices, once the model is loaded."""
        said = self.about() or {}
        if self.remote:  # this machine's clips, and after them whatever the other computer holds itself
            names = [*own_clips(), *(str(v["id"]) for v in said.get("voices") or [])] if said.get("loaded") else []
            return [{"id": LOCAL + n, "name": n, "zh": True, "by": "local"} for n in dict.fromkeys(names)]
        return [{"id": LOCAL + str(v["id"]), "name": str(v.get("name") or v["id"]), "zh": True, "by": "local"} for v in (said.get("voices") or []) if said.get("ready")]

    def state(self) -> dict:
        """Where the service is: "off", "starting" (the program is coming up: the first time uv fetches what it needs), "loading" (it answers; the model is being fetched or read), "ready", or "failed" with the reason."""
        about = self.about()
        there = {"where": self.where} if self.remote else {}
        if about is not None and about.get("standby"):  # it runs and waits: the model is not in memory
            return {"state": "off", "note": f"在 {self.where} 上待命" if self.remote else "待命", "model": about.get("model"), "mine": False} | there
        if about is not None and self.remote:  # a clip goes with each sentence, so the model being in memory is all it takes
            state = "ready" if about.get("loaded") else "failed" if about.get("error") else "loading"
            return {"state": state, "note": "" if state == "ready" else str(about.get("error") or about.get("note") or ""), "model": about.get("model"), "mine": False} | there
        if about is None and self.remote:
            return {"state": "off", "note": f"{self.where} 没有回应", "model": None, "mine": False} | there
        if about is not None:
            state = "ready" if about.get("ready") else "failed" if about.get("error") else "loading"
            return {"state": state, "note": str(about.get("error") or about.get("note") or ""), "model": about.get("model"), "mine": self.proc is not None and self.proc.poll() is None}
        if self.proc is not None and self.proc.poll() is None:
            return {"state": "starting", "note": "", "model": None, "mine": True}
        if self.proc is not None and self.proc.returncode not in (0, -signal.SIGTERM, -signal.SIGINT):
            return {"state": "failed", "note": self._last_words(), "model": None, "mine": False}
        return {"state": "off", "note": "", "model": None, "mine": False}

    def _clip(self, name: str) -> dict:
        """A voice's clip and its words as they go to another computer with a sentence; nothing for a voice that computer holds itself."""
        path = own_clips().get(name)
        if path is None:
            return {}
        changed = path.stat().st_mtime
        if self.sent.get(path, (None, ""))[0] != changed:
            self.sent[path] = (changed, base64.b64encode(path.read_bytes()).decode())
        words = path.with_suffix(".txt")
        return {"clip": self.sent[path][1], "kind": path.suffix.lower(), "words": " ".join(words.read_text().split()) if words.is_file() else ""}

    def _last_words(self) -> str:
        try:
            lines = [x for x in LOG.read_text(errors="replace").splitlines() if x.strip()]
        except OSError:
            return ""
        return lines[-1][:200] if lines else ""

    def start(self) -> dict:
        """Starts the service unless it runs already. It comes back at once: the model loads behind, and `state()` says how far it is."""
        with self.lock:
            self.asked = -1e9
        about = self.about()
        if about is not None and about.get("standby"):  # a program that waits, here or on another computer: it is asked to load the model
            try:
                self._client().post("/start", json={}, timeout=5.0)
            except Exception:  # noqa: BLE001
                raise VoiceError("local_down", f"{self.where or '本地语音'} 没有回答启动的请求", 504) from None
            with self.lock:
                self.asked = -1e9
            return self.state()
        if about is None and (self.proc is None or self.proc.poll() is not None):
            port = self.url.rsplit(":", 1)[-1]
            if self.remote or not port.isdigit():
                raise VoiceError("not_here", f"{self.where} 上的语音服务没有回应：那台电脑要开着、登录着，并且和这台在同一个网络里", 409)
            command = self.command
            if command is None:
                uv = shutil.which("uv")
                if not uv:
                    raise VoiceError("no_uv", "找不到 uv，启动不了本地语音", 503)
                command = [uv, "run", "--script", str(SERVICE), "--port", port, "--voices", str(VOICES)]
            VOICES.mkdir(parents=True, exist_ok=True)
            with LOG.open("ab") as out:  # a session of its own, so that it can be ended with everything under it (uv, and the program uv runs)
                self.proc = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, cwd=ROOT)
        return self.state()

    def stop(self) -> dict:
        """Stops the service, whoever started it: it is asked to end, and one this side started is ended if it does not."""
        try:
            self._client().post("/stop", json={}, timeout=2.0)  # as JSON: the service lets in nothing else
        except Exception:  # noqa: BLE001  gone already, or not yet answering
            pass
        proc, self.proc = self.proc, None
        if proc is not None and proc.poll() is None:
            try:
                proc.wait(STOP_S)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)  # uv and the program under it
                except ProcessLookupError:
                    pass
        with self.lock:
            self.asked, self.said = -1e9, None
        until = time.monotonic() + STOP_S
        while self.remote and time.monotonic() < until:  # its program ends and is started again there, waiting: for a moment the old one still answers, then nothing does
            about = self.about()
            if about is not None and about.get("standby"):
                break
            time.sleep(0.3)
            with self.lock:
                self.asked = -1e9
        return self.state()

    def say(self, text: str, voice: str | None = None) -> tuple[bytes, dict]:
        """One sentence as sound from the local model, and what it took. Costs nothing."""
        text = " ".join(str(text).split())[:SAY_MAX]
        if not text:
            raise VoiceError("empty", "没有要说的话", 400)
        mine = [v["id"] for v in self.voices()]
        if not mine:
            state = self.state()["state"]
            raise VoiceError("local_down", "本地语音还在加载模型" if state in ("starting", "loading") else START_LOCAL if state == "off" else "本地语音没有可用的声音：data/voice/ 里要有一段参考录音", 503)
        voice = voice if voice in mine else mine[0]
        started = time.monotonic()
        try:
            r = self._client().post("/say", json={"text": text, "voice": voice[len(LOCAL) :]} | (self._clip(voice[len(LOCAL) :]) if self.remote else {}))
        except Exception as e:  # noqa: BLE001  the page falls back to the browser's voice whatever went wrong
            slow = "timeout" in type(e).__name__.lower()
            self.asked = -1e9  # ask again how it is before the next sentence
            raise VoiceError("timeout" if slow else "local_down", "本地语音没有及时回答" if slow else START_LOCAL, 504) from None
        if r.status_code != 200:
            try:
                why = str(r.json().get("message") or "")
            except Exception:  # noqa: BLE001
                why = ""
            raise VoiceError("voice_error", why or f"本地语音返回了 {r.status_code}", 503 if r.status_code == 503 else 502)
        return r.content, {"chars": len(text), "cost_usd": 0.0, "latency_s": round(time.monotonic() - started, 2), "voice": voice, "model": (self.about() or {}).get("model"), "type": r.headers.get("content-type", "audio/wav").split(";")[0], "again": r.headers.get("x-again") == "1"}  # again: it ran on and was said a second time without the clip's words, which then are not the clip's


class Voices:
    """Every voice the coach can speak in: this machine's own model first, then ElevenLabs. What the server holds."""

    def __init__(self, local: LocalVoice | None = None, eleven: Voice | None = None):
        self.local, self.eleven = local or LocalVoice(), eleven or Voice()

    def status(self) -> dict:
        state = self.local.state()
        mine = self.local.voices()
        paid = self.eleven.status()
        theirs = [v | {"by": "elevenlabs"} for v in paid["voices"]] if paid["ready"] else []
        chosen = self.eleven.chosen if self.eleven.chosen in {v["id"] for v in mine + theirs} else None
        return {
            "ready": bool(mine or theirs),
            "why": "" if mine or theirs else paid["why"],
            "voices": mine + theirs,
            "voice": chosen or (mine[0]["id"] if mine else paid["voice"] if paid["ready"] else None),  # the local model's voice when it is running: it is the one that costs nothing
            "local": state | {"ready": bool(mine)},
            "eleven": {"ready": paid["ready"], "why": paid["why"], "model": paid["model"], "usd_per_1k": paid["usd_per_1k"], "sign_in": paid["sign_in"]},
        }

    def say(self, text: str, voice: str | None = None) -> tuple[bytes, dict]:
        if voice is None:
            voice = self.status()["voice"]
        if voice and voice.startswith(LOCAL):
            return self.local.say(text, voice)
        if voice is None and self.eleven.why():
            raise VoiceError("no_voice", START_LOCAL + "或者：" + SIGN_IN, 503)
        return self.eleven.say(text, voice)

    def start(self) -> dict:
        self.local.start()
        return self.status()

    def stop(self) -> dict:
        self.local.stop()
        return self.status()

    def close(self) -> None:
        """The coach is ending: the model it started ends with it. One started in a terminal stays."""
        if self.local.proc is not None and self.local.proc.poll() is None:
            self.local.stop()
