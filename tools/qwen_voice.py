# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mlx-audio==0.6.10"]
#
# [tool.uv]
# exclude-newer = "2026-12-10T00:00:00Z"
# ///
"""The coach's voice on this machine: Qwen3-TTS behind three HTTP routes.

    uv run hok voice            # or the page's button; both run this file with `uv run --script`

The model is Qwen3-TTS-12Hz-1.7B-Base in its MLX form (the weights of Qwen's own release,
converted for Apple Silicon by mlx-community), run by mlx-audio. Qwen's own `qwen-tts`
package gives no sound until a sentence is finished and is slower than speech on a Mac,
so it is not used. This file has its own dependencies, written above: they are not the
coach's, and uv keeps their environment apart.

The Base model has no voice of its own. It speaks in the voice of a reference clip:
`<name>.wav` (or .mp3, .m4a, .flac; 5 to 10 seconds of one person talking) with
`<name>.txt` beside it holding the words said in the clip. Every such pair in the
voices folder is a voice of the menu. A clip without its words still works, less well.
Words that are only part of what the clip says are worse than none: the same sentence,
said 14 times each way on 2026-12-17, ran on to its allowance (19 s of sound for 6 s of
words) 3 times with half the clip's words, never with all of them and never with none.
So a sentence that runs on is said again without the clip's words (`ran_on`).

    GET  /voices   {"ready", "loaded", "standby", "note", "error", "model", "voices": [{"id", "name"}]}
    POST /say      {"text", "voice"}  ->  audio/wav (24 kHz, mono, 16 bit); X-Again: 1 when it was said twice
                   with "clip" (a recording, base64) and "words": said in that voice, whatever the folder holds
    POST /start    loads the model, when the program was started with --standby
    POST /stop     ends the program

It answers as soon as it starts and loads the model behind (the first time: about
4.5 GB from Hugging Face into its usual cache). It listens on this machine only, and a
request a web page of another site could make is refused.

On another computer of the house (`tools/voice_host.sh` puts it there), it runs with
`--lan --standby`: it answers the home network's addresses and no others, still not a
web page, and waits without the model in memory until it is asked to start. Stopped, it
ends, which gives all the memory back; whatever keeps it there (launchd) starts it
again, waiting. The coach then sends the voice's clip with each sentence: the voices
stay on the machine the coach runs on, and this one only does the work.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import ipaddress
import json
import os
import queue
import socket
import sys
import tempfile
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"
CLIPS = (".wav", ".mp3", ".m4a", ".flac")
SAY_MAX = 300  # characters of one sentence
BODY_MAX = 8 * 1024 * 1024  # of a request: a sentence, and at most a clip of some seconds with it
SENT_KEPT = 8  # clips that came with a sentence, kept as heard
FRAMES_PER_CHAR, FRAMES_SPARE = 8, 40  # the model makes 12.5 frames a second; a sentence gets no more than this many, so one that never ends does not run for minutes
FRAMES_A_SECOND = 12.5
RAN_ON = 0.75  # a sentence whose sound fills this much of its allowance did not stop by itself: one of 23 characters is 5.5 to 6.5 s long and may run to 17.9
WARM = "准备好了。"  # said once into nothing after loading: the first sentence is otherwise the slow one
NO_VOICE = "没有参考录音：往 data/voice/ 里放一段 5 到 10 秒的录音（.wav）和同名的 .txt（录音里说的原话）"

state = {"ready": False, "standby": False, "note": "启动中", "error": "", "model": "", "voices": []}
jobs: queue.Queue = queue.Queue()
done = threading.Event()
begun = threading.Lock()  # held from the moment the model is asked for: it is loaded once


def near(address: str) -> bool:
    """Whether an address is this machine's or the home network's: private, link-local or loopback, never one of the internet's."""
    try:
        ip = ipaddress.ip_address(address.split("%")[0])
    except ValueError:
        return False
    ip = getattr(ip, "ipv4_mapped", None) or ip  # an IPv4 caller, as a socket of both families names it
    return ip.is_loopback or ip.is_link_local or ip.is_private


def named_here(host: str) -> bool:
    """Whether a request's Host is an address or a name of the house (`x.local`), not a site's name that was merely pointed at this machine."""
    host = host.strip("[]")
    if host == "localhost" or host.endswith(".local"):
        return True
    try:
        return near(str(ipaddress.ip_address(host.split("%")[0])))
    except ValueError:
        return False


def clips(folder: Path) -> list[dict]:
    """The voices of the folder: every clip, with its words when they are beside it."""
    found = []
    for p in sorted(folder.iterdir()) if folder.is_dir() else []:
        if p.suffix.lower() in CLIPS and not p.name.startswith("."):
            words = p.with_suffix(".txt")
            found.append({"id": p.stem, "name": p.stem, "clip": p, "words": " ".join(words.read_text().split()) if words.is_file() else ""})
    return found


def ran_on(audio_s: float, chars: int) -> bool:
    """Whether a sentence of so many characters, this long as sound, ran on to its allowance and was not ended by the model."""
    return audio_s >= RAN_ON * (FRAMES_SPARE + FRAMES_PER_CHAR * chars) / FRAMES_A_SECOND


def fetched(repo: str) -> int:
    """Bytes of the model already in Hugging Face's cache, the part still arriving included."""
    home = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub")
    blobs = home / ("models--" + repo.replace("/", "--")) / "blobs"
    return sum(f.stat().st_size for f in blobs.iterdir() if f.is_file()) if blobs.is_dir() else 0


def progress(repo: str) -> None:
    """Says how much of the model has arrived, while it is being fetched."""
    try:
        from huggingface_hub import HfApi

        total = sum(f.size or 0 for f in HfApi().model_info(repo, files_metadata=True).siblings)
    except Exception:  # noqa: BLE001  no network: the model is in the cache or the load will say why not
        return
    while not state["ready"] and not state["error"] and not done.is_set():
        have = fetched(repo)
        if total and have < total * 0.999:
            state["note"] = f"下载模型 {have / 1e9:.1f} / {total / 1e9:.1f} GB（{100 * have // total}%）"
        elif state["note"].startswith("下载模型"):
            state["note"] = "读入模型"
        time.sleep(1.0)


class Speaker:
    """The model, and the clips it has heard. Everything of MLX happens on the one thread that owns this."""

    def __init__(self, repo: str, folder: Path, lang: str):
        from mlx_audio.tts.utils import load_model

        self.folder, self.lang = folder, lang
        self.model = load_model(repo)
        self.rate = int(self.model.sample_rate)
        self.heard: dict[str, tuple[float, object]] = {}  # a clip's sound, by its name and the time it was last changed
        self.sent: dict[str, object] = {}  # the sound of clips that came with a sentence, by what they hold; the last few

    def voice(self, name: str | None) -> dict:
        voices = clips(self.folder)
        state["voices"] = [{"id": v["id"], "name": v["name"]} for v in voices]
        if not voices:
            raise LookupError(NO_VOICE)
        return next((v for v in voices if v["id"] == name), voices[0])

    def given(self, clip: bytes, kind: str) -> object:
        """The sound of a clip that came with the sentence. It is read through a file that is gone again at once: nothing of it stays on this machine's disk."""
        from mlx_audio.utils import load_audio

        key = hashlib.sha1(clip).hexdigest()
        if key not in self.sent:
            with tempfile.NamedTemporaryFile(suffix=kind if kind in CLIPS else ".wav") as held:
                held.write(clip)
                held.flush()
                self.sent[key] = load_audio(held.name, sample_rate=self.rate)
            while len(self.sent) > SENT_KEPT:
                self.sent.pop(next(iter(self.sent)))
        return self.sent[key]

    def say(self, text: str, name: str | None, sent: dict | None = None) -> tuple[bytes, dict]:
        import numpy as np
        from mlx_audio.utils import load_audio

        if sent:  # the coach's own clip, from the machine it runs on
            v = {"id": str(name or "sent"), "words": " ".join(str(sent.get("words") or "").split())}
            heard = self.given(sent["clip"], str(sent.get("kind") or ".wav"))
        else:
            v = self.voice(name)
            changed = v["clip"].stat().st_mtime
            if self.heard.get(v["id"], (None, None))[0] != changed:
                self.heard[v["id"]] = (changed, load_audio(str(v["clip"]), sample_rate=self.rate))
            heard = self.heard[v["id"]][1]
        started, first = time.monotonic(), None

        def make(words: str | None):
            nonlocal first
            parts = []
            for r in self.model.generate(
                text=text,
                ref_audio=heard,
                ref_text=words,  # without the clip's words only the colour of the voice is taken from it
                lang_code=self.lang,
                max_tokens=FRAMES_SPARE + FRAMES_PER_CHAR * len(text),
                stream=True,
                streaming_interval=0.4,
            ):
                first = first if first is not None else time.monotonic() - started
                parts.append(np.asarray(r.audio, dtype=np.float32).reshape(-1))
            return np.concatenate(parts) if parts else np.zeros(0, np.float32)

        sound = make(v["words"] or None)
        again = bool(v["words"]) and ran_on(len(sound) / self.rate, len(text))
        if again:  # the words beside the clip are not the clip's: once more by the sound of the voice alone, which was never seen to run on
            sound = make(None)
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.rate)
            w.writeframes((np.clip(sound, -1.0, 1.0) * 32767).astype("<i2").tobytes())
        took = time.monotonic() - started
        return out.getvalue(), {"voice": v["id"], "first_s": round(first or took, 2), "took_s": round(took, 2), "audio_s": round(len(sound) / self.rate, 2), "again": again}


def work(repo: str, folder: Path, lang: str) -> None:
    """Loads the model, then says the sentences asked for, one at a time."""
    try:
        state["note"] = "读入模型"
        speaker = Speaker(repo, folder, lang)
        state["note"] = "试说一句"
        try:
            speaker.say(WARM, None)
        except LookupError as e:
            state["error"] = str(e)  # no clip yet: asked for again at each sentence, so one put there later is found
        state["ready"], state["note"] = True, ""
        print(f"ready: {repo}, voices {[v['id'] for v in state['voices']]}", flush=True)
    except Exception as e:  # noqa: BLE001  whatever went wrong, the page is told
        state["error"] = f"{type(e).__name__}: {e}"[:300]
        print("failed:", state["error"], flush=True)
        return
    while not done.is_set():
        try:
            text, name, sent, answer = jobs.get(timeout=0.5)
        except queue.Empty:
            continue
        try:
            audio, took = speaker.say(text, name, sent)
            state["error"] = ""
            print(f"said {len(text)} chars in {took['took_s']} s (first sound {took['first_s']} s, {took['audio_s']} s of sound), voice {took['voice']}" + (", said again without the clip's words: it ran on" if took["again"] else ""), flush=True)
            answer.put((200, audio, took))
        except LookupError as e:
            state["error"] = str(e)
            answer.put((503, None, {"message": str(e)}))
        except Exception as e:  # noqa: BLE001
            print("a sentence failed:", type(e).__name__, e, flush=True)
            answer.put((500, None, {"message": f"本地语音出错了：{type(e).__name__}"}))


class Routes(BaseHTTPRequestHandler):
    server_version = "hok-voice"
    folder: Path
    lan = False  # --lan: the home network is let in, not this machine alone
    begin = staticmethod(lambda: None)  # loads the model, once: what /start does for a program that waits

    def log_message(self, *args) -> None:  # the worker says what matters
        pass

    def answer(self, status: int, body: bytes | dict, kind: str = "application/json", **headers) -> None:
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for k, v in headers.items():
            self.send_header(k.replace("_", "-"), str(v))
        self.end_headers()
        self.wfile.write(data)

    def ours(self) -> bool:
        """Only this machine's own programs, and with --lan the home network's: not a web page (it sends an Origin), not a name that merely points here, not an address of the internet."""
        host = self.headers.get("Host", "")
        host = host[: host.index("]") + 1] if host.startswith("[") else host.rsplit(":", 1)[0]
        if self.headers.get("Origin"):
            return False
        if not self.lan:
            return host in ("127.0.0.1", "localhost")
        return near(self.client_address[0]) and named_here(host)

    def do_GET(self) -> None:
        if not self.ours():
            return self.answer(403, {"message": "not from this machine"})
        if self.path != "/voices":
            return self.answer(404, {"message": "no such route"})
        voices = [{"id": v["id"], "name": v["name"]} for v in clips(self.folder)]  # looked at each time: a clip put there is a voice at once
        missing = state["ready"] and not voices
        self.answer(200, state | {"voices": voices, "error": NO_VOICE if missing else state["error"] if not state["ready"] else "", "ready": state["ready"] and bool(voices), "loaded": state["ready"]})  # loaded: the model is in memory, whether or not this folder holds a clip

    def do_POST(self) -> None:
        if not self.ours() or "application/json" not in self.headers.get("Content-Type", ""):
            return self.answer(403, {"message": "not from this machine"})
        try:
            size = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return self.answer(400, {"message": "not JSON"})
        if size > BODY_MAX:
            left = min(size, 8 * BODY_MAX)  # read past, so that the answer is not lost with the connection
            while left > 0 and (part := self.rfile.read(min(left, 1 << 20))):
                left -= len(part)
            return self.answer(413, {"message": "too much"})
        try:
            body = json.loads(self.rfile.read(size) or b"{}")
            if not isinstance(body, dict):
                raise ValueError
            sent = {"clip": base64.b64decode(str(body["clip"]), validate=True), "words": body.get("words"), "kind": body.get("kind")} if body.get("clip") else None
        except ValueError:
            return self.answer(400, {"message": "not JSON"})
        if self.path == "/stop":
            self.answer(200, {})
            done.set()
            return
        if self.path == "/start":
            self.begin()
            return self.answer(200, {"standby": state["standby"], "note": state["note"]})
        if self.path != "/say":
            return self.answer(404, {"message": "no such route"})
        text = " ".join(str(body.get("text") or "").split())[:SAY_MAX]
        if not text:
            return self.answer(400, {"message": "没有要说的话"})
        if not state["ready"]:
            return self.answer(503, {"message": "语音模型在待命，还没启动" if state["standby"] else state["error"] or "本地语音还在加载模型"})
        answer: queue.Queue = queue.Queue()
        jobs.put((text, body.get("voice"), sent, answer))
        status, audio, took = answer.get()
        if status != 200:
            return self.answer(status, took)
        self.answer(200, audio, "audio/wav", X_Voice=took["voice"].encode().hex(), X_First_Seconds=took["first_s"], X_Seconds=took["took_s"], X_Audio_Seconds=took["audio_s"], X_Again=int(took["again"]))


class Lan(ThreadingHTTPServer):
    """For --lan: both families (a `.local` name gives its IPv6 addresses first, and a caller waits a second on each that nobody answers), and the home network's callers only: anyone else is hung up on before a byte of theirs is read."""

    address_family = socket.AF_INET6

    def server_bind(self) -> None:
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()

    def verify_request(self, request, client_address) -> bool:
        return near(client_address[0])


def main() -> int:
    ap = argparse.ArgumentParser(description="Qwen3-TTS as the coach's voice: on this machine only, or with --lan for the home network")
    ap.add_argument("--port", type=int, default=8793)
    ap.add_argument("--voices", type=Path, default=Path("data/voice"), help="the folder of reference clips: <name>.wav with <name>.txt")
    ap.add_argument("--model", default=MODEL, help="a Qwen3-TTS Base model in MLX form, by its Hugging Face name or a folder")
    ap.add_argument("--lang", default="chinese", help="the language the sentences are in (chinese, english, auto, ...)")
    ap.add_argument("--lan", action="store_true", help="answer the home network too (private addresses only, never a web page), for a coach that runs on another computer of the house")
    ap.add_argument("--standby", action="store_true", help="wait without the model in memory until POST /start; for a program that something (launchd) keeps running")
    args = ap.parse_args()
    state["model"] = args.model.rstrip("/").rsplit("/", 1)[-1]
    Routes.folder, Routes.lan = args.voices, args.lan
    try:
        server = Lan(("::", args.port), Routes) if args.lan else ThreadingHTTPServer(("127.0.0.1", args.port), Routes)
    except OSError as e:
        print(f"port {args.port} is taken: {e}", flush=True)
        return 1
    print(f"http://{'[::]' if args.lan else '127.0.0.1'}:{args.port}  model {args.model}  voices from {args.voices}" + ("  (the home network is let in)" if args.lan else "") + ("  (waiting: the model loads when asked)" if args.standby else ""), flush=True)

    def begin() -> None:
        if not begun.acquire(blocking=False):
            return  # asked for already
        state["standby"], state["note"] = False, "启动中"
        if "/" in args.model and not Path(args.model).exists():
            threading.Thread(target=progress, args=(args.model,), daemon=True).start()
        threading.Thread(target=work, args=(args.model, args.voices, args.lang), daemon=True).start()

    Routes.begin = staticmethod(begin)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if args.standby:
        state["standby"], state["note"] = True, "待命"
    else:
        begin()
    try:
        while not done.wait(0.5):
            pass
    except KeyboardInterrupt:
        pass
    done.set()
    server.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
