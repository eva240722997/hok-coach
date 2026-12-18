"""The coach's page: a recorded game plays, its state streams by on the left, the coach speaks on the right.

    uv run hok serve                 # http://127.0.0.1:8791
    uv run hok serve --model deepseek-flash       # the model the page starts with; its menu has the others
    uv run hok serve --model claude-opus-5-5      # Claude (needs its own sign-in)

The browser plays the video and is the clock. Each second it shows the state of that
second (the short form of `state.jsonl`), and every few seconds it asks the coach for a
call. The coach is asked with a video time and builds what it tells the model from the
states up to that time, so the page cannot hand it anything from later in the game.

It listens on this machine only. The videos it plays are the user's study material and
stay here; what goes to the model (OpenAI's, DeepSeek's or Anthropic's, by its name) is
text: the state, and the guide of the player's role. When the page reads a call aloud
in the coach's voice (`coach.voice`), the sentence goes to ElevenLabs.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel

from .. import library
from .. import state as S
from ..coach import agent as A
from ..coach import knowledge as K
from ..coach import voice as V
from ..schema.video import VideoKind

STATIC = Path(__file__).parent / "static"
ID = re.compile(r"[a-z]+_[0-9a-f]{8}")
NOT_GAMES = (VideoKind.TEACHING, VideoKind.ARTICLE)  # the knowledge base, not games to coach
SESSIONS = 32  # how many pages' memories of what the coach said are kept
NEEDS = (("hud.json", "hok hud"), ("minimap.json", "hok map"), (S.STORE, "hok state"))  # deaths.json (`hok dead`) is not one: a layout without the portraits has none, and the game can still be watched


class Tick(BaseModel):
    session: str
    video_id: str
    t: float
    role: str | None = None
    span_s: float = A.EVERY_S  # how far back the states the coach is given go: to the page's last question
    mode: str = A.STANDARD.key  # what the player wants out of the game; the page starts a new session when it changes
    model: str | None = None  # one of the page's menu; the one the server was started with when not given


class Say(BaseModel):
    text: str  # one sentence of a call, as the page shows it
    voice: str | None = None  # one of the voices `/api/voice` lists; the default one when not given


def create_app(coach: A.Coach | None = None, make=None, effort: str | None = None, voice: V.Voice | None = None) -> FastAPI:
    """`coach` asks the model the server was started with; `make(model)` gives the coach for another model of the page's menu. `effort`: how hard every model thinks, each its own default when not given. `voice` says a call aloud."""
    app = FastAPI(title="HoK coach", docs_url=None, redoc_url=None, openapi_url=None)
    voice = voice or V.Voice()
    coach = coach or A.Coach(effort=effort)
    make = make or (lambda model: A.Coach(model=model, effort=effort))
    coaches = {coach.model: coach}
    offered = list(dict.fromkeys((*A.OFFERED, coach.model)))
    games: dict[tuple[str, str | None], A.Game] = {}
    said: dict[str, list[A.Said]] = {}
    lock = threading.Lock()

    def video(video_id: str):
        if not ID.fullmatch(video_id):
            raise HTTPException(404, "no such video")
        try:
            meta = library.load(video_id)
        except FileNotFoundError:
            raise HTTPException(404, "no such video") from None
        if meta.kind in NOT_GAMES:
            raise HTTPException(404, "not a game")
        return meta

    def game(video_id: str, role: str | None) -> A.Game:
        video(video_id)
        role = role if role in K.ROLE_NAME else None
        with lock:
            if (video_id, role) not in games:
                try:
                    games[video_id, role] = A.load(video_id, role)
                except (FileNotFoundError, ValueError) as e:
                    raise HTTPException(409, str(e)) from None
            return games[video_id, role]

    def pick(model: str | None):
        """The coach that asks `model`. Only the menu's models: the name goes into a paid call."""
        if not model or model == coach.model:
            return coach
        if model not in offered:
            raise HTTPException(422, "no such model")
        with lock:
            if model not in coaches:
                coaches[model] = make(model)
            return coaches[model]

    @app.get("/")
    def page():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/videos")
    def videos():
        out = []
        for meta in library.all_videos():
            if meta.kind in NOT_GAMES:
                continue
            folder = library.video_dir(meta.id)
            roster = meta.stages["roster"].outputs if "roster" in meta.stages else {}
            missing = [cmd for name, cmd in NEEDS if not (folder / name).exists()]
            out.append(
                {
                    "id": meta.id,
                    "title": meta.title,
                    "author": meta.author,
                    "duration_s": meta.probe.duration_s if meta.probe else None,
                    "hero": roster.get("me"),
                    "role": A.guess_role(meta.id, roster.get("me")),
                    "ready": not missing,
                    "deaths_read": (folder / "deaths.json").exists(),  # without it the coach cannot tell a dead enemy from one out of sight
                    "todo": [f"uv run {cmd} {meta.id}" for cmd in missing],
                }
            )
        return sorted(out, key=lambda v: (not v["ready"], v["title"]))

    @app.get("/api/videos/{video_id}/states")
    def states(video_id: str, role: str | None = None):
        g = game(video_id, role)
        return {"id": g.video_id, "hero": g.hero, "role": g.role, "allies": g.allies, "enemies": g.enemies, "sites": S.sites_pov(), "lanes": S.lanes_pov(), "states": g.states}

    @app.get("/media/{video_id}")
    def media(video_id: str):
        video(video_id)
        return FileResponse(library.source_path(video_id))  # answers Range requests, so the player can seek

    @app.get("/api/coach/status")
    def status():
        return {
            "model": coach.model,
            "effort": coach.effort,
            "every_s": A.EVERY_S,
            "signed_in": A.signed_in(coach.model),
            "sign_in": A.sign_in(coach.model),
            "models": [{"id": m, "by": A.WHO[A.provider(m)], "effort": coach.effort if m == coach.model else A.effort_of(m, effort), "signed_in": A.signed_in(m), "sign_in": A.sign_in(m)} for m in offered],
            "roles": K.ROLE_NAME,
            "guides": {r: K.books(r) for r in K.ROLE_NAME},
            "modes": {m.key: {"name": m.name, "gold_per_min": m.gold_per_min} for m in A.MODES.values()},
        }

    @app.get("/api/voice")
    def voice_status():
        return voice.status()

    @app.post("/api/voice/say")
    def say(req: Say):
        try:
            audio, took = voice.say(req.text, req.voice)
        except V.VoiceError as e:
            return JSONResponse({"error": e.error, "message": e.message}, status_code=e.status)
        return Response(audio, media_type="audio/mpeg", headers={"Cache-Control": "no-store", "X-Voice-Chars": str(took["chars"]), "X-Voice-Cost": str(took["cost_usd"] or 0), "X-Voice-Seconds": str(took["latency_s"])})

    @app.post("/api/coach/tick")
    def tick(req: Tick):
        g = game(req.video_id, req.role)
        with lock:
            mine = said.setdefault(req.session, [])
            while len(said) > SESSIONS:
                said.pop(next(iter(said)))
        return pick(req.model).tick(g, req.t, mine, req.span_s, mode=A.mode_of(req.mode))

    @app.get("/api/coach/prompt", response_class=PlainTextResponse)
    def prompt(video_id: str, t: float, role: str | None = None, session: str = "", span_s: float = A.EVERY_S, mode: str = A.STANDARD.key, model: str | None = None):
        """What the coach would send the model at video time `t`, to read."""
        g = game(video_id, role)
        i = g.at(t)
        if i is None:
            raise HTTPException(409, "no game on screen yet at that time")
        told = [x for x in said.get(session, []) if x.g < g.states[i]["g"]]
        asked = pick(model)
        fixed, now = asked.parts(g, i, told, t - min(max(span_s, 1.0), A.SPAN_MAX_S), A.due(g.states[i]["g"], told), A.mode_of(mode))  # with the request for a briefing when the next tick would carry one
        return "\n".join([f"model: {asked.model}    effort: {asked.effort}    mode: {A.mode_of(mode).name}", "", "======== 每次都变的部分（这几秒里每一秒的战局） ========", "", now, "", "======== 不变的部分（规则、模式和知识库，模型会缓存） ========", "", fixed])

    return app


PORT = 8791


def port_free(port: int) -> bool:
    """Whether the server could listen on `port` now. Asked the way the server asks (address reuse on): a port whose last listener has just stopped is free, though its closed connections linger for a while."""
    import socket

    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def serve(port: int = PORT, model: str = A.MODEL, effort: str | None = None, open_page: bool = False, voice_model: str = V.MODEL) -> None:
    import uvicorn

    if open_page:
        import webbrowser

        threading.Timer(1.0, webbrowser.open, [f"http://127.0.0.1:{port}"]).start()
    uvicorn.run(create_app(A.Coach(model=model, effort=effort), effort=effort, voice=V.Voice(model=voice_model)), host="127.0.0.1", port=port, log_level="warning")
