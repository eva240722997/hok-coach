"""The coach's page: a recorded game plays, its state streams by on the left, the coach speaks on the right.

    uv run hok serve                 # http://127.0.0.1:8791
    uv run hok serve --model claude-haiku-5-5 --effort low

The browser plays the video and is the clock. Each second it shows the state of that
second (the short form of `state.jsonl`), and every few seconds it asks the coach for a
call. The coach is asked with a video time and builds what it tells the model from the
states up to that time, so the page cannot hand it anything from later in the game.

It listens on this machine only. The videos it plays are the user's study material and
stay here; what goes to the model is text: the state, and the guide of the player's role.
"""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel

from .. import library
from .. import state as S
from ..coach import agent as A
from ..coach import knowledge as K
from ..schema.video import VideoKind

STATIC = Path(__file__).parent / "static"
ID = re.compile(r"[a-z]+_[0-9a-f]{8}")
NOT_GAMES = (VideoKind.TEACHING, VideoKind.ARTICLE)  # the knowledge base, not games to coach
SESSIONS = 32  # how many pages' memories of what the coach said are kept
NEEDS = (("hud.json", "hok hud"), ("minimap.json", "hok map"), (S.STORE, "hok state"))


class Tick(BaseModel):
    session: str
    video_id: str
    t: float
    role: str | None = None


def credentials() -> str | None:
    """Where the SDK would find a way to sign its calls, as far as can be seen without making one."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "api_key"
    if os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return "auth_token"
    return "profile" if (Path.home() / ".config" / "anthropic").is_dir() else None


def create_app(coach: A.Coach | None = None) -> FastAPI:
    app = FastAPI(title="HoK coach", docs_url=None, redoc_url=None, openapi_url=None)
    coach = coach or A.Coach()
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
        return {"model": coach.model, "effort": coach.effort, "every_s": A.EVERY_S, "credentials": credentials(), "roles": K.ROLE_NAME, "guides": {r: K.books(r) for r in K.ROLE_NAME}}

    @app.post("/api/coach/tick")
    def tick(req: Tick):
        g = game(req.video_id, req.role)
        with lock:
            mine = said.setdefault(req.session, [])
            while len(said) > SESSIONS:
                said.pop(next(iter(said)))
        return coach.tick(g, req.t, mine)

    @app.get("/api/coach/prompt", response_class=PlainTextResponse)
    def prompt(video_id: str, t: float, role: str | None = None, session: str = ""):
        """What the coach would send the model at video time `t`, to read."""
        g = game(video_id, role)
        i = g.at(t)
        if i is None:
            raise HTTPException(409, "no game on screen yet at that time")
        req = coach.request(g, i, [x for x in said.get(session, []) if x.g < g.states[i]["g"]])
        return "\n".join([f"model: {req['model']}    effort: {req['output_config']['effort']}", "", "======== 每次都变的部分（这一刻的战局） ========", "", req["messages"][0]["content"], "", "======== 不变的部分（规则和知识库，模型会缓存） ========", "", req["system"][0]["text"]])

    return app


PORT = 8791


def port_free(port: int) -> bool:
    import socket

    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def serve(port: int = PORT, model: str = A.MODEL, effort: str = A.EFFORT, open_page: bool = False) -> None:
    import uvicorn

    if open_page:
        import webbrowser

        threading.Timer(1.0, webbrowser.open, [f"http://127.0.0.1:{port}"]).start()
    uvicorn.run(create_app(A.Coach(model=model, effort=effort)), host="127.0.0.1", port=port, log_level="warning")
