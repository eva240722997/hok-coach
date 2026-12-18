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
in the coach's voice (`coach.voice`), the sentence goes to the voice model on this
machine (`hok voice`), or to ElevenLabs when one of its voices is chosen.

Live use (`hok.live`): the page's 对局 menu also lists the phones and tablets adb sees.
Choosing one and pressing 开始 watches its screen (watching only: no touch, no key, no
sound is taken), shows it in the player's place, reads the game on it as it is played
and coaches it the same way. Starting, stopping and the screen's picture are for this
machine only (`here`): the page opened from another device at home shows the coach but
not the screen, unless the server was started with `--live-lan`.
"""

from __future__ import annotations

import re
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel

from .. import library
from .. import state as S
from ..coach import agent as A
from ..coach import clips as C
from ..coach import knowledge as K
from ..coach import voice as V
from ..live import screen as SC
from ..live import session as L
from ..schema.video import VideoKind

STATIC = Path(__file__).parent / "static"
ID = re.compile(r"[a-z]+_[0-9a-f]{8}")
NOT_GAMES = (VideoKind.TEACHING, VideoKind.ARTICLE)  # the knowledge base, not games to coach
SESSIONS = 32  # how many pages' memories of what the coach said are kept
UPLOAD_MAX = 500 * 1024 * 1024  # bytes of a recording loaded to make a voice of: half an hour of uncompressed sound
LOCAL = ("127.0.0.1", "localhost", "[::1]", "testserver")  # the names this machine's own browser reaches the page by (the last: the tests' client)
NEEDS = (("hud.json", "hok hud"), ("minimap.json", "hok map"), (S.STORE, "hok state"))  # deaths.json (`hok dead`) is not one: a layout without the portraits has none, and the game can still be watched


class Tick(BaseModel):
    session: str
    video_id: str
    t: float
    role: str | None = None
    hero: str | None = None  # the hero of the page's preset: the one the player says he plays, when it is not to be the one read off the screen
    span_s: float = A.EVERY_S  # how far back the states the coach is given go: to the page's last question
    mode: str = A.STANDARD.key  # what the player wants out of the game; the page starts a new session when it changes
    model: str | None = None  # one of the page's menu; the one the server was started with when not given


class Watch(BaseModel):
    serial: str  # a device `/api/live` lists
    record: bool = False  # also record the screen into the library


class Words(BaseModel):
    words: str = ""


class Say(BaseModel):
    text: str  # one sentence of a call, as the page shows it
    voice: str | None = None  # one of the voices `/api/voice` lists; the default one when not given


def create_app(coach: A.Coach | None = None, make=None, effort: str | None = None, voice: V.Voice | None = None, watch=None, live_lan: bool = False) -> FastAPI:
    """`coach` asks the model the server was started with; `make(model)` gives the coach for another model of the page's menu. `effort`: how hard every model thinks, each its own default when not given. `voice` says a call aloud. `watch(serial, record, model)` makes a live session; `live_lan`: a device's screen may also be started, stopped and seen from other machines."""
    voice = voice or V.Voices()
    live: dict = {"session": None}

    @asynccontextmanager
    async def life(_app):
        """When the coach ends, so do the things it started: the device being watched, and the voice model if the page's button started it."""
        yield
        if live["session"] is not None:
            live["session"].stop()
        getattr(voice, "close", lambda: None)()

    app = FastAPI(title="HoK coach", docs_url=None, redoc_url=None, openapi_url=None, lifespan=life)
    coach = coach or A.Coach(effort=effort)
    make = make or (lambda model: A.Coach(model=model, effort=effort))
    coaches = {coach.model: coach}
    offered = list(dict.fromkeys((*A.OFFERED, coach.model)))
    games: dict[tuple[str, str | None, str | None], A.Game] = {}
    said: dict[str, list[A.Said]] = {}
    lock = threading.Lock()
    watch = watch or (lambda serial, record, model: L.Session(serial, record, model=model))
    starting = threading.Lock()  # one device is watched at a time

    def here(request: Request) -> bool:
        """Whether the page was opened on this machine. A device's screen can show anything on it, so only this machine starts, stops and sees it; through a bridge to the home network every request comes from 127.0.0.1, and the name the page was reached by is what tells them apart."""
        host = request.headers.get("host", "")
        return live_lan or host.rsplit(":", 1)[0] in LOCAL or host in LOCAL

    def own_page(request: Request) -> None:
        origin = request.headers.get("origin")
        if origin and origin.split("://", 1)[-1] != request.headers.get("host"):  # another site's page, open in this machine's browser, asking in the player's name
            raise HTTPException(403, "not from the coach's own page")

    def keeper(request: Request) -> None:
        """For what only the person at this machine does: adding, hearing and removing the voices. The page opened here, whatever else was opened to the home network; a recording is somebody's voice."""
        host = request.headers.get("host", "")
        if not (host.rsplit(":", 1)[0] in LOCAL or host in LOCAL):
            raise HTTPException(403, "声音只能在运行教练的这台电脑上管理")
        own_page(request)

    def local(request: Request) -> None:
        if not here(request):
            raise HTTPException(403, "实时画面只能在运行教练的这台电脑上开关和观看（用 --live-lan 启动可以放开）")
        own_page(request)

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

    def game(video_id: str, role: str | None, hero: str | None = None) -> A.Game:
        role = role if role in K.ROLE_NAME else None
        hero = hero if hero and any(hero in names for names in K.pools().values()) else None  # a hero of the player's own list only: the name goes into a paid call
        if video_id == L.GAME_ID:  # the game being played
            session = live["session"]
            if session is None or not session.game.states:
                raise HTTPException(409, "实时模式还没有读到对局")
            session.game.role = role or session.guess
            session.game.hero = hero or session.game.seen  # the preset's hero, or the one the loading screen showed
            return session.game
        video(video_id)
        with lock:
            if (video_id, role, hero) not in games:
                try:
                    games[video_id, role, hero] = A.load(video_id, role, hero)
                except (FileNotFoundError, ValueError) as e:
                    raise HTTPException(409, str(e)) from None
            return games[video_id, role, hero]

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
    def states(video_id: str, role: str | None = None, hero: str | None = None):
        g = game(video_id, role, hero)
        return {"id": g.video_id, "hero": g.hero, "seen": g.seen, "role": g.role, "allies": g.allies, "enemies": g.enemies, "sites": S.sites_pov(), "lanes": S.lanes_pov(), "states": g.states}

    @app.get("/media/{video_id}")
    def media(video_id: str):
        video(video_id)
        return FileResponse(library.source_path(video_id))  # answers Range requests, so the player can seek

    @app.get("/api/live")
    def live_status(request: Request):
        """The devices adb sees, and the session, if one is on."""
        out = {"ok": True, "message": "", "devices": [], "session": None, "here": here(request), "sites": S.sites_pov(), "lanes": S.lanes_pov()}
        if not out["here"]:  # the address this machine's own browser opens the page at, for the person who came by the home network's name while sitting at it
            out["local"] = f"http://localhost:{(request.scope.get('server') or ('', 8791))[1]}"
        try:
            if not live.get("tools"):
                live["tools"] = SC.server()  # asked once: scrcpy is not installed or removed while the page is open
            out["devices"] = [d | {"known": bool(L.read_recordings(d["serial"]))} for d in SC.devices()]  # known: its HUD has been found in a recording, so its games can be read live
        except SC.ScreenError as e:
            out |= {"ok": False, "message": e.message}
        session = live["session"]
        out["session"] = session.status() if session else None
        return out

    @app.post("/api/live/start")
    def live_start(req: Watch, request: Request):
        local(request)
        with starting:
            old = live["session"]
            if old is not None:
                if old.serial == req.serial and old.screen.state == "on":
                    return {"session": old.status()}
                old.stop()
            try:
                found = {d["serial"]: d for d in SC.devices()}
                if req.serial not in found:
                    raise SC.ScreenError("no-device", f"adb 看不到 {req.serial}：接上线，打开 USB 调试")
                session = watch(req.serial, req.record, found[req.serial]["model"])
                session.start()
            except SC.ScreenError as e:
                live["session"] = None
                return JSONResponse({"error": e.why, "message": e.message}, status_code=409)
            live["session"] = session
            return {"session": session.status()}

    @app.post("/api/live/stop")
    def live_stop(request: Request):
        local(request)
        with starting:
            session = live["session"]
            if session is None:
                return {"session": None, "saved": None}
            saved = session.stop()
            return {"session": session.status(), "saved": saved}

    @app.get("/api/live/frame.jpg")
    def live_frame(request: Request):
        local(request)
        session = live["session"]
        picture = session.screen.jpeg() if session is not None else None
        if picture is None:
            raise HTTPException(404, "no picture")
        return Response(picture, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/live/states")
    def live_states(game: int = 0, after: int = 0):
        """The states of the game being played that the page does not have yet."""
        session = live["session"]
        if session is None:
            return {"session": None, "game": 0, "states": []}
        return session.states(game, after) | {"id": L.GAME_ID, "session": session.status()}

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
            "presets": K.presets(),  # a role and a hero of the player's own list, with how many cards the coach has about the hero
            "taught": K.taught(),  # ...and the same of every hero a video has taught, for a game played on another
            "guides": {r: K.books(r) for r in K.ROLE_NAME},
            "modes": {m.key: {"name": m.name, "gold_per_min": m.gold_per_min} for m in A.MODES.values()},
        }

    @app.get("/api/voice")
    def voice_status():
        return voice.status()

    @app.post("/api/voice/start")
    def voice_start(request: Request):
        """Starts the voice model on this machine. The page's button; the model loads behind, and `/api/voice` says how far it is."""
        own_page(request)
        try:
            return voice.start()
        except V.VoiceError as e:
            return JSONResponse({"error": e.error, "message": e.message}, status_code=e.status)

    @app.post("/api/voice/stop")
    def voice_stop(request: Request):
        own_page(request)
        return voice.stop()

    @app.post("/api/voice/say")
    def say(req: Say):
        try:
            audio, took = voice.say(req.text, req.voice)
        except V.VoiceError as e:
            return JSONResponse({"error": e.error, "message": e.message}, status_code=e.status)
        return Response(audio, media_type=took.get("type") or "audio/mpeg", headers={"Cache-Control": "no-store", "X-Voice-Chars": str(took["chars"]), "X-Voice-Cost": str(took["cost_usd"] or 0), "X-Voice-Seconds": str(took["latency_s"]), "X-Voice-Again": "1" if took.get("again") else "0"})

    @app.get("/voice")
    def voice_page():
        """The voices' own page: a recording is loaded and made a voice (`coach.clips`)."""
        return FileResponse(STATIC / "voice.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/voices")
    def voices_list(request: Request):
        keeper(request)
        return {"voices": C.listing(), "min_s": C.MIN_S, "max_s": C.MAX_S}

    @app.post("/api/voices")
    async def voices_add(request: Request, name: str = "", mine: bool = False, words: str = "", start: float | None = None, end: float | None = None, source: str = ""):
        """A recording, the request's body, made a voice. It must come as `application/octet-stream`: a form that another site's page could send by itself is not taken."""
        keeper(request)
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/octet-stream":
            raise HTTPException(415, "the recording goes as application/octet-stream")
        if int(request.headers.get("content-length") or 0) > UPLOAD_MAX:
            raise HTTPException(413, "录音文件太大了：最多 500 MB")
        with tempfile.NamedTemporaryFile(suffix=".recording", delete=False) as tmp:
            held, size = Path(tmp.name), 0
            async for chunk in request.stream():
                size += len(chunk)
                if size > UPLOAD_MAX:
                    break
                tmp.write(chunk)
        try:
            if size > UPLOAD_MAX:
                raise HTTPException(413, "录音文件太大了：最多 500 MB")
            return await run_in_threadpool(lambda: C.add(held, name, mine=mine, words=words, start=start, end=end, origin=Path(source).name[:120]))
        except C.Refused as e:
            return JSONResponse({"message": str(e)}, status_code=400)
        finally:
            held.unlink(missing_ok=True)

    @app.get("/api/voices/{name}/clip")
    def voices_clip(name: str, request: Request):
        keeper(request)
        found = C.clip(name)
        if found is None:
            raise HTTPException(404, "no such voice")
        return FileResponse(found, headers={"Cache-Control": "no-store"})

    @app.post("/api/voices/{name}/words")
    def voices_words(name: str, req: Words, request: Request):
        keeper(request)
        try:
            return C.set_words(name, req.words)
        except C.Refused as e:
            return JSONResponse({"message": str(e)}, status_code=404)

    @app.post("/api/voices/{name}/remove")
    def voices_remove(name: str, request: Request):
        """Out of the menu; the files are moved aside, not deleted."""
        keeper(request)
        try:
            return {"moved": C.remove(name)}
        except C.Refused as e:
            return JSONResponse({"message": str(e)}, status_code=404)

    @app.post("/api/coach/tick")
    def tick(req: Tick):
        g = game(req.video_id, req.role, req.hero)
        with lock:
            mine = said.setdefault(req.session, [])
            while len(said) > SESSIONS:
                said.pop(next(iter(said)))
        return pick(req.model).tick(g, req.t, mine, req.span_s, mode=A.mode_of(req.mode))

    @app.get("/api/coach/prompt", response_class=PlainTextResponse)
    def prompt(video_id: str, t: float, role: str | None = None, hero: str | None = None, session: str = "", span_s: float = A.EVERY_S, mode: str = A.STANDARD.key, model: str | None = None):
        """What the coach would send the model at video time `t`, to read."""
        g = game(video_id, role, hero)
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


def serve(port: int = PORT, model: str = A.MODEL, effort: str | None = None, open_page: bool = False, voice_model: str = V.MODEL, live_lan: bool = False) -> None:
    import uvicorn

    if open_page:
        import webbrowser

        threading.Timer(1.0, webbrowser.open, [f"http://127.0.0.1:{port}"]).start()
    uvicorn.run(create_app(A.Coach(model=model, effort=effort), effort=effort, voice=V.Voices(eleven=V.Voice(model=voice_model)), live_lan=live_lan), host="127.0.0.1", port=port, log_level="warning")
