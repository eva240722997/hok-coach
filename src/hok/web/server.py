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
import time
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
from ..paths import DATA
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


def link(serial: str, port: int, adb=SC.adb) -> str:
    """Keep the tablet's way to this server: "kept" (it was there), "made" (it was missing), "away" (no tablet).

    The tablet's buttons ask `127.0.0.1:port` on the tablet itself, which `adb reverse` carries here; the
    server listens to this machine alone. That rule belongs to the adb connection: when the tablet leaves
    the Wi-Fi and comes back the connection is a new one and the rule is gone, and the buttons said 连不上
    until it was made again by hand (2026-12-21, 19:48 to 19:57). A serial that is an address (10.0.0.x:5555)
    is also connected to again when adb has given it up -- that one address, never a search of the network.
    """
    want = f"tcp:{port} tcp:{port}"
    try:
        if not any(d["serial"] == serial and d["ready"] for d in SC.devices()):
            if ":" not in serial or "connected" not in adb("connect", serial, timeout=4.0).stdout:
                return "away"
        if want in adb("reverse", "--list", serial=serial, timeout=4.0).stdout:
            return "kept"
        return "made" if adb("reverse", f"tcp:{port}", f"tcp:{port}", serial=serial, timeout=4.0).returncode == 0 else "away"
    except (SC.ScreenError, OSError):
        return "away"


LAST_TABLET = DATA / "live" / "tablet.txt"  # the address the buttons were last kept linked for; stays on this machine


def keep_link(live: dict, port: int, link=link, last: Path = LAST_TABLET) -> float:
    """One look at the tablet's way to this server; answers how many seconds may go by before the next.

    For the tablet the aim plays on. Until a press has said which that is (and after one that failed): the address it
    was the last time, kept in a file, else the one linked before, else the first ready device with a profile. Without
    the file a server started while the tablet was off (2026-12-22, 04:54) would never have connected to it again, for
    adb does not list a tablet that is away. One that is away is asked for less often.
    """
    playing = live.get("aim_serial")
    kept = last.read_text(encoding="utf-8").strip() if last.exists() else ""
    names = [playing] if playing else [kept, live.get("link_serial"), *(d["serial"] for d in SC.devices() if d["ready"] and L.profile_for(d["serial"]))]
    wait = 3.0
    for serial in dict.fromkeys(filter(None, names)):
        live["link"] = (time.time(), link(serial, port))
        if live["link"][1] != "away":
            live["link_serial"] = serial
            if serial == playing and ":" in serial and serial != kept:
                last.parent.mkdir(parents=True, exist_ok=True)
                last.write_text(serial + "\n", encoding="utf-8")
            break
        wait = 10.0
    return wait


def create_app(coach: A.Coach | None = None, make=None, effort: str | None = None, voice: V.Voice | None = None, watch=None, live_lan: bool = False, port: int | None = None) -> FastAPI:
    """`coach` asks the model the server was started with; `make(model)` gives the coach for another model of the page's menu. `effort`: how hard every model thinks, each its own default when not given. `voice` says a call aloud. `watch(serial, record, model)` makes a live session; `live_lan`: a device's screen may also be started, stopped and seen from other machines."""
    voice = voice or V.Voices()
    live: dict = {"session": None}
    aims: dict = {}  # one aim loop per device, started by a press of the floating button (hok.live.aim)
    aims_lock = threading.Lock()

    def aim_of(serial: str):
        """The one aim of a device, made the first time it is asked for.

        Requests are served on several threads, and the tablet's button asks every 0.3 s: two that came
        while the first aim was still being made each made one, and each opened its own screen -- two
        video streams off the tablet and two readers of them, of which one served nobody (found 2026-12-21
        as two scrcpy servers started in the same second). So: one maker at a time.
        """
        aim = aims.get(serial)
        if aim is None:
            with aims_lock:
                aim = aims.get(serial)
                if aim is None:
                    from ..live import aim as M

                    aim = aims[serial] = M.Aim(serial)
        return aim

    taps: dict = {}  # the last tap a device sent: (when, x, y, what it did)

    @asynccontextmanager
    async def life(_app):
        """When the coach ends, so do the things it started: the device being watched, and the voice model if the page's button started it."""
        ended = threading.Event()

        def keep() -> None:
            wait = 3.0
            while not ended.wait(wait):
                try:
                    wait = keep_link(live, port)
                except Exception:  # noqa: BLE001  a look that fails is tried again
                    pass

        if port is not None:
            threading.Thread(target=keep, daemon=True).start()
        yield
        ended.set()
        if live["session"] is not None:
            live["session"].stop()
        for aim in aims.values():
            aim.close()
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

    def aim_now():
        """The aim of the device being played, or None: the watched session's device, else the one found the
        last time, else the first ready device adb shows that has a profile. `adb devices` takes 30 to 40 ms,
        so it is asked once and not before every press; a press that fails forgets the answer."""

        serial = live.get("session").serial if live.get("session") is not None else None
        if not serial:
            serial = live.get("aim_serial")
        if not serial:
            for d in SC.devices():
                if d["ready"] and L.profile_for(d["serial"]):
                    serial = d["serial"]
                    break
            live["aim_serial"] = serial
        if not serial:
            return None
        aim = aim_of(serial)
        return aim

    @app.get("/cast")
    def cast(skill: str = "", dry: int = 0, tap: str = "", wait: int = 0, what: str = "", first: str = "", by: str = "", request: Request = None):
        """One auto-aimed cast: what the tablet's floating button asks for, and what curl asks for by hand.

        Not limited to this machine: the tablet on the home network presses it. It reads the device's screen
        (no coach model is asked, nothing is spent), picks the most valuable enemy in reach and presses the
        skill that reaches him -- `hok.live.aim`.
        """
        try:
            aim = aim_now()
            if aim is None:
                return {"ok": False, "why": "没有可瞄准的设备：adb 看不到平板，或这台设备还没录过一场对局"}
            if tap:
                try:
                    tx, ty = (float(v) for v in tap.split(","))
                except ValueError:
                    return {"ok": False, "why": "tap 要写成 x,y（设备像素）"}
                return aim.cast_toward(tx, ty, dry=bool(dry))
            # `first`: "x,y" on the picture (px) -- the enemy standing nearest that place is the one that matters most
            try:
                at = tuple(float(v) for v in first.split(",")) if first else None
            except ValueError:
                at = None
            # no skill named (the tablet's Kill button sends none or "auto"): the cast picks the skill itself
            got = aim.cast(skill=None if skill in ("", "auto") else skill, dry=bool(dry), what=what if what in ("hero", "post") else None, first=at if at and len(at) == 2 else None)
            if not dry:  # the last presses and what became of each, for "why did my press do nothing" (/api/aim/recent)
                recent = live.setdefault("casts", [])
                recent.append({"t": round(time.time(), 2), "asked": skill or "auto", "by": by[:12], **{k: got.get(k) for k in ("ok", "why", "skill", "kind", "off", "d", "src", "note", "n", "seen", "ready", "left")}, "ms": (got.get("ms") or {}).get("total"), "held": (got.get("ms") or {}).get("held")})
                del recent[:-60]
            if wait and got.get("ok") and not dry and got.get("src") == "sight":
                got["outcome"] = aim.outcome()  # the bench waits for the swords: did the game mark him?
            return got
        except Exception as e:  # noqa: BLE001  the bench reads JSON: a 500 would only say "not JSON"
            live["aim_serial"] = None  # the device may be gone: the next press asks adb again
            return {"ok": False, "why": f"{type(e).__name__}: {e}"}

    @app.get("/api/aim/status")
    def aim_status():
        """What the tablet's buttons show between presses: is something in reach of each (`Aim.status`).

        Asked a few times a second by the tablet's window, which paints a button green when a press would
        find a target and red when it would not. Reads the screen and touches nothing.
        """
        try:
            aim = aim_now()
            if aim is None:
                return {"camp": False, "auto": False, "farm": False, "why": "没有可瞄准的设备"}
            return aim.status()
        except Exception as e:  # noqa: BLE001
            live["aim_serial"] = None
            return {"camp": False, "auto": False, "farm": False, "why": f"{type(e).__name__}: {e}"}

    @app.get("/aim")
    def aim_page():
        """The aim bench: the Mac page the player tries casts from, before the tablet has a floating button."""
        return FileResponse(STATIC / "aim.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/aim/buttons")
    def aim_buttons():
        """The floating buttons the tablet's window should draw: from the hero's own calibration entry."""
        from ..live import aim as M

        hero = ""
        for aim in aims.values():
            if aim.hero:
                hero = aim.hero
                break
        if not hero:
            serial = live.get("session").serial if live.get("session") is not None else None
            if not serial:
                for d in SC.devices():
                    if d["ready"] and L.profile_for(d["serial"]):
                        serial = d["serial"]
                        break
            if serial:
                aim = aim_of(serial)
                try:
                    aim.open()
                    if aim.known is None:
                        aim.see()
                    hero = aim.hero
                except SC.ScreenError:
                    hero = ""
        if hero not in M.CALIB and len(M.CALIB) == 1:
            hero = next(iter(M.CALIB))  # the minimap did not name the hero (his marker under another's): the only calibrated one is being played, as the cast takes it
        calib = M.CALIB.get(hero)
        if calib is None:
            return {"hero": hero, "preset": "", "calibrated": False, "buttons": [], "why": f"{hero or '这位英雄'}还没有校准参数"}
        return {"hero": hero, "preset": calib.get("preset", hero), "calibrated": True, "buttons": calib.get("vbuttons", [])}

    @app.post("/api/aim/buttons")
    async def aim_buttons_save(request: Request):
        """Where the player moved the floating buttons to: written into that hero's preset."""
        from ..live import aim as M

        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            raise HTTPException(400, "json please") from None
        hero = body.get("hero") or next((a.hero for a in aims.values() if a.hero), "")
        if hero not in M.CALIB and len(M.CALIB) == 1:
            # As the list above and the cast take it: the minimap's 14 px avatar misnames the hero now and then
            # (干将莫邪 was "韩信" on 2026-12-21, the save was refused with 404, and four seconds later the app
            # drew the buttons back where they had been: "I moved it and it moved back").
            hero = next(iter(M.CALIB))
        if not hero or hero not in M.CALIB:
            raise HTTPException(404, f"no preset for {hero or '?'}")
        before = {b["skill"]: b for b in M.CALIB[hero].get("vbuttons", [])}
        out = []
        for b in body.get("buttons", []):
            skill = str(b.get("skill"))
            old = before.get(skill, {})
            out.append({
                "skill": skill,
                "label": b.get("label", old.get("label", skill)),
                "x": float(b.get("x", old.get("x", 100.0))),
                "y": float(b.get("y", old.get("y", 400.0))),
                "r": float(b.get("r", old.get("r", 82.0))),
            })
        if not out:
            raise HTTPException(400, "no buttons")
        M.save_preset(hero, vbuttons=out)
        M.CALIB[hero]["vbuttons"] = out
        return {"ok": True, "hero": hero, "buttons": out}

    @app.get("/api/aim/tune")
    def aim_tune(gain: float = -1.0, flight: float = -1.0, bias: float = 99.0, gx: float = 9999.0, gy: float = 9999.0, learn: int = -1, far: int = -1, dragk: float = -1.0):
        """Set what the aim is being tried out with (an automatic sweep changes one of these at a time)."""
        from ..live import aim as M

        out = {"gain": M.LEAD_GAIN, "flight": M.FLIGHT_DEV_PX_PER_S}
        if learn in (0, 1):
            M.LEARN = bool(learn)
        if far in (0, 1):
            M.FAR = bool(far)
        if dragk > 0:
            M.DRAG_K = float(dragk)
        if gain >= 0:
            M.LEAD_GAIN = float(gain)
        if flight > 0:
            M.FLIGHT_DEV_PX_PER_S = float(flight)
        if bias != 99.0 or gx != 9999.0 or gy != 9999.0:
            hero = next((a.hero for a in aims.values() if a.hero in M.CALIB), "")
            if not hero:  # a picture that misreads the avatar (瑶 for 干将莫邪): fall back to the only calibrated hero
                hero = next(iter(M.CALIB))
            cur = M.CALIB[hero]
            learned = dict(cur.get("learned", {}))
            if bias != 99.0:
                learned["bias"] = float(bias)
            g = learned.get("ground", list(cur.get("ground", (-25.0, 90.0))))
            if gx != 9999.0:
                g[0] = float(gx)
            if gy != 9999.0:
                g[1] = float(gy)
            learned["ground"] = g
            cur["learned"] = learned
            M.save_preset(hero, learned=learned)
        out |= {"gain_now": M.LEAD_GAIN, "flight_now": M.FLIGHT_DEV_PX_PER_S}
        return out

    @app.get("/api/aim/stats")
    def aim_stats():
        """How the aim is doing and what it has taught itself: per hero, its casts, its hits, what the fit found."""
        import json as _json

        from ..live import aim as M

        out = []
        for hero, calib in M.CALIB.items():
            path = M._log_path(hero)
            samples = []
            if path.exists():
                try:
                    samples = _json.loads(path.read_text(encoding="utf-8"))
                except ValueError:
                    samples = []
            hits = sum(1 for s in samples if s.get("hit"))
            out.append({
                "hero": hero,
                "preset": calib.get("preset", hero),
                "casts": len(samples),
                "hits": hits,
                "hit_rate": round(hits / len(samples), 3) if samples else None,
                "learned": calib.get("learned"),
                "score": calib.get("score"),
                "n": calib.get("n"),
                "last": samples[-8:],
                # the casts judged by the swords' mark (the dummy loses no health, so the bar never said a hit)
                "marked": (lambda ms: {"casts": len(ms), "hits": sum(1 for m in ms if m.get("hit")), "both": sum(1 for m in ms if m.get("double")),
                                       "hit_rate": round(sum(1 for m in ms if m.get("hit")) / len(ms), 4) if ms else None})(
                    [m for m in samples if m.get("judge") == "mark" and not m.get("stale") and m.get("hidden", 0) < 0.15 and m.get("kind") != "bench"][-300:]),
            })
        return {"heroes": out}

    @app.get("/api/aim/presets")
    def aim_presets():
        """Every preset on this machine: one JSON a hero in data/aim (its calibration and its floating buttons)."""
        from ..live import aim as M

        return {
            "dir": str(M.PRESETS),
            "presets": [
                {"hero": hero, "preset": c.get("preset", hero), "buttons": c.get("vbuttons", []), "file": f"{hero}.json"}
                for hero, c in M.CALIB.items()
            ],
        }

    @app.get("/api/aim/frame.jpg")
    def aim_frame():
        """The device's screen as the aim loop sees it, for the aim bench's picture."""

        serial = live.get("session").serial if live.get("session") is not None else None
        if not serial:
            for d in SC.devices():
                if d["ready"] and L.profile_for(d["serial"]):
                    serial = d["serial"]
                    break
        if not serial:
            raise HTTPException(404, "no device")
        aim = aim_of(serial)
        picture = None
        try:
            aim.open()
            picture = aim.screen.jpeg() if aim.screen is not None else None
        except SC.ScreenError as e:
            raise HTTPException(409, e.message) from None
        except Exception as e:  # noqa: BLE001  a picture that cannot be taken is a 409, never a 500 body
            raise HTTPException(409, f"{type(e).__name__}: {e}") from None
        if picture is None:
            raise HTTPException(404, "no picture")
        return Response(picture, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    def _bench_aim(request: Request):
        """The aim loop of the device on the bench. The bench is for this machine only: it moves the hero and holds skills."""

        if not here(request):
            raise HTTPException(403, "测试台只能在运行教练的这台电脑上用")
        serial = live.get("session").serial if live.get("session") is not None else None
        if not serial:
            for d in SC.devices():
                if d["ready"] and L.profile_for(d["serial"]):
                    serial = d["serial"]
                    break
        if not serial:
            raise HTTPException(404, "no device")
        aim = aim_of(serial)
        return aim

    @app.get("/api/aim/full.jpg")
    def aim_full(request: Request, q: int = 92):
        """The device's screen at the size the aim reads it, for the measuring scripts."""
        import cv2

        aim = _bench_aim(request)
        try:
            aim.open()
            got = aim.screen.frame() if aim.screen is not None else None
        except SC.ScreenError as e:
            raise HTTPException(409, e.message) from None
        if got is None:
            raise HTTPException(404, "no picture")
        ok, buf = cv2.imencode(".jpg", got[1], [cv2.IMWRITE_JPEG_QUALITY, int(q)])
        return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store", "X-Frame-T": f"{got[0]:.3f}"})

    @app.get("/api/aim/shot")
    def aim_shot(request: Request, skill: str, deg: float, len: float = 300.0, hold: float = 0.5, after: float = 1.5, tag: str = ""):  # noqa: A002
        """One bench gesture with every picture around it kept (`Aim.shot`)."""
        aim = _bench_aim(request)
        try:
            return aim.shot(skill, deg, len, hold=min(hold, 3.0), after=min(after, 4.0), tag=re.sub(r"[^\w.-]", "_", tag)[:60])
        except SC.ScreenError as e:
            return {"ok": False, "why": e.message}

    @app.get("/api/aim/walk")
    def aim_walk(request: Request, deg: float, secs: float = 0.5, reach: float = 170.0):
        """Push the movement stick for a moment (`Aim.walk`): the bench's way to its next place."""
        aim = _bench_aim(request)
        try:
            return aim.walk(deg, min(secs, 5.0), reach)
        except SC.ScreenError as e:
            return {"ok": False, "why": e.message}

    @app.get("/api/aim/look")
    def aim_look(request: Request):
        """What the aim sees right now (`Aim.view`): the hero, the enemies on the ground, the ways to hit each."""
        aim = _bench_aim(request)
        try:
            aim.open()
            frame = aim._picture()
            # "wait": seconds until the last cast's mark is off the enemy and a new cast can be judged
            v = aim.view(frame, posts=True, whole=True)
            return v | {"enemies": aim.everybody(frame, v), "camp": aim.camp(frame), "wait": round(max(0.0, getattr(aim, "_marked_until", 0.0) - time.monotonic()), 2)}
        except SC.ScreenError as e:
            return {"ok": False, "why": e.message}

    @app.get("/api/aim/try")
    def aim_try(request: Request, deg: float, skill: str = "3", what: str = "hero", press: float = -1.0, hold: float = -1.0, gap: float = -1.0, steps: int = 0):
        """The bench fires one direction, whatever the geometry says, and waits for the outcome: what hits is measured with it.

        `press`, `hold`, `gap` (seconds) and `steps` give the drag other timings than the usual, to find how short a drag the game reads.
        """
        gesture = {k: v for k, v in (("press", press), ("hold", hold), ("gap", gap)) if v >= 0} | ({"steps": steps} if steps > 0 else {})
        aim = _bench_aim(request)
        try:
            aim.open()
            aim.bench_only()
            got = aim.cast(skill=skill, deg=deg, what=what if what in ("hero", "post") else None, gesture=gesture or None)
            if got.get("ok") and got.get("src") == "sight":
                got["outcome"] = aim.outcome()
            return got
        except SC.ScreenError as e:
            return {"ok": False, "why": e.message}

    @app.get("/api/aim/recent")
    def aim_recent():
        """The last presses of the cast button and what became of each (cast, or why not)."""
        return {"casts": live.get("casts", []), "wave": [e for a in aims.values() for e in getattr(a, "wave_log", [])][-60:]}

    @app.get("/api/aim/lag")
    def aim_lag(request: Request, skill: str = "3"):
        """How long from a touch to the picture that shows it (`Aim.lag`): a skill is pressed and cancelled, never cast."""
        aim = _bench_aim(request)
        try:
            return aim.lag(skill)
        except SC.ScreenError as e:
            return {"ok": False, "why": e.message}

    @app.get("/api/aim/finger")
    def aim_finger(request: Request, a: str, x: float = 0.0, y: float = 0.0):
        """One touch event of a bench gesture (`Aim.finger`): down, move, up, or cancel."""
        aim = _bench_aim(request)
        try:
            return aim.finger(a, x, y)
        except SC.ScreenError as e:
            return {"ok": False, "why": e.message}

    @app.get("/tap")
    def tap(x: float, y: float, cast: int = 1):
        """Where the player's finger just landed (device px): put that tap into the game, then cast that way.

        The floating window of `tools/aim_apk` eats the tap so it can report it; this hands it back to the game
        (an ordinary tap: the hero attacks) and then aims and presses a skill at the same place.
        """
        from ..live import aim as M

        serial = live.get("session").serial if live.get("session") is not None else None
        if not serial:
            for d in SC.devices():
                if d["ready"] and L.profile_for(d["serial"]):
                    serial = d["serial"]
                    break
        if not serial:
            return {"ok": False, "why": "没有可瞄准的设备"}
        aim = aim_of(serial)
        t0 = time.monotonic()
        if not cast:  # a tap outside the aim circle: only hand it back to the game
            aim = aim_of(serial)
            try:
                aim.open()
                if aim.known is None:
                    aim.see()
                hero, _, _ = aim.known
                aim.tap_back(x, y, M.CALIB.get(hero) or next(iter(M.CALIB.values())))
            except SC.ScreenError as e:
                return {"ok": False, "why": e.message}
            return {"ok": True, "tap_only": True, "ms": int((time.monotonic() - t0) * 1000)}
        last = taps.get(serial)
        if last is not None and abs(last[1] - x) < 40 and abs(last[2] - y) < 40 and t0 - last[0] < 0.25:
            return last[3] | {"again": True}  # the same tap told twice (a finger rolls): one cast
        out = aim.cast_toward(x, y)
        out = out | {"ms": int((time.monotonic() - t0) * 1000)}
        if out.get("ok"):
            # hand the player's own tap back to the game (the hero attacks) -- after this answer, so it costs the cast nothing
            calib = M.CALIB.get(aim.known[0]) if aim.known else next(iter(M.CALIB.values()))
            threading.Thread(target=_tap_back, args=(aim, x, y, calib), daemon=True).start()
        taps[serial] = (t0, x, y, out)
        print(f"[tap] {time.strftime('%H:%M:%S')} x={int(x)} y={int(y)} -> {out.get('skill') or out.get('why')} drag={out.get('drag')} ({time.monotonic() - t0:.2f}s)", flush=True)
        return out

    def _tap_back(aim, x: float, y: float, calib: dict) -> None:
        try:
            aim.tap_back(x, y, calib)
        except Exception:  # noqa: BLE001  the cast already went out; a lost tap-back is not worth a 500
            pass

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
    uvicorn.run(create_app(A.Coach(model=model, effort=effort), effort=effort, voice=V.Voices(eleven=V.Voice(model=voice_model)), live_lan=live_lan, port=port), host="127.0.0.1", port=port, log_level="warning")
