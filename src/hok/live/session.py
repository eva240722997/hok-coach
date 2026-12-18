"""A live session: one device's screen watched, the game on it read as it is played, and recorded when asked.

    session = Session("R5XX000EXAM", record=True)
    session.start()                  # the pictures come at once; the readers load behind them
    session.states(game, after)      # what the page asks for every half second
    session.stop()                   # a recording goes into the library; its id comes back

The game is read only when the places of the HUD on this device's screen are known
(`profile_for`): from a recording of the same device that the recorded pipeline has read.
So the first game on a device is recorded, not coached:

    uv run hok live record           # or 录下来 on the page; then the hud, map, dead and state commands it names

A session only watches (`screen`): nothing here can touch the device.
"""

from __future__ import annotations

import shutil
import signal
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

from .. import library
from ..coach import agent as A
from ..paths import DATA
from ..schema.video import Source, VideoKind
from . import screen as SC
from .engine import EVERY_S, Engine, Profile, Readers

GAME_ID = "live"  # the live game's name where a recorded one has its video's id
BEING_MADE = DATA / "live"  # recordings while they are made; a finished one moves into the library
PACE_S = 0.05  # how often the newest picture is looked for
FAULTS = 20  # pictures in a row that could not be read before the reading is given up; the pictures go on
PAGE = 600  # states handed over at a time
STAGES = ("hud", "map", "dead", "state")  # what a recording is put through before it can be played back, and before its device can be coached live


def read_recordings(serial: str) -> list[str]:
    """The recordings of this device's screen in which the recorded pipeline has found the HUD, newest first."""
    mine = [m for m in library.all_videos() if m.source.type == "screen" and m.source.uri == f"adb:{serial}" and "hud_layout" in m.stages and "minimap_locate" in m.stages]
    return [m.id for m in sorted(mine, key=lambda m: m.added_at, reverse=True)]


def profile_for(serial: str) -> Profile | None:
    """Where the HUD sits on this device's screen: from its newest recording that the recorded pipeline has read."""
    for video_id in read_recordings(serial):
        try:
            return Profile.of_video(video_id)
        except (FileNotFoundError, KeyError, ValueError):
            continue  # not a game after all
    return None


def todo(video_id: str) -> list[str]:
    return [f"uv run hok {stage} {video_id}" for stage in STAGES]


class Recording:
    """scrcpy writing the device's screen into a file, until stopped."""

    def __init__(self, serial: str, folder: Path = BEING_MADE):
        self.serial = serial
        self.path = folder / f"{serial}_{datetime.now():%Y%m%d_%H%M%S}.mkv"
        self.proc: subprocess.Popen | None = None
        self.started = 0.0
        self.said = ""

    def start(self) -> None:
        self.proc = SC.record(self.serial, self.path)
        self.started = time.monotonic()
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self) -> None:
        for line in self.proc.stdout:  # drained, or a full pipe would stop scrcpy
            if line.strip():
                self.said = line.strip()

    def status(self) -> dict:
        on = self.proc is not None and self.proc.poll() is None
        return {"on": on, "seconds": round(time.monotonic() - self.started) if on else 0, "said": "" if on else self.said[-200:]}

    def stop(self) -> Path | None:
        """End the recording. Gives the file when it holds something."""
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)  # as Ctrl-C: scrcpy closes its file properly
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
        return self.path if self.path.exists() and self.path.stat().st_size > 0 else None


def keep(path: Path, serial: str, model: str = "") -> dict:
    """Put a finished recording into the library as one of the player's own games. Gives its id and what is run on it next."""
    mp4 = path.with_suffix(".mp4")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg and path.suffix.lower() != ".mp4":  # the same pictures in a file the browser plays
        done = subprocess.run([ffmpeg, "-v", "error", "-y", "-i", str(path), "-c", "copy", "-movflags", "+faststart", str(mp4)], capture_output=True, text=True, timeout=600)
        if done.returncode == 0 and mp4.exists() and mp4.stat().st_size > 0:
            path.unlink()
            path = mp4
        else:
            mp4.unlink(missing_ok=True)
    title = f"{model or serial} {datetime.now():%Y-%m-%d %H:%M}"
    try:
        meta, _ = library.add_file(path, VideoKind.MY_GAME, title=title, move=True, source=Source(type="screen", uri=f"adb:{serial}", original_name=path.name))
    except Exception as e:  # noqa: BLE001  a file that is no video (a recording cut off at once): it stays where it is, and that is said
        return {"id": None, "file": str(path), "message": f"录下来的文件放不进库里：{type(e).__name__}: {e}"}
    return {"id": meta.id, "title": meta.title, "duration_s": meta.probe.duration_s if meta.probe else None, "todo": todo(meta.id)}


class Session:
    """One device's screen being watched. One at a time: the server holds it."""

    def __init__(self, serial: str, record: bool = False, *, model: str = "", screen=None, readers: Readers | None = None, profile: Profile | None = None, recording=None):
        self.serial, self.model = serial, model
        self.screen = screen or SC.Screen(serial)
        self.recording = recording if recording is not None else (Recording(serial) if record else None)
        self.profile, self._readers = profile, readers
        self.engine: Engine | None = None
        self.reading = "loading"  # loading, on, no-profile, failed
        self.error = ""
        self.game_no = 0  # counts the matches seen: the page starts afresh when it changes
        self.game = A.Game(GAME_ID, None, None, [], [], [])
        self.guess: str | None = None  # the role the player's own list has this game's hero under
        self.saved: dict | None = None  # what became of the recording
        self._match = None
        self._slot: int | None = None  # the half second of the last picture read
        self._faults = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.screen.start()
        if self.recording is not None:
            try:
                self.recording.start()
            except SC.ScreenError:
                self.screen.stop()
                raise
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        if self._load():
            while not self._stop.wait(PACE_S) and self._look():
                pass

    def _load(self) -> bool:
        """The readers for this device, when its HUD is known. They take a few seconds to load; the pictures are shown meanwhile."""
        try:
            profile = self.profile or profile_for(self.serial)
            if profile is None:
                self.reading = "no-profile"
                return False
            self.engine = Engine(profile, self._readers or Readers(), None, GAME_ID)
            self.reading = "on"
        except Exception as e:  # noqa: BLE001  said in the status, not lost with the thread
            self.reading, self.error = "failed", f"{type(e).__name__}: {e}"
        return self.reading == "on"

    def _look(self) -> bool:
        """Read the newest picture, when it is the first of its half second. False when the reading is given up."""
        got = self.screen.frame()
        if got is None or self.screen.state != "on":
            return True
        t, frame = got
        if int(t / EVERY_S) == self._slot:  # this half second has had its picture; a still screen sends no new one
            return True
        self._slot = int(t / EVERY_S)
        try:
            out = self.engine.feed(t, frame)
            self._faults = 0
        except Exception as e:  # noqa: BLE001  one picture that cannot be read is not the end of the game
            self._faults, self.error = self._faults + 1, f"{type(e).__name__}: {e}"
            if self._faults >= FAULTS:
                self.reading = "failed"
                return False
            return True
        if out:
            self._take(out)
        return True

    def _take(self, state: dict) -> None:
        if state["m"] != self._match:  # another match: another game for the coach
            self._match = state["m"]
            roster = self.engine.roster
            me = roster.get("me")
            self.guess = A.role_of(me)
            self.game = A.Game(GAME_ID, self.guess, me, [h for h in roster.get("ally") or [] if h != me], list(roster.get("enemy") or []), [])
            self.game_no += 1
        self.game.states.append(state)
        self.game.times.append(state["t"])

    def states(self, game_no: int = 0, after: int = 0) -> dict:
        """The states of the game being played, from number `after` on; all of them when the page's game is not this one."""
        g, n = self.game, self.game_no
        start = max(0, after) if game_no == n else 0
        return {"game": n, "hero": g.seen, "role": self.guess, "allies": g.allies, "enemies": g.enemies, "from": start, "states": g.states[start : start + PAGE]}  # the hero the screen showed and the role the player's list has him under: what a preset of the page says instead is the page's own

    def status(self) -> dict:
        engine = self.engine.status() if self.engine else {}
        return {
            "serial": self.serial,
            "model": self.model,
            "screen": self.screen.status(),
            "reading": self.reading,  # loading, on, no-profile (this device's HUD is not known yet), failed
            "why": engine.get("why", ""),  # while reading: what stands between the pictures and a state (no-game, shape), or "" when states are made
            "profile": engine.get("profile"),
            "heroes": engine.get("heroes", False),
            "deaths": engine.get("deaths", False),
            "took_ms": engine.get("took_ms"),
            "game": self.game_no,
            "states": len(self.game.states),
            "hero": self.game.seen,
            "recording": self.recording.status() if self.recording is not None else None,
            "saved": self.saved,
            "error": self.error,
        }

    def stop(self) -> dict | None:
        """End it. A recording is put into the library; what became of it is given back."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self.screen.stop()
        if self.recording is not None and self.saved is None:
            path = self.recording.stop()
            self.saved = keep(path, self.serial, self.model) if path else {"id": None, "message": "没有录到画面" + (f"（{self.recording.said[-120:]}）" if self.recording.said else "")}
        return self.saved
