import socket
import struct
import threading
import time
from fractions import Fraction

import numpy as np
import pytest

from hok.live import screen as S

av = pytest.importorskip("av")


def h264(shades: list[int], size: tuple[int, int] = (64, 48)) -> list[bytes]:
    """A real H.264 stream, one packet a picture, each picture one flat grey."""
    enc = av.CodecContext.create("libx264", "w")
    enc.width, enc.height, enc.pix_fmt, enc.time_base = size[0], size[1], "yuv420p", Fraction(1, 10)
    enc.options = {"tune": "zerolatency", "preset": "ultrafast", "bf": "0"}
    out = []
    for i, shade in enumerate(shades):
        frame = av.VideoFrame.from_ndarray(np.full((size[1], size[0], 3), shade, np.uint8), format="bgr24")
        frame.pts = i
        out += [bytes(p) for p in enc.encode(frame)]
    return out + [bytes(p) for p in enc.encode(None)]


def framed(pictures: list[bytes], size: tuple[int, int] = (64, 48), config: bytes = b"") -> bytes:
    """The pictures as scrcpy's server sends them: the codec, the size, then each packet behind its twelve bytes."""
    out = b"h264" + struct.pack(">III", 0x80000000, *size)
    if config:
        out += struct.pack(">QI", S.CONFIG, len(config)) + config
    for i, p in enumerate(pictures):
        out += struct.pack(">QI", (S.KEY if i == 0 else 0) | (i * 100_000), len(p)) + p
    return out


def reader(data: bytes):
    at = [0]

    def read(n: int) -> bytes:
        part = data[at[0] : at[0] + n]
        at[0] += len(part)
        return part

    return read


def test_the_stream_is_taken_apart_into_sizes_parameter_sets_and_frames_and_a_cut_ends_it_quietly():
    pictures = h264([40, 120, 200])
    data = framed(pictures, config=b"\x00\x00\x00\x01sps")
    got = list(S.packets(reader(data)))
    assert got[0] == ("size", 64, 48) and got[1] == ("config", b"\x00\x00\x00\x01sps")
    assert [(kind, t, key, len(d)) for kind, t, key, d in got[2:]] == [("frame", 0.0, True, len(pictures[0])), ("frame", 0.1, False, len(pictures[1])), ("frame", 0.2, False, len(pictures[2]))]
    assert len(list(S.packets(reader(data[:-5])))) == len(got) - 1  # the cable pulled in the middle of a packet: what came whole is kept
    assert list(S.packets(reader(b"h2"))) == []
    turned = framed(pictures[:1]) + struct.pack(">III", 0x80000000, 48, 64)  # the device turned: a new size in the middle of the stream
    assert [x for x in S.packets(reader(turned)) if x[0] == "size"] == [("size", 64, 48), ("size", 48, 64)]
    with pytest.raises(S.ScreenError) as e:
        list(S.packets(reader(b"av1\x00" + data[4:])))
    assert e.value.why == "stream"
    with pytest.raises(S.ScreenError):  # read out of step, as with another version's framing: said, not decoded as garbage
        list(S.packets(reader(b"h264" + struct.pack(">QI", 0, 1 << 30))))


def test_every_packet_becomes_a_picture_at_once():
    decoder = S.Decoder()
    shades = []
    for kind, *rest in S.packets(reader(framed(h264([40, 120, 200])))):
        if kind == "frame":
            frames = decoder.feed("frame", rest[2])
            assert len(frames) == 1  # not held back for the packet after it: the newest frame is the screen now
            shades.append(int(frames[0].to_ndarray(format="bgr24").mean()))
    assert [abs(a - b) <= 4 for a, b in zip(shades, [40, 120, 200])] == [True] * 3
    assert decoder.feed("frame", b"\x00\x00\x00\x01garbage") == []  # a packet that cannot be decoded is one frame less, not the end


def test_the_screen_is_only_watched():
    args = S.command("5.0.1", "0000abcd")
    assert args[:5] == [f"CLASSPATH={S.ON_DEVICE}", "app_process", "/", "com.genymobile.scrcpy.Server", "5.0.1"]
    assert "control=false" in args and "audio=false" in args and "power_on=false" in args  # no channel for a touch or a key, no sound taken, the device not woken
    assert not any(a.startswith("control=") and a != "control=false" for a in args)
    assert "max_fps=30" in args and S.Screen("T")._recent.maxlen >= 3 * S.FPS  # the rate the player asked for, and the rate shown is counted over three seconds of it
    assert {"--no-control", "--no-audio", "--no-window", "--no-power-on"} <= set(S.WATCH_ONLY)  # and the same for a recording


def test_the_devices_adb_sees_and_which_can_be_read(monkeypatch):
    listing = "List of devices attached\nR5XX000EXAM            device usb:1-1 product:gts8pwifixx model:SM_X800 device:gts8pwifi transport_id:76\n0123456789ABCDEF       unauthorized usb:1-2 transport_id:77\n\n"
    monkeypatch.setattr(S, "adb", lambda *a, **k: type("R", (), {"stdout": listing, "returncode": 0})())
    assert S.devices() == [{"serial": "R5XX000EXAM", "state": "device", "ready": True, "model": "SM X800"}, {"serial": "0123456789ABCDEF", "state": "unauthorized", "ready": False, "model": "0123456789ABCDEF"}]
    monkeypatch.undo()
    monkeypatch.setattr(S.shutil, "which", lambda name: None)
    with pytest.raises(S.ScreenError) as e:
        S.adb("devices")
    assert e.value.why == "no-adb"


class Device:
    """A device that is not there: adb's answers, and a socket that sends a stream as adb's forward does."""

    def __init__(self, data: bytes, state: str = "device"):
        self.data, self.state, self.calls, self.connections = data, state, [], 0
        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(4)
        self.port = self.listener.getsockname()[1]
        self.hold = threading.Event()
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self) -> None:
        while True:
            try:
                conn, _ = self.listener.accept()
            except OSError:
                return
            self.connections += 1
            if self.connections == 1:  # adb takes the connection before the server on the device listens, and drops it
                conn.close()
                continue
            conn.sendall(self.data)
            self.hold.wait(5)
            conn.close()

    def adb(self, *args, serial=None, timeout=15.0):
        self.calls.append(args)
        out = f"{self.port}\n" if args[:2] == ("forward", "tcp:0") else ""
        return type("R", (), {"stdout": out, "stderr": "", "returncode": 0})()

    def popen(self, cmd, **kw):
        self.calls.append(tuple(cmd))
        return type("P", (), {"stdout": iter(["[server] INFO: Device: a tablet"]), "poll": lambda s: None, "terminate": lambda s: None, "wait": lambda s, timeout=None: 0, "kill": lambda s: None})()


@pytest.fixture
def tablet(monkeypatch, tmp_path):
    def make(data: bytes, state: str = "device") -> Device:
        d = Device(data, state)
        jar = tmp_path / "scrcpy-server"
        jar.write_bytes(b"jar")
        monkeypatch.setattr(S, "server", lambda: (jar, "5.0.1"))
        monkeypatch.setattr(S, "devices", lambda: [{"serial": "TAB1", "state": d.state, "ready": d.state == "device", "model": "SM X800"}])
        monkeypatch.setattr(S, "adb", d.adb)
        monkeypatch.setattr(S.subprocess, "Popen", d.popen)
        return d

    return make


def test_a_devices_screen_is_read_and_the_newest_picture_is_the_one_given(tablet):
    d = tablet(framed(h264([40, 120, 200])))
    screen = S.Screen("TAB1")
    assert screen.frame() is None and screen.jpeg() is None
    screen.start()
    for _ in range(100):
        if screen.frames == 3:
            break
        time.sleep(0.02)
    t, picture = screen.frame()
    assert picture.shape == (48, 64, 3) and abs(int(picture.mean()) - 200) <= 4 and 0 <= t < 5
    first = screen.jpeg()
    assert first[:3] == b"\xff\xd8\xff"
    assert screen.jpeg() is first and screen.jpeg(width=32) is not first  # a still screen asked for again: the picture made already, not made anew
    status = screen.status()
    assert (status["state"], status["size"], status["frames"], status["error"]) == ("on", [64, 48], 3, "")
    started = next(c for c in d.calls if c[:4] == ("adb", "-s", "TAB1", "shell"))
    assert "control=false" in started and d.connections == 2  # the dropped first connection was tried again
    assert ("push", str(S.server()[0]), S.ON_DEVICE) in d.calls
    d.hold.set()  # the cable is pulled
    for _ in range(100):
        if screen.state == "lost":
            break
        time.sleep(0.02)
    assert screen.state == "lost" and screen.status()["error"] and screen.frame() is not None  # the last picture stays, and the status says the screen is gone
    screen.stop()
    assert ("forward", "--remove", f"tcp:{d.port}") in d.calls and screen.state == "lost"


def test_a_device_that_is_not_there_or_has_not_allowed_this_computer_is_said_so(tablet):
    tablet(b"")
    with pytest.raises(S.ScreenError) as e:
        S.Screen("OTHER").start()
    assert e.value.why == "no-device"
    tablet(b"", state="unauthorized")
    with pytest.raises(S.ScreenError) as e:
        S.Screen("TAB1").start()
    assert e.value.why == "unauthorized"


def test_another_version_of_scrcpy_is_refused_not_guessed_at(monkeypatch, tmp_path):
    exe = tmp_path / "bin" / "scrcpy"
    exe.parent.mkdir()
    exe.write_text("")
    monkeypatch.delenv("SCRCPY_SERVER_PATH", raising=False)
    monkeypatch.setattr(S.shutil, "which", lambda name: str(exe))
    said = {"out": "scrcpy 3.3.4 <https://github.com/Genymobile/scrcpy>\n"}
    monkeypatch.setattr(S.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": said["out"]})())
    with pytest.raises(S.ScreenError) as e:
        S.server()
    assert e.value.why == "version" and "3.3.4" in e.value.message
    said["out"] = "scrcpy 5.0.1 <https://github.com/Genymobile/scrcpy>\n"
    with pytest.raises(S.ScreenError) as e:  # the right version, and no server file where scrcpy keeps it
        S.server()
    assert e.value.why == "no-scrcpy"
    (tmp_path / "share" / "scrcpy").mkdir(parents=True)
    (tmp_path / "share" / "scrcpy" / "scrcpy-server").write_bytes(b"jar")
    assert S.server() == (tmp_path / "share" / "scrcpy" / "scrcpy-server", "5.0.1")


# ---- the readers, a picture at a time (`engine`), and the session that feeds them (`session`)

from datetime import datetime  # noqa: E402

from hok import library  # noqa: E402
from hok.coach import agent as A  # noqa: E402
from hok.hud import deaths as D  # noqa: E402
from hok.hud import read as R  # noqa: E402
from hok.hud.layout import Layout  # noqa: E402
from hok.live import engine as E  # noqa: E402
from hok.live import session as L  # noqa: E402
from hok.schema.video import Probe, Source, StageRecord, VideoKind, VideoMeta  # noqa: E402


def ticking(clock: E.Clock, began: float, start: float, end: float, step: float = 0.5) -> None:
    """Readings of a game clock that showed 0:00 at `began`, taken every `step` from `start` to `end`."""
    t = start
    while t <= end:
        clock.read(t, int(t - began))
        t += step


def test_game_time_comes_from_the_clock_as_it_is_read_and_a_misread_does_not_move_it():
    c = E.Clock()
    assert c.at(10.0) is None
    c.read(30.0, 6)
    c.read(30.5, 7)
    assert c.at(30.5) is None  # two readings are not yet believed
    ticking(c, 23.25, 31.0, 90.0)
    m, g = c.at(90.0)
    assert m == 1 and abs(g - 66.75) <= 0.1  # the part of a second too: the clock itself shows whole seconds
    c.read(90.5, 37)  # a digit misread, half a minute out
    c.read(91.0, 68)  # and one a second out, which fits a clock read a little late
    ticking(c, 23.25, 91.5, 200.0)
    assert abs(c.at(200.0)[1] - 176.75) <= 0.1 and c.at(200.0)[0] == 1
    assert c.at(205.0) is not None and c.at(211.0) is None  # the clock unread for ten seconds: no game is on screen


def test_a_clock_that_starts_again_is_another_match_and_a_stall_is_the_same_one():
    c = E.Clock()
    ticking(c, 20.0, 25.0, 60.0)
    ticking(c, 23.0, 64.0, 80.0)  # the stream stalled for three seconds: the same game, three seconds on
    assert c.at(80.0)[0] == 1 and abs(c.at(80.0)[1] - 57.0) <= 0.6
    ticking(c, 300.0, 303.0, 320.0)  # the clock is back at 0:03
    m, g = c.at(320.0)
    assert m == 2 and abs(g - 20.0) <= 0.6


def test_a_kill_counts_once_it_is_read_twice_and_a_count_never_goes_down_on_one_reading():
    r = E.Rising()
    assert r.read(None) is None and r.read((0, 0)) is None and r.read((0, 0)) == (0, 0)
    assert r.read((1, 0)) == (0, 0) and r.read((1, 0)) == (1, 0)  # the second reading of it
    assert r.read((1, 8)) == (1, 0) and r.read((1, 0)) == (1, 0)  # a digit misread once
    assert r.read((0, 0)) == (1, 0)  # a count does not fall
    assert r.read(None) == (1, 0)  # unread: what stood, stands
    assert r.read((40, 0)) == (1, 0) and r.read((40, 0)) == (1, 0)  # no such leap between two readings
    wrong = E.Rising()
    for v in [(2, 0), (2, 0), (7, 0), (7, 0)]:  # 2 read as 7, twice running
        wrong.read(v)
    assert wrong.value == (7, 0)
    for _ in range(E.FALL_N - 1):
        assert wrong.read((2, 0)) == (7, 0)
    assert wrong.read((2, 0)) == (2, 0)  # the lower value stayed: what was accepted was the misread


def test_a_gold_reading_waits_for_the_ones_after_it_and_a_digit_slip_is_dropped():
    g = E.Gold()
    out = [g.read(float(i), v) for i, v in enumerate([340, 343, 346, 34, 352, 355, 358, 361])]
    assert out[:3] == [None, None, None]  # nothing is judged before three readings have followed it
    assert out[3:] == [(0.0, 340), (1.0, 343), (2.0, 346), (3.0, None), (4.0, 352)]  # 34: 346 with a digit lost
    assert g.value == 352  # the newest reading that was judged and kept


def profile() -> E.Profile:
    rows = D.Rows([(381.5, 109.5), (441.0, 109.5)], 25.1, [(382.5, 42.5)], 32.7, (0.8, 1.0), {})
    return E.Profile((1920, 1080), Layout((1267, 4, 86, 40), (1208, 31, 204, 55), (1412, 31, 269, 55), (1773, 48, 132, 49), 36, 31), (0, 0, 342, 342), rows, True, "mine_aaaaaaaa")


def test_a_profile_fits_pictures_of_the_same_shape_at_any_size_and_no_other():
    p = profile()
    assert p.fit(1920, 1080) is p
    half = p.fit(960, 540)
    assert half.layout.clock == (634, 2, 43, 20) and half.minimap == (0, 0, 171, 171) and half.rows.enemy[1] == (220.5, 54.75) and half.rows.r_ally == 16.35
    assert half.rows.number == (0.8, 1.0)  # a share of the portrait, not pixels
    assert p.fit(1920, 1200) is None  # a tablet's 16:10 is another layout: its places are not guessed from a phone's


class NoDigits:
    def read(self, frames, boxes):
        return [[[] for _ in boxes] for _ in frames]


def hud(monkeypatch, readings: list) -> E.HudStream:
    """A HUD whose fields read as scripted: one (clock, score, kda, gold) for each picture."""
    script = iter(readings)

    def parse(fields, layout, frame=None):
        clock, score, kda, gold = next(script)
        return {"clock": R.Reading(clock, 0.9), "score": R.Reading(score, 0.9), "kda": R.Reading(kda, 0.9), "gold": R.Reading(gold, 0.9)}

    monkeypatch.setattr(E.R, "parse", parse)
    return E.HudStream(profile().layout, NoDigits())


def test_the_hud_of_each_picture_gives_a_cleaned_reading_and_the_gold_of_the_first_seconds_is_not_lost(monkeypatch):
    blank = np.zeros((8, 8, 3), np.uint8)
    script = [(None, None, None, None), (1, [0, 0], [0, 0, 0], 300), (1, [0, 0], [0, 0, 0], 300), (2, [0, 0], [0, 0, 0], 50), (2, [0, 0], [0, 0, 0], 50), (3, [1, 0], [1, 0, 0], 53), (3, [1, 0], [1, 0, 0], 53), (4, [1, 0], [1, 0, 0], 56), (4, [1, 0], [1, 0, 0], 56)]
    h = hud(monkeypatch, script)
    out = [h.read(10.0 + 0.5 * i, blank) for i in range(len(script))]
    assert out[:3] == [None, None, None]  # no clock, then a clock not yet believed
    assert out[3]["m"] == 1 and abs(out[3]["g"] - 2.2) <= 0.4
    judged = [j for o in out[3:] for j in o["judged"]]
    assert [v for _, v in judged if v is not None][:3] == [300, 300, 50]  # the 300 a player starts with was read before the clock was believed, and is still income
    assert out[5]["score"] == [0, 0] and out[6]["score"] == [1, 0]  # the kill, on its second reading
    assert [(c["field"], c["from"], c["to"]) for c in out[6]["changes"]] == [("score", [0, 0], [1, 0]), ("kda", [0, 0, 0], [1, 0, 0])]
    assert out[8]["gold"] == 53  # a second and a half old


def test_without_the_places_of_this_screens_hud_nothing_is_read_and_that_is_said():
    blank = np.zeros((1080, 1920, 3), np.uint8)
    none = E.Engine(None, readers=object())
    assert none.feed(0.0, blank) is None and none.status()["why"] == "no-profile"
    other = E.Engine(profile(), readers=type("R", (), {"digits": NoDigits(), "minimap": None, "ident": None})())
    assert other.feed(0.0, np.zeros((1200, 1920, 3), np.uint8)) is None and other.status()["why"] == "shape"


class Shown:
    """A screen that shows what it is told to."""

    def __init__(self):
        self.state, self.picture = "new", None

    def start(self):
        self.state = "on"

    def frame(self):
        return self.picture

    def jpeg(self, width=960, quality=70):
        return b"\xff\xd8 a picture" if self.picture else None

    def status(self):
        return {"serial": "T1", "state": self.state, "error": "", "size": [1920, 1200], "frames": 3, "fps": 2.0, "still_s": 0.0, "up_s": 1.0}

    def stop(self):
        self.state = "stopped"


class Reads:
    """An engine that makes a state of every picture it is fed."""

    def __init__(self, *a, **k):
        self.fed, self.match, self.fail = [], 1, False
        self.roster = {"ally": ["澜", "瑶"], "enemy": ["李信"], "me": "澜"}

    def feed(self, t, frame):
        self.fed.append(t)
        if self.fail:
            raise ValueError("a picture that cannot be read")
        return {"t": t, "g": t - 5, "m": str(self.match), "s": {"game_time": "0:00"}}

    def status(self):
        return {"why": "", "profile": "mine_aaaaaaaa", "heroes": True, "deaths": False, "took_ms": 30}


@pytest.fixture
def watching(monkeypatch):
    monkeypatch.setattr(L, "Engine", Reads)
    monkeypatch.setattr(A, "role_of", lambda hero: "jungle" if hero == "澜" else None)
    session = L.Session("T1", model="SM X800", screen=Shown(), readers=object(), profile=profile())
    session.screen.start()
    assert session._load() and session.reading == "on"
    return session


def test_a_session_reads_one_picture_each_half_second_and_a_new_match_is_a_new_game(watching):
    s = watching
    for t in (10.02, 10.11, 10.31, 10.52, 10.93, 11.04):  # the screen sends ten pictures a second; a still one sends none
        s.screen.picture = (t, "picture")
        assert s._look()
        assert s._look()  # the same picture again
    assert s.engine.fed == [10.02, 10.52, 11.04]
    assert (s.game_no, s.game.video_id, s.game.hero, s.game.role, s.game.allies, s.game.enemies) == (1, "live", "澜", "jungle", ["瑶"], ["李信"])
    assert s.game.times == [10.02, 10.52, 11.04] and s.game.at(10.6) == 1  # the coach finds the state of a moment as in a recorded game
    assert [x["t"] for x in s.states(0, 0)["states"]] == [10.02, 10.52, 11.04]  # a page that has nothing of this game
    assert (s.states(1, 2)["from"], [x["t"] for x in s.states(1, 2)["states"]]) == (2, [11.04])  # one that has two states
    s.engine.match, s.engine.roster = 2, {"ally": ["妲己"], "enemy": [], "me": "妲己"}
    s.screen.picture = (400.0, "picture")
    s._look()
    assert (s.game_no, s.game.hero, s.game.role, len(s.game.states)) == (2, "妲己", None, 1)
    assert s.states(1, 3) | {"states": 1} == {"game": 2, "hero": "妲己", "role": None, "allies": [], "enemies": [], "from": 0, "states": 1}  # the page's game is over: the new one from its start
    st = s.status()
    assert (st["reading"], st["why"], st["game"], st["states"], st["hero"], st["recording"]) == ("on", "", 2, 1, "妲己", None)


def test_a_picture_that_cannot_be_read_is_one_picture_and_many_in_a_row_end_the_reading_not_the_watching(watching):
    s = watching
    s.engine.fail = True
    for k in range(L.FAULTS - 1):
        s.screen.picture = (k * 0.5, "picture")
        assert s._look() and s.reading == "on"
    assert "cannot be read" in s.error
    s.engine.fail = False
    s.screen.picture = (50.0, "picture")
    assert s._look() and s._faults == 0  # it read again: the count starts over
    s.engine.fail = True
    for k in range(L.FAULTS):
        s.screen.picture = (60 + k * 0.5, "picture")
        ok = s._look()
    assert not ok and s.reading == "failed" and s.screen.state == "on"


def test_a_device_whose_hud_is_not_known_is_watched_and_not_read(monkeypatch, tmp_path):
    monkeypatch.setattr(library, "VIDEOS", tmp_path)
    assert L.profile_for("T1") is None
    s = L.Session("T1", screen=Shown())
    s.screen.start()
    assert not s._load() and s.reading == "no-profile" and s.engine is None
    assert s.status()["reading"] == "no-profile" and s.states(0, 0)["states"] == []


def recorded(folder, video_id: str, uri: str, read: bool, added: datetime) -> None:
    (folder / video_id).mkdir()
    meta = VideoMeta(id=video_id, kind=VideoKind.MY_GAME, title=video_id, source=Source(type="screen", uri=uri), added_at=added, probe=Probe(duration_s=900, width=1920, height=1200, fps=30, vcodec="h264", size_bytes=1))
    if read:
        meta.stages["hud_layout"] = StageRecord(done_at=added, outputs={"clock": [1267, 4, 86, 40], "score": [1208, 31, 204, 55], "kda": [1412, 31, 269, 55], "gold": None, "frames_checked": 36, "frames_in_game": 31})
        meta.stages["minimap_locate"] = StageRecord(done_at=added, outputs={"box": [0, 0, 380, 380]})
    library.save(meta)


def test_a_devices_hud_is_known_from_its_newest_recording_that_was_read(monkeypatch, tmp_path):
    monkeypatch.setattr(library, "VIDEOS", tmp_path)
    recorded(tmp_path, "mine_11111111", "adb:T1", True, datetime(2026, 12, 17))
    recorded(tmp_path, "mine_22222222", "adb:T1", True, datetime(2026, 12, 18))
    recorded(tmp_path, "mine_33333333", "adb:T1", False, datetime(2026, 12, 19))  # recorded, not read yet
    recorded(tmp_path, "mine_44444444", "adb:OTHER", True, datetime(2026, 12, 20))  # another device's screen
    got = L.profile_for("T1")
    assert (got.source, got.size, got.minimap, got.layout.gold, got.rows, got.numbers) == ("mine_22222222", (1920, 1200), (0, 0, 380, 380), None, None, True)
    assert L.profile_for("T2") is None


def test_a_recording_goes_into_the_library_as_the_players_own_game_with_what_to_run_on_it(monkeypatch, tmp_path):
    monkeypatch.setattr(library, "VIDEOS", tmp_path / "videos")
    path = tmp_path / "being_made" / "T1_20261217_180000.mkv"
    path.parent.mkdir()
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=10, width=64, height=48, pix_fmt="yuv420p")
        for shade in range(20):
            out.mux(stream.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), shade * 10, np.uint8), format="bgr24")))
        out.mux(stream.encode(None))

    class Made:
        said = ""

        def start(self):
            pass

        def status(self):
            return {"on": True, "seconds": 2, "said": ""}

        def stop(self):
            return path

    s = L.Session("T1", model="SM X800", screen=Shown(), recording=Made(), profile=None)
    s.screen.start()
    assert s.status()["recording"] == {"on": True, "seconds": 2, "said": ""}
    saved = s.stop()
    assert s.screen.state == "stopped" and s.stop() == saved  # stopped once
    meta = library.load(saved["id"])
    assert saved["id"].startswith("mine_") and (meta.kind, meta.source.type, meta.source.uri) == (VideoKind.MY_GAME, "screen", "adb:T1") and meta.title.startswith("SM X800 ")
    assert saved["todo"] == [f"uv run hok {stage} {saved['id']}" for stage in ("hud", "map", "dead", "state")]
    assert library.source_path(saved["id"]).exists() and not path.exists()  # moved, not copied
    assert L.profile_for("T1") is None  # recorded is not read


def test_a_recording_is_ended_the_way_ctrl_c_ends_scrcpy_so_its_file_is_closed(monkeypatch, tmp_path):
    import signal

    sent = []

    class Proc:
        stdout = iter(["INFO: Recording started to mkv file", ""])

        def poll(self):
            return 0 if sent else None

        def send_signal(self, sig):
            sent.append(sig)
            (tmp_path / "made.mkv").write_bytes(b"x")

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(L.SC, "record", lambda serial, path: Proc())
    rec = L.Recording("T1", tmp_path)
    rec.path = tmp_path / "made.mkv"
    rec.start()
    assert rec.status()["on"]
    assert rec.stop() == tmp_path / "made.mkv" and sent == [signal.SIGINT] and not rec.status()["on"]
    empty = L.Recording("T1", tmp_path)
    assert empty.stop() is None  # never started: no file


def test_the_ten_heroes_are_the_vote_of_every_look_at_the_loading_screen(monkeypatch):
    from hok.hud import roster as RO

    def screen(ally, enemy, me=4):
        cards = [RO.Card(h, h, None) for h in ally + enemy]
        if me is not None:
            cards[me].is_self = True
        return RO.Roster(0.0, cards[:5], cards[5:])

    ours, theirs = ["后羿", "铠", "上官婉儿", "瑶", "澜"], ["大司命", "明世隐", "米莱狄", "孙尚香", "李信"]
    looks = iter(
        [
            None,  # not a loading screen
            screen([None, "铠", "上官婉儿", "瑶", "澜"], theirs),  # one card not read yet
            screen(ours, theirs, me=None),  # the player's own card not found: whose team is whose is not known from this look
            screen(ours, theirs),
            screen(ours, theirs),
            screen(["周瑜", "铠", "上官婉儿", "瑶", "澜"], theirs),  # the last look, as the screen fades: one hero misread
        ]
    )
    monkeypatch.setattr(RO, "read_roster", lambda frame, t: next(looks))
    e = E.Engine(profile(), readers=object())
    blank = np.zeros((8, 8, 3), np.uint8)
    e._lobby(0.0, blank)
    e._lobby(0.4, blank)  # too soon after the last look: not looked at
    e._lobby(1.0, blank)
    assert e.roster == {} and len(e.cards) == 1  # a seat nobody has named yet
    e._lobby(2.0, blank)
    assert e.roster == {} and len(e.cards) == 1
    for t in (3.0, 4.0, 5.0):
        e._lobby(t, blank)
    assert (e.roster["ally"], e.roster["enemy"], e.roster["me"]) == (ours, theirs, "澜")  # 后羿 by two looks to one
    monkeypatch.setattr(RO, "read_roster", lambda frame, t: screen(["妲己", "亚瑟", "鲁班七号", "蔡文姬", "刘备"], ["安琪拉", "程咬金", "孙悟空", "张飞", "虞姬"], me=0))
    e._lobby(60.0, blank)  # that game never began, and another one is loading
    assert (e.roster["me"], e.roster["enemy"][0], len(e.cards)) == ("妲己", "安琪拉", 1)
