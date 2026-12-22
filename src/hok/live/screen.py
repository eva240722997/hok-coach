"""A phone's or tablet's screen as a source of frames: what live use reads.

The device is one adb can see: a cable with USB debugging on, or wireless debugging. Its
screen is read the way scrcpy reads it. scrcpy's own server program is copied to the device,
started there, and sends the screen back as H.264 over adb. Here it is started to be watched
and nothing else: no control channel is opened, no sound is taken and the device is not woken
(`ARGS`), so nothing in this module can touch the device or the game on it. Each packet is
decoded as it arrives, so the newest frame is the screen as it was a frame ago.

    uv run hok live                     # the devices adb sees
    uv run hok live watch [serial]      # read the screen for a few seconds and say what arrives
    uv run hok live record [serial]     # record the screen into the library, until Ctrl-C

scrcpy says of its own protocol that it changes from version to version without notice. The
framing read here is that of scrcpy 4 and 5 (`packets`); another version is refused, not
guessed at.

A recording is made by scrcpy itself (`record`), also without a window, control or sound:
its file has the times the frames were shown at, which a stream written down here would not.
"""

from __future__ import annotations

import os
import random
import shutil
import socket
import struct
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

ON_DEVICE = "/data/local/tmp/hok-screen.jar"  # where the server file is put on the device; scrcpy's own copy is left alone
KNOWN = (4, 5)  # the major versions of scrcpy whose stream this module was written against (5.0.1 read off a device, 4.0 by its document)
H264 = b"h264"
SESSION, CONFIG, KEY = 1 << 63, 1 << 62, 1 << 61  # the flags in a packet's first eight bytes
PTS = KEY - 1
PACKET_MAX = 16 << 20  # no packet of a screen is this large: a size beyond it is a stream read out of step
MAX_SIZE = 1920  # the longer side of what the device sends, px
FPS = 30  # frames a second the device sends at most. The readers take two; the rest is for the picture on the page, at the player's asking ("set fps to 30", 2026-12-17). With BIT_RATE it is what a recording is made at, and the readers are scored on recordings
BIT_RATE = 8_000_000
RECORD_FPS = 30
# What makes it watching only. `control=false`: the server opens no channel that could carry a touch or a key.
ARGS = ("tunnel_forward=true", "control=false", "audio=false", "power_on=false", "cleanup=false", "send_device_meta=false", "send_dummy_byte=false", "send_frame_meta=true", "log_level=info")
WATCH_ONLY = ("--no-control", "--no-audio", "--no-window", "--no-power-on")  # the same for a recording made by scrcpy itself
CONTROL_ARGS = tuple(a.replace("control=false", "control=true") for a in ARGS)  # the same, with the channel a touch goes down
TOUCH = 2  # INJECT_TOUCH_EVENT: scrcpy's control message, 32 bytes (type, action, pointer id, x, y, w, h, pressure, action button, buttons)
DOWN, UP, MOVE = 0, 1, 2  # the actions of MotionEvent


class ScreenError(Exception):
    """The screen cannot be read: `why` is a short code for the page, the message is for the player."""

    def __init__(self, why: str, message: str):
        super().__init__(message)
        self.why, self.message = why, message


def adb(*args: str, serial: str | None = None, timeout: float = 15.0) -> subprocess.CompletedProcess:
    exe = shutil.which("adb")
    if not exe:
        raise ScreenError("no-adb", "这台电脑上没有 adb（brew install android-platform-tools）")
    try:
        return subprocess.run([exe, *(("-s", serial) if serial else ()), *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise ScreenError("adb", f"adb {args[0]} 没有回应") from None


def devices() -> list[dict]:
    """The devices adb sees. `ready`: its screen can be read; an `unauthorized` one still shows the prompt to allow this computer."""
    out = []
    for line in adb("devices", "-l").stdout.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 2:
            continue
        about = dict(p.split(":", 1) for p in parts[2:] if ":" in p)
        out.append({"serial": parts[0], "state": parts[1], "ready": parts[1] == "device", "model": about.get("model", "").replace("_", " ") or parts[0]})
    return out


def server() -> tuple[Path, str]:
    """scrcpy's server file and its version, which the server checks against the one it is started with."""
    exe = shutil.which("scrcpy")
    if not exe:
        raise ScreenError("no-scrcpy", "这台电脑上没有 scrcpy（brew install scrcpy）")
    said = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=15).stdout.split()
    version = said[1] if len(said) > 1 else ""
    if not version.split(".")[0].isdigit() or int(version.split(".")[0]) not in KNOWN:
        raise ScreenError("version", f"装着的 scrcpy 是 {version or '?'}，这里只认得 {'、'.join(map(str, KNOWN))} 版的画面格式")
    given = os.environ.get("SCRCPY_SERVER_PATH")  # scrcpy's own setting for where its server file is
    jar = Path(given) if given else Path(exe).resolve().parents[1] / "share" / "scrcpy" / "scrcpy-server"
    if not jar.exists():
        raise ScreenError("no-scrcpy", f"找不到 scrcpy 的 server 文件（{jar}）")
    return jar, version


def command(version: str, scid: str, max_size: int = MAX_SIZE, fps: int = FPS, bit_rate: int = BIT_RATE, control: bool = False) -> list[str]:
    """What is run on the device, as arguments of `adb shell`. `control`: also open the channel a touch goes down."""
    return [f"CLASSPATH={ON_DEVICE}", "app_process", "/", "com.genymobile.scrcpy.Server", version, f"scid={scid}", *(CONTROL_ARGS if control else ARGS), f"max_size={max_size}", f"max_fps={fps}", f"video_bit_rate={bit_rate}"]


def packets(read: Callable[[int], bytes]) -> Iterator[tuple]:
    """The video socket's stream, taken apart. `read(n)` gives exactly n bytes, or fewer at the end.

    First the codec's name in four bytes. Then packets, each with twelve bytes before it:
    a size packet (first bit set: the width and height from here on, sent at the start and
    whenever the screen turns), or eight bytes of flags and time and four of length, then
    that many bytes of H.264. Yields ("size", w, h), ("config", bytes) for the parameter
    sets that go before the next frame, and ("frame", seconds, is_key, bytes).
    """
    codec = read(4)
    if len(codec) < 4:
        return
    if codec != H264:
        raise ScreenError("stream", f"画面不是 H.264（{codec!r}）")
    while True:
        head = read(12)
        if len(head) < 12:
            return
        first, size = struct.unpack(">QI", head)
        if first & SESSION:
            yield "size", struct.unpack(">I", head[4:8])[0], size
            continue
        if size > PACKET_MAX:
            raise ScreenError("stream", "画面流读乱了（scrcpy 的版本和这里认得的不一样？）")
        data = read(size)
        if len(data) < size:
            return
        if first & CONFIG:
            yield "config", data
        else:
            yield "frame", (first & PTS) / 1e6, bool(first & KEY), data


class Decoder:
    """H.264 packets in, pictures out, one for each packet."""

    def __init__(self) -> None:
        import av  # here: only live use needs it

        self.av = av
        self.codec = av.CodecContext.create("h264", "r")
        self.codec.thread_count = 1  # more threads hold frames back
        self.config = b""

    def feed(self, kind: str, data: bytes) -> list:
        if kind == "config":
            self.config = data  # goes in front of the frame after it, as the device's encoder means it
            return []
        try:
            frames = self.codec.decode(self.av.Packet(self.config + data))
        except self.av.error.InvalidDataError:  # a frame that cannot be decoded (the first after a cut) is one frame less
            frames = []
        self.config = b""
        return frames


class Screen:
    """One device's screen, being watched. `start()`, then `frame()` for the newest picture, then `stop()`."""

    def __init__(self, serial: str, max_size: int = MAX_SIZE, fps: int = FPS, bit_rate: int = BIT_RATE, control: bool = False):
        self.serial, self.max_size, self.fps, self.bit_rate = serial, max_size, fps, bit_rate
        self.control = control  # the channel a touch goes down is open too (hok.live.aim's screen)
        self._ctl: socket.socket | None = None
        self._ctl_lock = threading.Lock()
        self.sent = 0
        self.state = "new"  # new, on, lost (the stream ended by itself), stopped
        self.error = ""
        self.size: tuple[int, int] | None = None
        self.frames = 0
        self.started = 0.0
        self.said: deque[str] = deque(maxlen=40)  # what the server printed
        self._lock = threading.Lock()
        self._last = None  # (seconds since the start, frame number, the decoded frame)
        self._picture: tuple[int, np.ndarray] | None = None
        self._jpeg: tuple[tuple[int, int, int], bytes] | None = None  # the last picture made for the page, and of which frame
        self._recent: deque[float] = deque(maxlen=240)  # when the last frames came, for the rate over three seconds: room for more than the device sends in that time
        self._sock: socket.socket | None = None
        self._proc: subprocess.Popen | None = None
        self._port: int | None = None

    def start(self) -> None:
        jar, version = server()
        found = {d["serial"]: d for d in devices()}
        if self.serial not in found:
            raise ScreenError("no-device", f"adb 看不到 {self.serial}：接上线，打开 USB 调试")
        if not found[self.serial]["ready"]:
            raise ScreenError("unauthorized", f"{found[self.serial]['model']} 还没允许这台电脑调试（{found[self.serial]['state']}）：看设备屏幕上的提示")
        scid = f"{random.randrange(1, 0x7FFFFFFF):08x}"
        pushed = adb("push", str(jar), ON_DEVICE, serial=self.serial, timeout=30)
        if pushed.returncode:
            raise ScreenError("adb", f"文件放不到设备上：{pushed.stderr.strip()[:200]}")
        forward = adb("forward", "tcp:0", f"localabstract:scrcpy_{scid}", serial=self.serial)  # tcp:0: adb picks a free port and prints it
        if forward.returncode or not forward.stdout.strip().isdigit():
            raise ScreenError("adb", f"adb forward 失败：{forward.stderr.strip()[:200]}")
        self._port = int(forward.stdout.strip())
        self._proc = subprocess.Popen(["adb", "-s", self.serial, "shell", *command(version, scid, self.max_size, self.fps, self.bit_rate, self.control)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=self._listen, daemon=True).start()
        try:
            self._sock, self._ctl, first = self._connect(self.control)
        except ScreenError:
            self.stop()
            raise
        self.started = time.monotonic()
        self.state = "on"
        threading.Thread(target=self._run, args=(first,), daemon=True).start()

    def _listen(self) -> None:
        for line in self._proc.stdout:  # drained, or a full pipe would stop the server
            self.said.append(line.rstrip())

    def _connect(self, control: bool = False) -> tuple[socket.socket, socket.socket | None, bytes]:
        """The video socket, the control socket when asked for, and the video's first four bytes.

        adb takes a connection before the server on the device listens and closes it at once, so the pair
        is tried until bytes come. The server takes the sockets in the order it was told to open them: the
        picture first, the channel a touch goes down second, and it sends no picture until both are in.
        """
        time.sleep(0.3)  # the server on the device needs a moment to start listening
        until = time.monotonic() + 10
        while time.monotonic() < until:
            if self._proc.poll() is not None:
                break
            s = ctl = None
            try:
                s = socket.create_connection(("127.0.0.1", self._port), timeout=2)
                s.settimeout(5)
                if control:
                    ctl = socket.create_connection(("127.0.0.1", self._port), timeout=2)
                    ctl.settimeout(None)
                first = s.recv(4)
                if first:
                    s.settimeout(None)
                    return s, ctl, first
            except OSError:
                pass
            for sock in (ctl, s):
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
            time.sleep(0.1)
        raise ScreenError("stream", "设备没有送出画面：" + (" / ".join(self.said)[-300:] or "没有回应"))

    def _read(self, first: bytes) -> Callable[[int], bytes]:
        held = bytearray(first)

        def read(n: int) -> bytes:
            while len(held) < n:
                try:
                    part = self._sock.recv(1 << 16)
                except OSError:
                    part = b""
                if not part:
                    break
                held.extend(part)
            out = bytes(held[:n])
            del held[:n]
            return out

        return read

    def _run(self, first: bytes) -> None:
        decoder = Decoder()
        try:
            for item in packets(self._read(first)):
                if item[0] == "size":
                    self.size = (item[1], item[2])
                    continue
                if item[0] == "config":
                    decoder.feed("config", item[1])
                    continue
                now = time.monotonic()
                for frame in decoder.feed("frame", item[3]):
                    with self._lock:
                        self.frames += 1
                        self._last = (now - self.started, self.frames, frame)
                        self._recent.append(now)
        except ScreenError as e:
            self.error = e.message
        except Exception as e:  # noqa: BLE001  whatever ends the reading is said in the status, not lost with the thread
            self.error = f"{type(e).__name__}: {e}"
        if self.state == "on":
            self.state = "lost"
            self.error = self.error or "画面断了（线被拔掉，或者设备关了调试）"

    def _newest(self) -> tuple[float, int, np.ndarray] | None:
        with self._lock:
            last = self._last
            if last is None:
                return None
            t, n, frame = last
            if self._picture is None or self._picture[0] != n:
                self._picture = (n, frame.to_ndarray(format="bgr24"))
            return t, n, self._picture[1]

    def touch(self, action: int, x: float, y: float, pressure: int = 0xFFFF) -> None:
        """One touch on the control channel: x, y in the frames' own pixels (the size `size` reports).

        This is the whole gesture for a tap: `touch(DOWN, …)` then `touch(UP, …)`. Nothing is started on the
        device for it, so the tablet's own frame rate does not feel it; `adb shell input` starts a Java helper
        on every call and costs about 150 ms.
        """
        if self._ctl is None:
            raise ScreenError("no-control", "这块屏没有开控制通道（Screen(control=True)）")
        w, h = self.size or (MAX_SIZE, int(MAX_SIZE * 1200 / 1920))
        # the fields after the type and the action are in the machine-of-the-other-side's order: big-endian
        # (the server reads them with java.io.DataInputStream; little-endian came out as 32775x45060 for a 1920x1200 picture)
        msg = struct.pack(">BBqiiHHHii", TOUCH, action, -1, int(round(x)), int(round(y)), w, h, pressure, 0, 0)
        with self._ctl_lock:
            self._ctl.sendall(msg)
            self.sent += 1

    def frame(self) -> tuple[float, np.ndarray] | None:
        """The newest picture: (seconds since the start at which it arrived, BGR). None before the first one."""
        got = self._newest()
        return None if got is None else (got[0], got[2])

    def jpeg(self, width: int = 960, quality: int = 70) -> bytes | None:
        """The newest picture, made smaller, for the page."""
        import cv2

        got = self._newest()
        if got is None:
            return None
        key, made = (got[1], width, quality), self._jpeg  # the page asks as fast as the screen sends; a still screen is not made into the same picture again
        if made is not None and made[0] == key:
            return made[1]
        img = got[2]
        if img.shape[1] > width:
            img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return None
        self._jpeg = (key, buf.tobytes())
        return self._jpeg[1]

    def status(self) -> dict:
        now = time.monotonic()
        with self._lock:
            recent = [t for t in self._recent if now - t <= 3.0]
            last = self._last
        return {
            "serial": self.serial,
            "state": self.state,
            "error": self.error,
            "size": list(self.size) if self.size else None,
            "frames": self.frames,
            "fps": round(len(recent) / 3.0, 1),
            "still_s": round(now - self.started - last[0], 1) if last and self.state == "on" else None,  # how long the screen has not changed: a still screen sends nothing
            "up_s": round(now - self.started, 1) if self.started else 0.0,
        }

    def stop(self) -> None:
        self.state = "stopped" if self.state in ("new", "on") else self.state
        for holder in (getattr(self, "_ctl", None), self._sock):
            if holder is not None:
                for close in (lambda: holder.shutdown(socket.SHUT_RDWR), holder.close):
                    try:
                        close()
                    except OSError:
                        pass
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()  # the server on the device ends with its socket; this ends adb's side
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._port is not None:
            try:
                adb("forward", "--remove", f"tcp:{self._port}", serial=self.serial)
            except ScreenError:
                pass
            self._port = None


def record(serial: str, path: Path, fps: int = RECORD_FPS, max_size: int = MAX_SIZE, bit_rate: int = BIT_RATE) -> subprocess.Popen:
    """Start scrcpy recording the device's screen into `path` (.mkv: a file that is whole even when the recording is cut off). Ends when it is sent SIGINT or the device goes."""
    exe = shutil.which("scrcpy")
    if not exe:
        raise ScreenError("no-scrcpy", "这台电脑上没有 scrcpy（brew install scrcpy）")
    path.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen([exe, "-s", serial, *WATCH_ONLY, f"--record={path}", f"--max-fps={fps}", f"--max-size={max_size}", f"--video-bit-rate={bit_rate}"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
