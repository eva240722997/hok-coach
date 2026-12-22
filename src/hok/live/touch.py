"""What the player's own finger does on the tablet: read, never eaten.

`adb shell getevent -lt /dev/input/<the touchscreen>` streams the touchscreen's raw events. Reading them
costs the touch nothing: the game still gets every tap and drag. So the player can tap an enemy on the
field and the coach can cast toward that very place.

The device reports in its own natural (portrait) frame: ABS_MT_POSITION_X runs 0..1751 and
ABS_MT_POSITION_Y 0..2799 on the Galaxy Tab S8+, while the game runs in landscape (2800x1752). The two
axes therefore swap, with one of them reversed (`ROTATE`). The mapping here is the one measured on the
tablet by touching the four corners of the glass.
"""

from __future__ import annotations

import re
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

EV_SYN, EV_KEY, EV_ABS = 0, 1, 3
ABS_MT_POSITION_X, ABS_MT_POSITION_Y, ABS_MT_TRACKING_ID = 0x35, 0x36, 0x39
BTN_TOUCH = 0x14A
LINE = re.compile(r"\[\s*([\d.]+)\]\s+\S+:\s+([0-9a-f]{4})\s+([0-9a-f]{4})\s+([0-9a-f]+)")

TAP_MAX_S = 0.35  # a finger down and up within this, having wandered less than TAP_MAX_PX: a tap, not a drag
TAP_MAX_PX = 45
HUD = (  # where a finger is not aiming: the minimap, the skill buttons, the stick, the score board
    (0, 0, 470, 470),  # minimap
    (1950, 950, 2800, 1752),  # the skill cluster and the attack button
    (250, 1250, 850, 1752),  # the movement stick
)


@dataclass
class Touch:
    """A finger touching the glass, in the device's own pixels (2800x1752)."""

    x: float
    y: float
    at: float
    held: float
    moved: float


def rotate(raw_x: float, raw_y: float, device: tuple[int, int], rotate: int = 1) -> tuple[float, float]:
    """The natural-frame reading turned into the landscape screen's own pixels.

    `rotate`: how the touchscreen's natural frame lies against the game's landscape frame, 1 or 3 (a quarter
    turn either way); measured on the tablet, never guessed.
    """
    w, h = device  # the screen as the game runs it: 2800 x 1752 (landscape)
    if rotate == 1:  # natural x runs along the screen's y, and natural y along the screen's x
        return raw_y, raw_x
    return w - raw_y, h - raw_x


class Touches:
    """The touchscreen watched over adb: `start()` runs a thread that reads the stream and calls `on_tap`."""

    def __init__(self, serial: str, on_tap: Callable[[Touch], None] | None = None, device_id: str = "/dev/input/event6", device: tuple[int, int] = (2800, 1752), rotate_: int = 1, log: Callable[[str], None] | None = None) -> None:
        self.serial = serial
        self.on_tap = on_tap
        self.device_id = device_id
        self.device = device
        self.rotate_ = rotate_
        self.log = log or (lambda _: None)
        self.proc: subprocess.Popen | None = None
        self.thread: threading.Thread | None = None
        self.stop_flag = threading.Event()
        self.last: Touch | None = None
        self.seen = 0  # fingers seen since the start
        self.started = 0.0

    def start(self) -> None:
        self.proc = subprocess.Popen(
            ["adb", "-s", self.serial, "shell", "getevent", "-lt", self.device_id],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        self.started = time.monotonic()
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_flag.set()
        if self.proc is not None:
            self.proc.kill()

    def _read(self) -> None:
        x = y = 0.0
        down_at = 0.0
        down_xy = (0.0, 0.0)
        wander = 0.0
        touching = False
        for line in self.proc.stdout if self.proc else ():
            if self.stop_flag.is_set():
                break
            m = LINE.search(line)
            if not m:
                continue
            kind, code, value = int(m.group(2), 16), int(m.group(3), 16), int(m.group(4), 16)
            if kind == EV_ABS:
                if code == ABS_MT_POSITION_X:
                    x = float(value)
                elif code == ABS_MT_POSITION_Y:
                    y = float(value)
                elif code == ABS_MT_TRACKING_ID and value == 0xFFFFFFFF:
                    pass
            elif kind == EV_KEY and code == BTN_TOUCH:
                if value == 1 and not touching:
                    touching = True
                    down_at = time.monotonic()
                    down_xy = (x, y)
                    wander = 0.0
                elif value == 0 and touching:
                    touching = False
                    held = time.monotonic() - down_at
                    self.seen += 1
                    tx, ty = rotate(down_xy[0], down_xy[1], self.device, self.rotate_)
                    t = Touch(x=tx, y=ty, at=down_at, held=held, moved=wander)
                    self.last = t
                    if held <= TAP_MAX_S and wander <= TAP_MAX_PX and self.on_tap is not None and not in_hud(tx, ty):
                        self.on_tap(t)
            elif kind == EV_SYN and touching:
                d = ((x - down_xy[0]) ** 2 + (y - down_xy[1]) ** 2) ** 0.5
                wander = max(wander, d)


def in_hud(x: float, y: float) -> bool:
    """Whether a place on the glass belongs to the game's own controls rather than to the field."""
    return any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in HUD)
