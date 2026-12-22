"""A touch sent as one more finger of the tablet's own touchscreen.

Why. Touches sent down scrcpy's control channel reach Android as injected events of device 0. On this
tablet the player's own touches are injected events of device 0 too: Flydigi's mapping driver
(`com.flydigi.tool.FZToolMain` with `libmotionelf_server.so`, started over adb for the Wasp 2 controller)
takes the touchscreen for itself while a mapped game is in front (EVIOCGRAB in `thread_read_touch`), reads
the fingers, mixes them with the controller's stick and keys and injects the lot as one stream. Two
programs writing one device's stream do not mix: the moment a cast's DOWN arrived, Android took it for that
stream starting over, cancelled what the game had ("Conflicting pointer actions: Down received while already
down", 1103 times in the system log of 2026-12-21) and dropped the stick's moves until the player let go
and pushed again. That was the hero standing still for a moment after every cast.

How. The finger here is written into the touchscreen's own event node (`/dev/input/event<n>`, found by its name:
`PANEL`; the adb shell is in the `input` group and may write it), as one more contact. With Flydigi's driver reading the panel,
the driver sees one more finger and carries it in its own stream beside the stick; without the driver,
Android reads it straight off the panel as ordinary multi-touch. Either way nothing is cancelled.

The slot. Flydigi's reader keeps slots 0, 1 and 2 only (`read_touch_slot`: `slot < 3`), and takes from a
contact its slot, tracking id and place, nothing else. The panel gives a real finger the lowest free slot,
so ours is slot 2: free unless three real fingers are on the glass at once.

The node speaks the kernel's multi-touch protocol B, in the panel's natural (portrait) frame: x 0..1751
along the screen's height, y 0..2799 along its width. Which end is which depends on how the tablet is
turned, so the rotation is asked of the system itself (`dumpsys input`, the touchscreen's viewport) when
the writer opens and every half minute after (a dump is not free on a tablet that is running a game); with
any rotation but the two landscape ones nothing is written and the caller sends the touch the old way. A `cat` on the tablet, fed over one adb stream that
stays open, writes the events; each write here is one frame of whole 24-byte events, so the stream never
splits one.

The kernel passes on only what changed, and Flydigi's reader forgets the places it knew each time it takes
the panel again: a contact put down exactly where the slot's last one was would reach it with no place at
all. So a DOWN says its place twice, one off and then right, and the right one always goes through.

The driver lets go late. While it has the panel its reader waits inside one `read`, and looks whether it is
still wanted only when that returns. So when the controller goes (it sleeps after a few minutes, or drops off
Bluetooth) the panel stays taken until something is written to it, and that something -- the next touch, the
player's own or ours -- reaches the driver alone and is lost. 2026-12-22, 00:00:07: the controller dropped; the
cast at 00:01:09 was the first touch after it, its DOWN never came to Android, and nothing was cast; the one
after it went through. So something that is no touch is written now and then, and as each press comes in
(`no_touch`, `Finger.nudge`): the driver wakes, sees it is not wanted and lets the panel go.

Known limits, each rare and each only with a real finger on the glass at that instant:
 - the panel's driver writes its own events for its own slots; a frame of ours that lands inside one of its
   frames makes one of the two contacts jump for a few milliseconds (the next frame of either puts it right);
 - when the player lifts his last finger while ours is down and Flydigi's driver is not reading, the panel
   says "nothing touches" for the whole device, and ours reads as hovering until our next frame says
   otherwise (every frame of ours says it; seen on 2026-12-21 as HOVER_ENTER and HOVER_EXIT where a cast
   should have been, when our "touches" had reached the driver alone and Android had never heard it);
 - a third real finger takes our slot.
"""

from __future__ import annotations

import re
import select
import struct
import subprocess
import threading
import time
from pathlib import Path

EV_SYN, EV_KEY, EV_ABS = 0, 1, 3
SYN_REPORT = 0
BTN_TOUCH, BTN_TOOL_FINGER = 0x14A, 0x145
ABS_MT_SLOT, ABS_MT_TOUCH_MAJOR, ABS_MT_TOUCH_MINOR = 0x2F, 0x30, 0x31
ABS_MT_POSITION_X, ABS_MT_POSITION_Y, ABS_MT_TRACKING_ID = 0x35, 0x36, 0x39
DOWN, UP, MOVE = 0, 1, 2  # as `screen.DOWN`, `screen.UP`, `screen.MOVE`


def event(kind: int, code: int, value: int) -> bytes:
    """One `struct input_event` of a 64-bit kernel: a time (ignored when written), type, code, value."""
    return struct.pack("<qqHHi", 0, 0, kind, code, value)


def to_raw(x: float, y: float, device: tuple[int, int], rotation: int) -> tuple[int, int] | None:
    """A place on the landscape screen (device px) in the panel's natural frame, for the screen's rotation as
    Android counts it (1 or 3: the two ways a tablet lies on its side). None for any other rotation.

    The system's own way from the panel to the screen (TouchInputMapper): turned once, screen x = raw y and
    screen y = raw x's far end - raw x; turned three times, screen x = raw y's far end - raw y and screen
    y = raw x. This is the other way round.
    """
    w, h = device
    if rotation == 3:
        rx, ry = y, (w - 1) - x
    elif rotation == 1:
        rx, ry = (h - 1) - y, x
    else:
        return None
    return int(round(min(max(rx, 0), h - 1))), int(round(min(max(ry, 0), w - 1)))


VIEWPORT = re.compile(r"Viewport INTERNAL:.*?orientation=(\d).*?deviceSize=\[(\d+), (\d+)\]")


def viewport(text: str) -> tuple[int, tuple[int, int]] | None:
    """The built-in screen's rotation and size out of `dumpsys input`'s text."""
    m = VIEWPORT.search(text)
    return None if m is None else (int(m.group(1)), (int(m.group(2)), int(m.group(3))))


# How the mapping driver looks at the panel. Once a second it asks how large the screen is, by running `wm size` and
# waiting for its answer, and reads no touch until it has it: 22 to 39 ms each time with the system's own `wm` (20 of
# 20 watched, 2026-12-22), about 2 ms when a quick stand-in comes first in the driver's PATH. The script that starts
# the driver puts it there (~/workspace/RCA/android/samsung/flydigi/gapfix-2026-12-22). Asked together with the
# rotation: one line for each driver that runs, with its process number, and one that says the question got through.
# The player on the tablet is told the numbers and lets no rest of a gesture end before the driver has looked.
DRIVER = (
    "for p in $(pgrep -f '^app_process.*FZToolMai[n]'); do "
    "case \"$(tr '\\0' '\\n' < /proc/$p/environ | grep '^PATH=')\" in *fzbin*) echo driver quick $p;; *) echo driver slow $p;; esac; "
    "done; echo driver asked"
)


def drivers(text: str) -> tuple[int, ...]:
    """The process numbers of the mapping drivers that run (`DRIVER`'s answer)."""
    return tuple(int(n) for n in re.findall(r"^driver (?:quick|slow) (\d+)\s*$", text, re.M))


# Which event node the touchscreen is. The numbers are handed out anew at every start of the tablet: it was event6
# until 2026-12-22, 01:05, and event10 after that restart, when event6 was the grip sensor -- which took every
# touch written to it without a word, so nothing was pressed and nothing failed. So it is asked for by its name,
# together with the rotation, and each time the writer is started.
PANEL = "for e in /sys/class/input/event*; do case \"$(cat $e/device/name)\" in *touchscreen) echo panel /dev/input/${e##*/}; break;; esac; done"


def panel(text: str) -> str | None:
    """The touchscreen's event node (`PANEL`'s answer), None when the tablet has none by that name."""
    m = re.search(r"^panel (/dev/input/event\d+)\s*$", text, re.M)
    return None if m is None else m.group(1)


def steady(text: str) -> bool:
    """Whether whoever reads the panel now looks at it without a long break (`DRIVER`'s answer): Android itself,
    or a driver with the quick stand-in. Not known counts as no."""
    said = re.findall(r"^driver (\w+)", text, re.M)
    return "asked" in said and "slow" not in said


def frame(action: int, slot: int, raw: tuple[int, int], track: int, far: tuple[int, int] = (1751, 2799)) -> bytes:
    """The events of one frame for one contact: it goes down, moves, or lifts (the lift says its place first)."""
    out = [event(EV_ABS, ABS_MT_SLOT, slot)]
    if action == DOWN:
        out.append(event(EV_ABS, ABS_MT_TRACKING_ID, track))
        # one off first: whatever the slot held, the right place then differs from it and is passed on
        out += [event(EV_ABS, ABS_MT_POSITION_X, raw[0] + (1 if raw[0] < far[0] else -1)), event(EV_ABS, ABS_MT_POSITION_Y, raw[1] + (1 if raw[1] < far[1] else -1))]
    out += [event(EV_ABS, ABS_MT_POSITION_X, raw[0]), event(EV_ABS, ABS_MT_POSITION_Y, raw[1])]
    if action == DOWN:
        out += [event(EV_ABS, ABS_MT_TOUCH_MAJOR, 6), event(EV_ABS, ABS_MT_TOUCH_MINOR, 6)]
    if action == UP:
        out += [event(EV_SYN, SYN_REPORT, 0), event(EV_ABS, ABS_MT_SLOT, slot), event(EV_ABS, ABS_MT_TRACKING_ID, -1)]
    else:
        # "something touches the glass", without which Android reads a contact as hovering over it. Said as
        # off-then-on: the kernel passes on only a change, and what it holds and what Android last heard can
        # differ (whatever is written while Flydigi's driver holds the panel reaches the driver alone), so a
        # plain "on" may never arrive. Within one frame the off is never acted on.
        out += [event(EV_KEY, BTN_TOUCH, 0), event(EV_KEY, BTN_TOUCH, 1), event(EV_KEY, BTN_TOOL_FINGER, 0), event(EV_KEY, BTN_TOOL_FINGER, 1)]
    out.append(event(EV_SYN, SYN_REPORT, 0))
    return b"".join(out)


SLOT = 2  # the highest slot Flydigi's reader keeps; a real finger takes it only as the third on the glass

# The player: a few lines of Java run on the tablet (`tools/finger_player`), which takes a whole gesture in
# one packet and writes its frames at their own times. Without it each frame is sent when its time has come
# and crosses the Wi-Fi alone -- and a drag and its lift that arrive together are, to a driver that looks
# at the panel every 4.5 ms (Flydigi's `mergeInput`, on a timer), a finger that went down and up in one
# place: the game casts the skill at nobody in particular. 2026-12-21, controller connected: 8 casts of 41
# left no mark on the puppet (the swords flew either side of him), 1 of 88 before it connected; the driver
# injected gestures 27 to 118 ms long for the 43 ms sent.
PLAYER = Path(__file__).with_name("finger-player.jar")
PLAYER_ON_DEVICE = "/data/local/tmp/hok-finger.jar"
TELL_AGAIN_S = 30.0
HEARD_S = 0.25  # what the player says of a gesture is here this soon after its lift


def packet(frames: list[tuple[float, bytes]]) -> bytes:
    """A gesture for the player: each frame with the seconds to wait after the one before it."""
    out = [struct.pack(">B", len(frames))]
    for wait, data in frames:
        out.append(struct.pack(">IH", max(0, int(round(wait * 1e6))), len(data)) + data)
    return b"".join(out)


def watch(pids: tuple[int, ...]) -> bytes:
    """The player's other packet: which processes are drivers whose look a gesture's rests must wait for."""
    return struct.pack(">BB", 0, len(pids)) + b"".join(struct.pack(">I", n) for n in pids)


def lift(slot: int) -> bytes:
    """The frame that takes our contact off the glass, wherever it is."""
    return event(EV_ABS, ABS_MT_SLOT, slot) + event(EV_ABS, ABS_MT_TRACKING_ID, -1) + event(EV_SYN, SYN_REPORT, 0)


def no_touch(slot: int) -> bytes:
    """A frame that reaches whoever reads the panel and touches nothing: the size of a contact, said of a slot
    and the one below it. Said twice over, because the kernel passes on only a change.

    It also puts right which slot is meant. The kernel names a slot only when it is another than the last one
    it named, and what it named while a driver had the panel Android never heard; after this frame, which
    goes from one slot to the next, both have it at `slot`.
    """
    out = []
    for s in (slot - 1, slot):
        out += [event(EV_ABS, ABS_MT_SLOT, s), event(EV_ABS, ABS_MT_TOUCH_MINOR, 5), event(EV_ABS, ABS_MT_TOUCH_MINOR, 4)]
    return b"".join([*out, event(EV_SYN, SYN_REPORT, 0)])


NUDGE_S = 3.0  # in the training camp, with nothing written for this long, something that is no touch is


class Finger:
    """A contact of ours on the tablet's touchscreen, in slot `SLOT`."""

    def __init__(self, serial: str, node: str | None = None, every: float = 30.0) -> None:
        self.serial, self.every = serial, every
        self.node = node  # the touchscreen's event node, as the tablet last said; None: not asked yet, or it has none
        self.proc: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.down: dict[int, tuple[int, int]] = {}  # slot -> where it is, raw
        self.track = 60000
        self.rotation: int | None = None  # as the system last said; None: not asked yet, or no answer
        self.device = (2800, 1752)
        self.steady = False  # the panel is looked at without long breaks (`steady`): a gesture's rests may be short
        self.asked = 0.0
        self.sent = 0
        self._asking = False
        self._warming = False  # the writer is being started (off any press's way): a press now goes the old way
        self._warmed = 0.0  # when the last start of it ended
        self.player = False  # the writer on the tablet is the player (whole gestures), not a plain `cat`
        self.played = 0  # gestures sent whole
        self.drivers: tuple[int, ...] = ()  # the mapping drivers that run, as the tablet last said
        self.told: tuple[int, ...] = ()  # the drivers the player on the tablet knows of
        self._told_at = 0.0
        self.sees: bool | None = None  # whether it can see them look (None: it has not said yet)
        self.late: list[tuple[float, float]] = []  # gestures the player made longer, for a driver that looked away: (when it said so, by how many ms)
        self.wrote_at = 0.0  # when something was last written to the panel
        self.nudges = 0

    def ask(self) -> None:
        """Ask the system how the screen is turned, which node the touchscreen is, and how the mapping driver looks at
        it (about 0.1 s over adb; never on the way of a touch)."""
        try:
            r = subprocess.run(["adb", "-s", self.serial, "shell", f"dumpsys input | grep -m1 'Viewport INTERNAL'; {PANEL}; {DRIVER}"], capture_output=True, text=True, timeout=6)
            got, self.steady, self.drivers = viewport(r.stdout), steady(r.stdout), drivers(r.stdout)
            node = panel(r.stdout)
            if got is not None and node != self.node:
                if self.node is not None and self.alive():  # it writes to a node that is not the panel any more: `keep` starts another
                    self.proc.kill()  # type: ignore[union-attr]
                self.node = node
        except (OSError, subprocess.SubprocessError):
            got, self.steady, self.drivers = None, False, ()
        self.rotation, self.device = (None, self.device) if got is None else got
        self.asked = time.monotonic()
        self._asking = False

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def warm(self) -> None:
        """Ask the rotation and the panel's node and start the writer ahead of the first touch (a second that a press
        would feel). A writer that is gone may have gone with a restart of the tablet: the node is asked anew."""
        self._warming = True
        try:
            with self.lock:
                if self.asked == 0.0 or self.rotation is None or not self.alive():
                    self.ask()
                if self.rotation in (1, 3):
                    self.open()
        finally:
            self._warmed = time.monotonic()
            self._warming = False

    def keep(self, every: float = 2.0) -> None:
        """Get the writer back when it is gone, in the background. Called often, from off a press's way.

        The tablet left the Wi-Fi and came back (2026-12-21, 19:48): the first asking found no adb and was
        not repeated for 30 s, so every press in that time went down the control channel (the way that
        cancels the player's own held touches), and the first press after it waited a second for the writer
        to start. Now whoever looks in here starts it again at once, and no press waits for it.
        """
        if self._warming or time.monotonic() - self._warmed < every:
            return
        if self.rotation is None or (self.rotation in (1, 3) and not self.alive()):
            self._warming = True
            threading.Thread(target=self.warm, daemon=True).start()

    def nudge(self, after: float = 0.0) -> bool:
        """Write something that is no touch, so that a driver that has the panel and no more use for it lets it
        go before the next touch comes (see "The driver lets go late" above); not if something was written less
        than `after` seconds ago. Never waits: with a gesture being written, or a finger of ours on the glass,
        whoever has the panel is awake already."""
        if not self._warming and not self.drivers:  # one that started after the last asking would hold the first press unwatched: right after the tablet's start the writer is there first (2026-12-22, 08:38)
            self.fresh()
        if self._warming or self.rotation not in (1, 3) or not self.alive() or time.monotonic() - self.wrote_at < after:
            return False
        if not self.lock.acquire(blocking=False):
            return False
        try:
            if self.down:
                return False
            self._tell()  # off a press's way when there is news
            self._write(no_touch(SLOT))
            self.nudges += 1
            return True
        except (OSError, AssertionError):
            self.proc = None
            return False
        finally:
            self.lock.release()

    def fresh(self) -> None:
        """Keep the rotation no older than `every` seconds, in the background."""
        if time.monotonic() - self.asked > self.every and not self._asking:
            self._asking = True
            threading.Thread(target=self.ask, daemon=True).start()

    def _start_player(self) -> subprocess.Popen | None:
        """The player on the tablet, started and heard to be ready; None if it cannot be had."""
        if not PLAYER.exists():
            return None
        try:
            if subprocess.run(["adb", "-s", self.serial, "push", str(PLAYER), PLAYER_ON_DEVICE], capture_output=True, timeout=20).returncode:
                return None
            cmd = f"CLASSPATH={PLAYER_ON_DEVICE} app_process / hok.Finger {self.node} {lift(SLOT).hex()}"
            proc = subprocess.Popen(["adb", "-s", self.serial, "shell", "-T", cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
            if select.select([proc.stdout], [], [], 4.0)[0] and proc.stdout.readline().strip() == b"ready":  # type: ignore[union-attr]
                self.told, self.sees = (), None  # a new one knows of no driver
                threading.Thread(target=self._hear, args=(proc.stdout,), daemon=True).start()
                return proc
            proc.kill()
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        return None

    def _hear(self, said) -> None:
        """Keep what the player says: `sees` or `blind`, whether it can see the drivers look; `late <us>`, after a
        gesture it made longer because one looked away."""
        try:
            for line in said:
                word, _, us = line.strip().partition(b" ")
                if word == b"late" and us.isdigit():
                    self.late.append((time.monotonic(), int(us) / 1000))
                elif word in (b"sees", b"blind"):
                    self.sees = word == b"sees"
        except (OSError, ValueError):  # it is gone
            pass

    def held(self, up: float) -> float:
        """By how many seconds the gesture that was to end at `up` (time.monotonic, or a little later: whoever waited for
        its end woke up after it) ended later, by what the player said of it right afterwards; 0 when it kept its time,
        or nothing has been said yet."""
        said = [(at - up - ms / 1000, ms / 1000) for at, ms in list(self.late)[-8:]]
        return min(((abs(d), s) for d, s in said if -0.02 <= d <= HEARD_S), default=(0.0, 0.0))[1]

    def _tell(self) -> None:
        """Tell the player which drivers run, when that is news to it -- or once more, half a minute after it could not
        see them look: one that had only just started was not at its work yet. (Never a plain `cat`: it would write
        the packet to the panel.)"""
        if not self.player or self.proc is None or self.proc.stdin is None:
            return
        anew = bool(self.told) and self.sees is False and time.monotonic() - self._told_at > TELL_AGAIN_S
        if self.told != self.drivers or anew:
            self.sees = None
            self.proc.stdin.write(watch(self.drivers))
            self.told, self._told_at = self.drivers, time.monotonic()

    def open(self) -> bool:
        """Start the writer on the tablet (once); lifts whatever an earlier one may have left down."""
        if self.proc is not None and self.proc.poll() is None:
            return True
        if self.node is None:  # no touchscreen known: nothing is written anywhere, the touch goes the old way
            return False
        try:
            self.proc = self._start_player()
            self.player = self.proc is not None
            if self.proc is None:  # no player: a plain writer, each frame sent when its time has come
                self.proc = subprocess.Popen(["adb", "-s", self.serial, "shell", "-T", f"cat > {self.node}"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, bufsize=0)
                time.sleep(0.05)
            self._write(lift(SLOT))
            self._tell()
            self.down.clear()
            return self.proc.poll() is None
        except OSError:
            self.proc = None
            return False

    def _write(self, data: bytes) -> None:
        assert self.proc is not None and self.proc.stdin is not None and len(data) % 24 == 0
        self.proc.stdin.write(packet([(0.0, data)]) if self.player else data)
        self.proc.stdin.flush()
        self.wrote_at = time.monotonic()

    def play(self, steps: list[tuple[int, float, float, float]], slot: int = SLOT) -> bool:
        """A whole gesture, from its DOWN to its UP, handed to the tablet in one piece.

        `steps`: (action, x, y, seconds after the step before) on the landscape screen, device px; the
        first a DOWN, the last an UP. The tablet keeps the times between the steps itself (see `PLAYER`).
        False: it cannot be done this way (no player, the screen not on its side, a finger of ours already
        down) and nothing was sent -- the caller sends the gesture step by step.
        """
        if self._warming:  # the writer is being started: this gesture goes the old way, at once
            return False
        with self.lock:
            if self.asked == 0.0:
                self.ask()
            self.fresh()
            if not self.alive():  # gone (the tablet was away): started again off this press's way
                self.keep(every=0.0)
                return False
            if self.rotation is None or slot in self.down or not steps or steps[0][0] != DOWN or steps[-1][0] != UP or not self.player:
                return False
            raws = [to_raw(x, y, self.device, self.rotation) for _, x, y, _ in steps]
            if any(r is None for r in raws):
                return False
            self.track = 60000 + (self.track - 59999) % 5000
            frames = [(wait, frame(action, slot, raw, self.track)) for (action, _, _, wait), raw in zip(steps, raws)]
            try:
                assert self.proc is not None and self.proc.stdin is not None
                self._tell()
                self.proc.stdin.write(packet(frames))
                self.proc.stdin.flush()
                self.wrote_at = time.monotonic()
            except (OSError, AssertionError):
                self.proc = None
                return False
            self.sent += len(frames)
            self.played += 1
            return True

    def touch(self, action: int, x: float, y: float, slot: int = SLOT) -> bool:
        """One touch event at a place on the landscape screen (device px). False: it cannot be written (the
        writer is gone, or the screen is not lying on its side), and the caller sends the gesture the old way.
        Only a DOWN answers False: once a finger of ours is down, its moves and its lift are seen through
        (a writer that dies under it is started again, which lifts it)."""
        if self._warming and slot not in self.down:  # the writer is being started: the old way, at once
            return False
        with self.lock:
            if self.asked == 0.0:
                self.ask()
            self.fresh()
            raw = None if self.rotation is None else to_raw(x, y, self.device, self.rotation)
            mine = slot in self.down
            if not mine and not self.alive():  # gone (the tablet was away): started again off this press's way
                self.keep(every=0.0)
                return False
            if raw is None or not self.open():
                if not mine:
                    return False
                if self.proc is not None:  # the screen turned under a finger of ours: lift it where it is
                    self._lift(slot)
                self.down.pop(slot, None)  # (a writer that died is started by the next touch, which lifts all)
                return True
            try:
                if action == UP:
                    self._write(frame(UP, slot, raw, self.track))
                    self.down.pop(slot, None)
                else:
                    if not mine:
                        self.track = 60000 + (self.track - 59999) % 5000
                    self._write(frame(MOVE if mine else DOWN, slot, raw, self.track))
                    self.down[slot] = raw
                self.sent += 1
                return True
            except (OSError, AssertionError):
                self.proc = None
                self.down.pop(slot, None)
                if not mine and action == DOWN:
                    return False
                self.open()  # opening lifts whatever was left down
                return True

    def _lift(self, slot: int) -> None:
        try:
            self._write(lift(slot))
        except (OSError, AssertionError):
            self.proc = None

    def close(self) -> None:
        """Lift everything of ours and stop the writer."""
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                return
            try:
                for slot, raw in list(self.down.items()):
                    self._write(frame(UP, slot, raw, self.track))
                self.down.clear()
                self.proc.stdin.close()  # type: ignore[union-attr]
            except OSError:
                pass
            self.proc = None
