"""The player on the tablet (`tools/finger_player/hok/Finger.java`), run on this machine's own Java: a pipe stands in
for the touchscreen's node, and two files for what the kernel says of the mapping driver's main thread."""

import os
import select
import shutil
import statistics
import struct
import subprocess
import threading
import time
from pathlib import Path

import pytest

from hok.live import finger as F

SOURCE = Path(__file__).parents[1] / "tools/finger_player/hok/Finger.java"
JAVA = next((j for j in ("/opt/homebrew/opt/openjdk/bin/java", shutil.which("java") or "") if j and Path(j).exists() and subprocess.run([j, "-version"], capture_output=True).returncode == 0), None)
pytestmark = pytest.mark.skipif(JAVA is None, reason="no Java on this machine")

PID = 4242
IDLE, COMMAND, LOCK, RUNS = b"sigsuspend", b"pipe_read", b"futex_wait_queue_me", b"0"  # what the thread waits for
DOWN, MOVE, END, UP = (bytes([65 + i]) * 24 for i in range(4))  # four frames that can be told apart
TICK = 0.0045


def pause(secs: float) -> None:
    """A sleep that is as long as it says (one of 30 ms was seen to last 40 on this machine)."""
    until = time.monotonic() + secs
    while (left := until - time.monotonic()) > 0:
        time.sleep(min(left, 0.0007))


def later(secs: float, do) -> None:
    threading.Thread(target=lambda: (pause(secs), do()), daemon=True).start()


class Driver:
    """The driver's main thread as the kernel shows it: asleep until its timer goes off, a look at the panel, asleep
    again. `leave` keeps it from its next look for a while, waiting for something or running."""

    def __init__(self, tmp: Path, panel, pid: int = PID):
        task = tmp / "proc" / str(pid) / "task" / str(pid)
        task.mkdir(parents=True)
        (task / "wchan").write_bytes(IDLE.ljust(24))
        (task / "status").write_bytes(self.status(0))
        self.waits, self.count = os.open(task / "wchan", os.O_WRONLY), os.open(task / "status", os.O_WRONLY)
        self.panel, self.sleeps, self.away, self.going = panel, 0, None, True
        self.seen: list[tuple[float, bytes]] = []  # (when, the frame that was on the panel)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    @staticmethod
    def status(sleeps: int) -> bytes:
        # (the other number stands first here, unlike the kernel's order: its name ends like the one that is meant)
        return b"Name:\tmain\nState:\tS (sleeping)\nnonvoluntary_ctxt_switches:\t%09d\nvoluntary_ctxt_switches:\t%09d\nMems_allowed:\t1\n" % (7 * sleeps + 5, sleeps)

    def _sleep(self, what: bytes, secs: float) -> None:
        self.sleeps += 1
        os.pwrite(self.count, self.status(self.sleeps), 0)
        os.pwrite(self.waits, what.ljust(24), 0)
        pause(secs)
        os.pwrite(self.waits, RUNS.ljust(24), 0)

    def _run(self) -> None:
        while self.going:
            self._sleep(IDLE, TICK)
            if self.away is not None:
                (secs, what), self.away = self.away, None
                pause(0.003)  # it gets there: running, no wait to be seen yet
                until = time.monotonic() + secs
                while (left := until - time.monotonic()) > 0:  # its timer wakes it there as well: the number of its sleeps goes on rising
                    self._sleep(what, min(left, TICK)) if what != RUNS else pause(min(left, TICK))
            if self.panel.came:
                self.seen.append((time.monotonic(), self.panel.came[-1][1]))

    def leave(self, secs: float, what: bytes = COMMAND) -> None:
        self.away = (secs, what)

    def stop(self) -> None:
        self.going = False
        self.thread.join(2)


class Panel:
    """The player on a pipe, and the moments at which its frames came out."""

    def __init__(self, tmp: Path):
        self.tmp, self.node = tmp, tmp / "node"
        os.mkfifo(self.node)
        self.fd = os.open(self.node, os.O_RDWR)  # both ends: neither side waits for the other to open it
        self.proc = subprocess.Popen([JAVA, "-Xshare:auto", str(SOURCE), str(self.node), (b"L" * 24).hex(), str(tmp / "proc")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        assert self.says() == b"ready"
        self.came: list[tuple[float, bytes]] = []  # (when, frame)
        self.open = True
        threading.Thread(target=self._read, daemon=True).start()

    def says(self, secs: float = 30.0) -> bytes:
        return self.proc.stdout.readline().strip() if select.select([self.proc.stdout], [], [], secs)[0] else b""

    def _read(self) -> None:
        while self.open:
            if select.select([self.fd], [], [], 0.05)[0]:
                got, now = os.read(self.fd, 4096), time.monotonic()
                self.came += [(now, got[i : i + 24]) for i in range(0, len(got), 24)]

    def send(self, data: bytes) -> None:
        self.proc.stdin.write(data)

    def watch(self, *pids: int) -> bytes:
        self.send(F.watch(pids))
        return self.says(2.0)

    def play(self, waits: tuple[float, ...] = (0.0, 0.036, 0.004, 0.032)) -> list[float]:
        """One gesture; the times between its frames, ms."""
        n = len(self.came)
        self.send(F.packet(list(zip(waits, (DOWN, MOVE, END, UP)))))
        until = time.monotonic() + 1.0
        while len(self.came) < n + 4 and time.monotonic() < until:
            time.sleep(0.002)
        at = [t for t, _ in self.came[n:]]
        assert [f for _, f in self.came[n:]] == [DOWN, MOVE, END, UP]
        return [(b - a) * 1000 for a, b in zip(at, at[1:])]

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait(5)
        time.sleep(0.02)
        self.open = False


@pytest.fixture
def panel(tmp_path):
    p = Panel(tmp_path)
    p.play()  # the first one warms the machine up
    yield p
    if p.proc.poll() is None:
        p.close()


@pytest.fixture
def driver(tmp_path, panel):
    d = Driver(tmp_path, panel)
    yield d
    d.stop()


def near(got: list[float], want: tuple[float, ...], most: float = 2.5) -> bool:
    return all(abs(g - w) <= most for g, w in zip(got, want))


def typical(panel: Panel, n: int = 5) -> list[float]:
    return [statistics.median(x) for x in zip(*(panel.play() for _ in range(n)))]


def test_the_frames_keep_their_times_with_no_driver_and_with_one_that_looks(panel, driver):
    assert near(typical(panel), (36, 4, 32))
    assert panel.watch(PID) == b"sees"
    assert near(typical(panel), (36, 4, 32))


@pytest.mark.parametrize("what", [COMMAND, LOCK, RUNS])
def test_the_finger_stays_on_the_button_until_the_driver_has_looked(panel, driver, what):
    """Whatever keeps it: its command, a lock somebody holds, or work of its own."""
    panel.watch(PID)
    driver.leave(0.060, what)
    pause(0.006)  # it has gone
    t0 = time.monotonic()
    press, step, hold = panel.play()
    assert near([step, hold], (4, 32), most=4.0)  # the rest of the gesture is as it was
    first = next(t for t, f in driver.seen if t > t0 and f == DOWN)
    moved = next(t for t, f in panel.came[-4:] if f == MOVE)
    assert first < moved <= first + 3 * TICK + 0.004 and press > 45


def test_the_finger_stays_at_the_drags_end_until_the_driver_has_looked(panel, driver):
    panel.watch(PID)
    later(0.030, lambda: driver.leave(0.060))  # while the finger is on the button, seen already
    press, step, hold = panel.play()
    assert near([press, step], (36, 4)) and 45 < hold < 85
    up = panel.came[-1][0]
    assert any(up - 0.030 < t < up and f == END for t, f in driver.seen)


def test_a_short_look_away_that_leaves_time_to_look_changes_nothing(panel, driver):
    panel.watch(PID)
    driver.leave(0.010)
    assert near(panel.play(), (36, 4, 32), most=4.0)


def test_a_driver_that_stops_looking_is_waited_for_a_few_times_and_then_no_more(panel, driver):
    panel.watch(PID)
    driver.leave(5.0)
    pause(0.006)
    press, step, hold = panel.play()  # its lift is waited for as well
    assert 36 + 70 <= press <= 36 + 80 + 12 and 32 + 70 <= hold <= 32 + 80 + 12
    slow = panel.play()
    assert panel.says(2.0).startswith(b"late")
    assert near(panel.play(), (36, 4, 32), most=4.0), slow
    assert b"blind" in [panel.says(1.0) for _ in range(2)]


def test_a_driver_that_has_ended_or_never_was_is_not_waited_for(panel, driver):
    assert panel.watch(777) == b"blind"
    assert near(panel.play(), (36, 4, 32), most=4.0)
    assert panel.watch(777, PID) == b"blind"  # of one of the two nothing is known: no gesture may count on being seen
    panel.send(F.watch(()))
    assert near(panel.play(), (36, 4, 32), most=4.0)


def test_a_watched_driver_that_ends_is_not_waited_for_and_that_is_said(panel, driver):
    """Another may have taken its place, which nobody watches: the server must stop making its rests short."""
    assert panel.watch(PID) == b"sees"
    driver.stop()
    os.ftruncate(driver.count, 0)  # the kernel has no more to say of it
    assert near(panel.play(), (36, 4, 32), most=4.0)
    assert panel.says(1.0) == b"blind"
    assert near(panel.play(), (36, 4, 32), most=4.0)


def test_a_driver_that_sleeps_and_never_wakes_is_not_waited_for(panel, tmp_path):
    d = Driver(tmp_path, panel)
    d.stop()
    os.pwrite(d.waits, IDLE.ljust(24), 0)  # asleep where it waits for its timer, and the timer is off
    assert panel.watch(PID) == b"blind"
    assert near(panel.play(), (36, 4, 32), most=4.0)


def test_a_lift_is_seen_before_the_next_finger_goes_down(panel, driver):
    """Two gestures handed over at once: a driver that was away at the first one's lift would see one finger jump."""
    panel.watch(PID)
    n, g = len(panel.came), F.packet(list(zip((0.0, 0.036, 0.004, 0.032), (DOWN, MOVE, END, UP))))
    later(0.062, lambda: driver.leave(0.040))  # the drag's end has been at rest for 20 ms, and was seen
    t0 = time.monotonic()
    panel.send(g + g)
    pause(0.35)
    at = [t for t, _ in panel.came[n:]]
    assert [f for _, f in panel.came[n:]] == [DOWN, MOVE, END, UP] * 2
    assert abs((at[3] - at[0]) * 1000 - 72) <= 4 and (at[4] - at[3]) * 1000 > 20
    assert any(at[3] < t < at[4] and f == UP for t, f in driver.seen if t > t0)


def test_with_no_driver_the_next_gesture_follows_at_once(panel):
    n, g = len(panel.came), F.packet(list(zip((0.0, 0.036, 0.004, 0.032), (DOWN, MOVE, END, UP))))
    panel.send(g + g)
    pause(0.25)
    at = [t for t, _ in panel.came[n:]]
    assert len(at) == 8 and (at[4] - at[3]) * 1000 < 4


def test_the_player_says_by_how_much_it_was_late(panel, driver):
    panel.watch(PID)
    driver.leave(0.060)
    pause(0.006)
    panel.play()
    word, us = panel.says(1.0).split()
    assert word == b"late" and 10_000 <= int(us) <= 50_000


def test_single_touches_are_never_held_back(panel, driver):
    panel.watch(PID)
    driver.leave(0.200)
    pause(0.006)
    n, t = len(panel.came), time.monotonic()
    panel.send(F.packet([(0.0, MOVE)]))
    while len(panel.came) == n and time.monotonic() < t + 1.0:
        time.sleep(0.001)
    assert panel.came[-1][0] - t < 0.015


def test_a_player_whose_server_has_gone_lifts_the_finger(panel):
    panel.close()
    assert panel.came[-1][1] == b"L" * 24


def test_no_gesture_is_lost_on_a_driver_that_looks_away_all_the_time(panel, driver):
    """A driver as it was measured, only busier: about four times in each second it stops looking for 22 to 45 ms, for
    its command or something else. What it saw of each gesture decides what the game gets: the drag, a tap (never
    seen at the drag's end), or nothing."""
    going = True

    def busy() -> None:
        k = 0
        while going:
            pause(0.12 + 0.013 * (k % 7))
            driver.leave(0.022 + 0.0046 * (k % 6), (COMMAND, LOCK, RUNS)[k % 3])
            k += 1

    def lost(n: int) -> int:
        out = 0
        for _ in range(n):
            t0 = time.monotonic()
            panel.play((0.0, 0.012, 0.004, 0.012))  # the short rests, which such a driver would sleep through often
            time.sleep(0.05)
            states = [f for t, f in driver.seen if t >= t0]
            out += DOWN not in states or END not in states or UP not in states
        return out

    runs = threading.Thread(target=busy, daemon=True)
    runs.start()
    time.sleep(0.05)
    without = lost(60)
    assert panel.watch(PID) == b"sees"
    with_it = lost(60)
    going = False
    runs.join(2)
    assert with_it == 0 and without >= 3, (without, with_it)


def test_the_packet_of_drivers_names_each_by_its_number():
    assert F.watch((6316, 70000)) == struct.pack(">BBII", 0, 2, 6316, 70000) and F.watch(()) == b"\0\0"
