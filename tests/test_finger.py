"""The finger written into the tablet's own touchscreen: its place in the panel's frame and its events."""

import hashlib
import struct
import subprocess
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

from hok.live import finger as F

DEVICE = (2800, 1752)


def events(data: bytes) -> list[tuple[int, int, int]]:
    assert len(data) % 24 == 0
    return [struct.unpack("<qqHHi", data[i : i + 24])[2:] for i in range(0, len(data), 24)]


def to_screen(raw: tuple[int, int], rotation: int) -> tuple[int, int]:
    """Android's own way from the panel to the screen (TouchInputMapper), for the two landscape rotations."""
    w, h = DEVICE
    return (raw[1], (h - 1) - raw[0]) if rotation == 1 else ((w - 1) - raw[1], raw[0])


def test_a_place_on_the_screen_comes_back_through_the_systems_own_mapping():
    for rotation in (1, 3):
        for place in ((0, 0), (2799, 1751), (432, 1394), (2333, 1128), (1400, 876)):
            raw = F.to_raw(*place, DEVICE, rotation)
            assert 0 <= raw[0] <= 1751 and 0 <= raw[1] <= 2799
            assert to_screen(raw, rotation) == place


def test_the_two_landscape_ways_are_each_others_mirror_through_the_middle():
    a, b = F.to_raw(2333, 1128, DEVICE, 1), F.to_raw(2333, 1128, DEVICE, 3)
    assert (a[0] + b[0], a[1] + b[1]) == (1751, 2799)


def test_nothing_is_written_when_the_screen_stands_upright_or_is_not_known():
    assert F.to_raw(100, 100, DEVICE, 0) is None and F.to_raw(100, 100, DEVICE, 2) is None


def test_the_rotation_and_size_are_read_from_the_systems_own_words():
    line = "      Viewport INTERNAL: displayId=0, uniqueId=local:46, port=130, orientation=3, logicalFrame=[0, 0, 2800, 1752], physicalFrame=[0, 0, 2800, 1752], deviceSize=[2800, 1752], isActive=true"
    assert F.viewport(line) == (3, (2800, 1752))
    assert F.viewport("no such line") is None


def test_a_down_names_its_slot_its_id_and_its_place_twice_so_the_place_always_goes_through():
    ev = events(F.frame(F.DOWN, F.SLOT, (1128, 466), 60001))
    assert ev[0] == (F.EV_ABS, F.ABS_MT_SLOT, F.SLOT) and ev[1] == (F.EV_ABS, F.ABS_MT_TRACKING_ID, 60001)
    xs = [v for k, c, v in ev if (k, c) == (F.EV_ABS, F.ABS_MT_POSITION_X)]
    ys = [v for k, c, v in ev if (k, c) == (F.EV_ABS, F.ABS_MT_POSITION_Y)]
    assert xs == [1129, 1128] and ys == [467, 466]  # one off, then right: the kernel passes on only a change
    assert ev[-1] == (F.EV_SYN, F.SYN_REPORT, 0)


def test_the_first_place_of_a_down_stays_on_the_panel_at_its_far_edges():
    ev = events(F.frame(F.DOWN, F.SLOT, (1751, 2799), 60001))
    assert [v for k, c, v in ev if c == F.ABS_MT_POSITION_X] == [1750, 1751]
    assert [v for k, c, v in ev if c == F.ABS_MT_POSITION_Y] == [2798, 2799]


def test_touching_is_said_off_then_on_in_every_frame_that_is_not_a_lift():
    for action in (F.DOWN, F.MOVE):
        keys = [(c, v) for k, c, v in events(F.frame(action, F.SLOT, (10, 20), 60001)) if k == F.EV_KEY]
        assert keys == [(F.BTN_TOUCH, 0), (F.BTN_TOUCH, 1), (F.BTN_TOOL_FINGER, 0), (F.BTN_TOOL_FINGER, 1)]


def test_a_move_gives_no_new_id_and_a_lift_says_its_place_before_it_lets_go():
    move = events(F.frame(F.MOVE, F.SLOT, (10, 20), 60001))
    assert not [e for e in move if e[1] == F.ABS_MT_TRACKING_ID]
    up = events(F.frame(F.UP, F.SLOT, (10, 20), 60001))
    cut = up.index((F.EV_SYN, F.SYN_REPORT, 0))
    assert (F.EV_ABS, F.ABS_MT_POSITION_X, 10) in up[:cut] and (F.EV_ABS, F.ABS_MT_POSITION_Y, 20) in up[:cut]
    assert up[cut + 1 :] == [(F.EV_ABS, F.ABS_MT_SLOT, F.SLOT), (F.EV_ABS, F.ABS_MT_TRACKING_ID, -1), (F.EV_SYN, F.SYN_REPORT, 0)]
    assert not [e for e in up if e[0] == F.EV_KEY]  # a real finger may still be down: "nothing touches" is the panel's to say


def test_the_slot_is_one_flydigis_reader_keeps():
    assert F.SLOT < 3


class Pipe:
    def __init__(self):
        self.wrote: list[bytes] = []

    def write(self, data: bytes) -> None:
        self.wrote.append(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


class Proc:
    def __init__(self):
        self.stdin, self.gone = Pipe(), False

    def poll(self):
        return 0 if self.gone else None

    def kill(self):
        self.gone = True


def a_finger(rotation: int | None = 3) -> F.Finger:
    f = F.Finger("nobody", every=1e9)
    f.rotation, f.asked = rotation, 1e18  # asked already, and never again
    f.proc = Proc()
    return f


def test_a_gesture_is_written_as_down_moves_and_a_lift():
    f = a_finger()
    assert f.touch(F.DOWN, 2333, 1128) and f.touch(F.MOVE, 2300, 1100) and f.touch(F.UP, 2300, 1100)
    kinds = [[e for e in events(w) if e[1] == F.ABS_MT_TRACKING_ID] for w in f.proc.stdin.wrote]
    assert [len(k) for k in kinds] == [1, 0, 1] and kinds[2][0][2] == -1 and f.down == {} and f.sent == 3


def test_with_the_screen_upright_a_down_is_refused_and_the_old_way_is_taken():
    f = a_finger(rotation=0)
    assert f.touch(F.DOWN, 100, 100) is False and f.proc.stdin.wrote == []


def test_a_finger_of_ours_is_lifted_when_the_screen_turns_under_it():
    f = a_finger()
    assert f.touch(F.DOWN, 2333, 1128)
    f.rotation = 0
    assert f.touch(F.MOVE, 2300, 1100) is True and f.down == {}
    assert events(f.proc.stdin.wrote[-1])[1] == (F.EV_ABS, F.ABS_MT_TRACKING_ID, -1)


# -- the screen that sends its touches through the finger, and the watcher's look --------------------------

import threading  # noqa: E402

import numpy as np  # noqa: E402

from hok.live import aim as A  # noqa: E402
from hok.live import screen as SC  # noqa: E402


class Sock:
    def __init__(self):
        self.sent: list[bytes] = []

    def sendall(self, data: bytes) -> None:
        self.sent.append(data)


class Fake:
    """A finger that takes a DOWN or refuses it, and keeps what it was given."""

    device = (2800, 1752)

    def __init__(self, takes: bool):
        self.takes, self.got = takes, []

    def touch(self, action: int, x: float, y: float) -> bool:
        if action == F.DOWN and not self.takes:
            return False
        self.got.append((action, round(x), round(y)))
        return True


def a_hand(takes: bool) -> A.Hand:
    h = A.Hand.__new__(A.Hand)  # no device: nothing is started
    h.finger, h._by_finger, h.by = Fake(takes), False, {"finger": 0, "control": 0}
    h.size, h.sent, h._ctl, h._ctl_lock = (1920, 1200), 0, Sock(), threading.Lock()
    return h


def test_a_gesture_goes_as_a_finger_of_the_touchscreen_in_the_devices_own_pixels():
    h = a_hand(takes=True)
    h.touch(SC.DOWN, 1600, 774)
    h.touch(SC.MOVE, 1580, 760)
    h.touch(SC.UP, 1580, 760, 0)
    assert h.finger.got == [(SC.DOWN, 2333, 1130), (SC.MOVE, 2304, 1110), (SC.UP, 2304, 1110)]  # 1600 x 2800/1920, 774 x 1752/1200
    assert h._ctl.sent == [] and h.by == {"finger": 1, "control": 0}


def test_a_gesture_the_finger_refuses_goes_whole_down_the_control_channel():
    h = a_hand(takes=False)
    h.touch(SC.DOWN, 1600, 774)
    h.touch(SC.MOVE, 1580, 760)
    h.touch(SC.UP, 1580, 760, 0)
    assert len(h._ctl.sent) == 3 and h.finger.got == [] and h.by == {"finger": 0, "control": 1}


def test_the_next_gesture_tries_the_finger_again():
    h = a_hand(takes=False)
    h.touch(SC.DOWN, 1600, 774)
    h.touch(SC.UP, 1600, 774, 0)
    h.finger.takes = True
    h.touch(SC.DOWN, 1600, 774)
    h.touch(SC.UP, 1600, 774, 0)
    assert len(h._ctl.sent) == 2 and len(h.finger.got) == 2


def an_aim(view: dict) -> tuple[A.Aim, list]:
    aim = A.Aim.__new__(A.Aim)
    read: list = []

    def reads(frame, posts=False, boxes=None):
        read.append(posts)
        return {"me": "read", "enemies": []}

    aim.view = reads
    return aim, read


VIEW = {"me": {"ground": [960.0, 626.0]}, "enemies": [{"what": "post", "d": 0.5}, {"what": "hero", "d": 0.9}]}


def test_a_press_takes_the_watchers_view_of_the_same_picture_and_reads_nothing():
    aim, read = an_aim(VIEW)
    frame = np.zeros((4, 4, 3), np.uint8)
    aim._pictured, aim._glance = (10.000, frame), (10.000, frame, VIEW)
    ms: dict = {}
    assert aim.look(frame, posts=True, ms=ms) is VIEW and read == [] and ms["glance"] == 0.0
    assert aim.glanced == {"used": 1, "read": 0}


def test_the_view_of_the_picture_before_is_taken_too_and_its_age_is_said():
    aim, read = an_aim(VIEW)
    old, new = np.zeros((4, 4, 3), np.uint8), np.ones((4, 4, 3), np.uint8)
    aim._pictured, aim._glance = (10.033, new), (10.000, old, VIEW)
    ms: dict = {}
    assert aim.look(new, ms=ms) is VIEW and read == [] and ms["glance"] == 33.0


def test_an_older_view_is_not_taken_and_the_picture_is_read():
    aim, read = an_aim(VIEW)
    old, new = np.zeros((4, 4, 3), np.uint8), np.ones((4, 4, 3), np.uint8)
    aim._pictured, aim._glance = (10.100, new), (10.000, old, VIEW)
    assert aim.look(new)["me"] == "read" and read == [True] and aim.glanced == {"used": 0, "read": 1}


def test_a_picture_that_came_late_does_not_make_the_press_wait_for_its_reading():
    # over Wi-Fi the pictures come in fits and starts: the newest is 67 ms after the one the watcher has read
    # and is being read now -- the press takes the look that is there
    aim, read = an_aim(VIEW)
    old, new = np.zeros((4, 4, 3), np.uint8), np.ones((4, 4, 3), np.uint8)
    aim._pictured, aim._glance, aim._glancing = (10.067, new), (10.000, old, VIEW), 10.067
    ms: dict = {}
    t = time.perf_counter()
    assert aim.look(new, ms=ms) is VIEW and read == [] and ms["glance"] == 67.0
    assert time.perf_counter() - t < 0.005


def test_a_picture_that_was_not_the_one_just_taken_is_always_read():
    aim, read = an_aim(VIEW)
    taken, other = np.zeros((4, 4, 3), np.uint8), np.ones((4, 4, 3), np.uint8)
    aim._pictured, aim._glance = (10.000, taken), (10.000, taken, VIEW)
    assert aim.look(other)["me"] == "read" and read == [True]


def test_with_no_watcher_the_picture_is_read():
    aim, read = an_aim(VIEW)
    frame = np.zeros((4, 4, 3), np.uint8)
    aim._pictured = (10.0, frame)
    assert aim.look(frame, posts=False)["me"] == "read" and read == [False]


def test_without_posts_the_watchers_view_is_given_with_the_posts_left_out():
    aim, _ = an_aim(VIEW)
    frame = np.zeros((4, 4, 3), np.uint8)
    aim._pictured, aim._glance = (10.0, frame), (10.0, frame, VIEW)
    got = aim.look(frame, posts=False)
    assert got["me"] is VIEW["me"] and [e["what"] for e in got["enemies"]] == ["hero"]
    assert len(VIEW["enemies"]) == 2  # the watcher's own view is left whole


def test_a_view_of_a_picture_that_came_since_is_taken_too():
    aim, read = an_aim(VIEW)
    taken, newer = np.zeros((4, 4, 3), np.uint8), np.ones((4, 4, 3), np.uint8)
    aim._pictured, aim._glance = (10.000, taken), (10.033, newer, VIEW)
    ms: dict = {}
    assert aim.look(taken, ms=ms) is VIEW and read == [] and ms["glance"] == -33.0


def test_a_press_waits_for_the_watcher_when_it_is_reading_the_very_picture():
    aim, read = an_aim(VIEW)
    old, new = np.zeros((4, 4, 3), np.uint8), np.ones((4, 4, 3), np.uint8)
    aim._pictured, aim._glance, aim._glancing = (10.100, new), (10.000, old, VIEW), 10.100
    fresh = {"me": "fresh", "enemies": []}

    def finish():
        aim._glance, aim._glancing = (10.100, new, fresh), None

    threading.Timer(0.01, finish).start()
    assert aim.look(new) is fresh and read == []


def test_a_watcher_that_does_not_finish_is_not_waited_for_long():
    aim, read = an_aim(VIEW)
    old, new = np.zeros((4, 4, 3), np.uint8), np.ones((4, 4, 3), np.uint8)
    aim._pictured, aim._glance, aim._glancing = (10.100, new), (10.000, old, VIEW), 10.100
    assert aim.look(new)["me"] == "read" and read == [True]


# -- what a press reads of the picture: the swords' reach and 2 cm more -------------------------------------


def _camp_picture() -> tuple[np.ndarray, list]:
    """The hero in the middle of a 1920 px wide picture, a post within reach and one far to the right."""
    frame = np.full((1200, 1920, 3), (60, 120, 70), np.uint8)
    frame[696:710, 700:928] = (40, 40, 230)  # a post's bar, within reach
    frame[300:314, 1690:1918] = (40, 40, 230)  # another, at the picture's right edge
    return frame, [("friendly", 857.0, 532.0, 1063.0, 626.0, 0.9)]


def _the_heros_bar(frame: np.ndarray, x0: int, colour: tuple[int, int, int]) -> tuple:
    frame[535:553, x0 : x0 + 206] = colour
    return ("friendly", float(x0), 532.0, x0 + 206.0, 626.0, 0.9)


def test_the_heros_own_bar_covered_for_a_moment_is_where_it_was():
    aim = A.Aim.__new__(A.Aim)
    aim.hero = "none of the presets"
    clear, covered = np.full((1200, 1920, 3), (60, 60, 60), np.uint8), np.full((1200, 1920, 3), (200, 60, 200), np.uint8)
    own = _the_heros_bar(clear, 857, (80, 220, 90))  # the player's own green
    foe = ("enemy", 1069.0, 432.0, 1275.0, 526.0, 0.9)
    assert aim.view(covered, boxes=[foe]) == {"me": None, "enemies": []}  # never seen: nowhere to aim from
    first = aim.view(clear, boxes=[own, foe])
    # a burst over it: the detector finds the enemy alone. The camera is fixed to the hero, so nothing has moved
    again = aim.view(covered, boxes=[foe])
    assert again["me"]["ground"] == first["me"]["ground"] and again["enemies"][0]["d"] == first["enemies"][0]["d"]
    aim._mine = (time.monotonic() - A.ME_KEPT_S - 0.1, aim._mine[1])
    assert aim.view(covered, boxes=[foe])["me"] is None  # gone for longer than a burst lasts: dead, or the picture is elsewhere


def test_a_teammates_bar_is_not_taken_for_the_heros_own_while_that_is_covered():
    aim = A.Aim.__new__(A.Aim)
    aim.hero = "none of the presets"
    frame = np.full((1200, 1920, 3), (60, 60, 60), np.uint8)
    own = _the_heros_bar(frame, 857, (80, 220, 90))
    mate = _the_heros_bar(frame, 1300, (230, 150, 60))  # blue
    assert aim.view(frame, boxes=[mate, own])["me"]["box"][0] == 857.0
    assert aim.view(frame, boxes=[mate])["me"]["box"][0] == 857.0  # the own bar not found: where it was, not at the mate's
    alone = A.Aim.__new__(A.Aim)
    alone.hero = "none of the presets"
    assert alone.view(frame, boxes=[mate])["me"] is None


def test_a_press_reads_posts_within_the_swords_reach_and_the_bench_reads_the_whole_picture():
    aim = A.Aim.__new__(A.Aim)
    aim.hero = "none of the presets"
    aim.pads = lambda fw: []
    frame, boxes = _camp_picture()
    near = [e["box"][0] for e in aim.view(frame, posts=True, boxes=boxes)["enemies"]]
    every = [e["box"][0] for e in aim.view(frame, posts=True, boxes=boxes, whole=True)["enemies"]]
    assert [round(x) for x in near] == [700] and sorted(round(x) for x in every) == [700, 1690]


def test_two_askers_at_once_open_one_screen(monkeypatch):
    made: list = []

    class Screen:
        state = "on"

        def __init__(self, serial, control=False):
            made.append(self)

        def start(self):
            time.sleep(0.05)

        def frame(self):
            return (1.0, np.zeros((4, 4, 3), np.uint8))

    from hok.live import session as L

    monkeypatch.setattr(A, "Hand", Screen)
    monkeypatch.setattr(L, "profile_for", lambda serial: object())
    aim = A.Aim.__new__(A.Aim)
    aim.serial, aim.screen, aim.ensure_tracking = "tablet", None, lambda: None
    aim._open_lock = threading.Lock()
    got: list = []
    askers = [threading.Thread(target=lambda: got.append(aim.open())) for _ in range(4)]
    for a in askers:
        a.start()
    for a in askers:
        a.join()
    assert len(made) == 1 and all(g is made[0] for g in got)


# -- a whole gesture in one packet, its timing kept on the tablet ------------------------------------------


def unpack(data: bytes) -> list[tuple[float, bytes]]:
    """A player packet back into (seconds to wait, frame) -- what `tools/finger_player/hok/Finger.java` reads."""
    n, at, out = data[0], 1, []
    for _ in range(n):
        wait, size = struct.unpack(">IH", data[at : at + 6])
        out.append((wait / 1e6, data[at + 6 : at + 6 + size]))
        at += 6 + size
    assert at == len(data)
    return out


CAST = [(F.DOWN, 2333, 1128, 0.0), (F.MOVE, 2400, 1060, 0.010), (F.MOVE, 2467, 993, 0.008), (F.UP, 2467, 993, 0.018)]


def a_player(rotation: int | None = 3) -> F.Finger:
    f = a_finger(rotation)
    f.player = True
    return f


def test_a_packet_says_how_many_frames_and_each_ones_wait_and_length():
    frames = [(0.0, b"a" * 24), (0.010, b"b" * 48), (0.0185, b"c" * 72)]
    data = F.packet(frames)
    assert data[0] == 3 and unpack(data) == [(0.0, b"a" * 24), (0.010, b"b" * 48), (0.0185, b"c" * 72)]


def test_a_cast_goes_to_the_player_as_one_write_from_down_to_lift():
    f = a_player()
    assert f.play(CAST)
    (data,) = f.proc.stdin.wrote  # one write: nothing of the network can come between its frames
    frames = unpack(data)
    assert [w for w, _ in frames] == [0.0, 0.010, 0.008, 0.018]
    ids = [[e[2] for e in events(fr) if e[1] == F.ABS_MT_TRACKING_ID] for _, fr in frames]
    assert len(ids[0]) == 1 and ids[0][0] >= 0 and ids[1] == ids[2] == [] and ids[3] == [-1]
    places = [[e[2] for e in events(fr) if e[1] in (F.ABS_MT_POSITION_X, F.ABS_MT_POSITION_Y)][-2:] for _, fr in frames]
    assert places == [list(F.to_raw(x, y, DEVICE, 3)) for _, x, y, _ in CAST]
    assert f.down == {} and f.played == 1 and f.sent == 4


def test_single_touches_go_through_the_player_as_packets_of_one_frame():
    f = a_player()
    assert f.touch(F.DOWN, 2333, 1128) and f.touch(F.UP, 2333, 1128)
    assert [[w for w, _ in unpack(d)] for d in f.proc.stdin.wrote] == [[0.0], [0.0]]


def test_without_the_player_a_whole_gesture_is_not_sent_and_the_caller_goes_step_by_step():
    f = a_finger()  # a plain writer
    assert not f.play(CAST) and f.proc.stdin.wrote == []
    assert f.touch(F.DOWN, 2333, 1128) and len(f.proc.stdin.wrote[0]) % 24 == 0  # raw frames, as before


def test_a_whole_gesture_is_refused_upright_half_made_or_with_a_finger_of_ours_already_down():
    assert not a_player(rotation=None).play(CAST) and not a_player(rotation=0).play(CAST)
    assert not a_player().play(CAST[:-1]) and not a_player().play(CAST[1:]) and not a_player().play([])
    f = a_player()
    f.touch(F.DOWN, 500, 1400)
    n = len(f.proc.stdin.wrote)
    assert not f.play(CAST) and len(f.proc.stdin.wrote) == n


class Whole(Fake):
    def __init__(self, takes: bool, plays: bool):
        super().__init__(takes)
        self.plays, self.played = plays, []

    def play(self, steps) -> bool:
        if self.plays:
            self.played.append([(a, round(x), round(y), w) for a, x, y, w in steps])
        return self.plays


def test_the_hand_gives_a_whole_gesture_to_the_finger_in_the_devices_own_pixels():
    h = a_hand(takes=True)
    h.finger = Whole(True, plays=True)
    assert h.gesture([(SC.DOWN, 1600, 774, 0.0), (SC.UP, 1580, 760, 0.02)])
    assert h.finger.played == [[(SC.DOWN, 2333, 1130, 0.0), (SC.UP, 2304, 1110, 0.02)]] and h.by == {"finger": 1, "control": 0, "whole": 1}
    h.finger = Whole(True, plays=False)
    assert not h.gesture([(SC.DOWN, 1600, 774, 0.0), (SC.UP, 1580, 760, 0.02)]) and h.by["finger"] == 1


class Glass:
    """A screen that records what a cast asks of it."""

    def __init__(self, whole: bool):
        self.whole, self.gestures, self.touches = whole, [], []

    def frame(self):
        return None

    def gesture(self, steps) -> bool:
        if self.whole:
            self.gestures.append(steps)
        return self.whole

    def touch(self, action, x, y, pressure=0xFFFF) -> None:
        self.touches.append((action, round(x), round(y)))


def a_caster(whole: bool) -> tuple[A.Aim, Glass]:
    aim = A.Aim.__new__(A.Aim)
    glass = Glass(whole)
    aim.open = lambda: glass
    aim._frame_size = lambda calib: (1920, 1200)
    return aim, glass


CALIB = {"device": (2800, 1752), "buttons": {"3": (2333, 1128)}}


def test_a_cast_is_one_whole_gesture_with_the_press_the_path_and_the_rest_in_its_waits():
    aim, glass = a_caster(whole=True)
    t0 = time.monotonic()
    aim.fling("3", 0.0, CALIB, {"press": 0.010, "gap": 0.008, "hold": 0.010, "steps": 2})
    took = time.monotonic() - t0
    (g,) = glass.gestures
    assert [s[0] for s in g] == [SC.DOWN, SC.MOVE, SC.MOVE, SC.UP] and [round(s[3], 3) for s in g] == [0.0, 0.010, 0.008, 0.018]
    k = 1920 / 2800
    assert [round(s[1]) for s in g] == [round(2333 * k), round((2333 + A.SI.DRAG_DEV / 2) * k), round((2333 + A.SI.DRAG_DEV) * k), round((2333 + A.SI.DRAG_DEV) * k)]
    assert glass.touches == [] and 0.036 <= took < 0.08  # the caller waits out the gesture it sent


def test_a_cast_goes_touch_by_touch_when_the_whole_gesture_is_refused():
    aim, glass = a_caster(whole=False)
    aim.fling("3", 0.0, CALIB, {"press": 0.005, "gap": 0.005, "hold": 0.0, "steps": 2})
    assert [t[0] for t in glass.touches] == [SC.DOWN, SC.MOVE, SC.MOVE, SC.UP] and glass.gestures == []


# ---------------------------------------------------------------- the writer after the tablet was away


def settled(f: F.Finger) -> None:
    until = time.monotonic() + 2.0
    while f._warming and time.monotonic() < until:
        time.sleep(0.005)
    assert not f._warming


def a_lost_finger(rotation: int | None) -> tuple[F.Finger, list]:
    """A finger whose writer is gone, with an adb that answers: asked, it says the screen lies on its side;
    opened, it gives a writer."""
    f = F.Finger("nobody", every=1e9)
    f.rotation, f.asked = rotation, 1e18
    did: list[str] = []

    def ask() -> None:
        did.append("ask")
        f.rotation = 3

    def open_() -> bool:
        did.append("open")
        f.proc, f.player = Proc(), True
        return True

    f.ask, f.open = ask, open_
    return f, did


def test_a_writer_that_is_gone_is_started_again_off_the_presss_way():
    f, did = a_lost_finger(3)
    t = time.monotonic()
    assert f.play(CAST) is False  # this gesture goes the old way: it does not wait for the start
    assert time.monotonic() - t < 0.2
    settled(f)
    assert did == ["ask", "open"] and f.play(CAST) is True  # and the next one finds the writer there


def test_a_single_touch_does_not_start_the_writer_on_its_own_way_either():
    f, did = a_lost_finger(3)
    assert f.touch(F.DOWN, 2333, 1128) is False and F.SLOT not in f.down
    settled(f)
    assert did == ["ask", "open"] and f.touch(F.DOWN, 2333, 1128) is True


def test_while_the_writer_is_being_started_a_press_goes_the_old_way_at_once():
    f = a_player()
    f._warming = True
    with f.lock:  # the start holds the finger for as long as adb takes
        t = time.monotonic()
        assert f.play(CAST) is False and f.touch(F.DOWN, 2333, 1128) is False
        assert time.monotonic() - t < 0.05
    assert f.proc.stdin.wrote == []


def test_an_asking_that_found_no_tablet_is_repeated_by_whoever_looks_in():
    f, did = a_lost_finger(None)  # asked once, when the tablet was away: no answer
    f.keep()
    settled(f)
    assert did == ["ask", "open"] and f.rotation == 3 and f.alive()
    f._warmed = 0.0
    f.keep()
    settled(f)
    assert did == ["ask", "open"]  # there again: nothing more is asked or started


def test_looking_in_starts_one_start_at_a_time_and_not_more_often_than_asked():
    f, did = a_lost_finger(3)
    f.open = lambda: did.append("open") or False  # a start that fails (the tablet is still away)
    f.keep(every=30.0)
    settled(f)
    f.keep(every=30.0)
    f.keep(every=30.0)
    settled(f)
    assert did == ["ask", "open"]
    f.keep(every=0.0)
    settled(f)
    assert did == ["ask", "open"] * 2


def test_an_upright_screen_is_left_alone():
    f, did = a_lost_finger(0)
    f.keep()
    settled(f)
    assert did == [] and f.play(CAST) is False


def test_every_asker_of_the_screen_looks_in_on_the_finger():
    class Seen:
        state, kept = "on", 0

        def frame(self):
            return (1, None)

        def keep(self):
            self.kept += 1

    aim = A.Aim.__new__(A.Aim)
    aim.screen, aim._opened_at = Seen(), time.monotonic()
    assert aim.open() is aim.screen and aim.open() is aim.screen and aim.screen.kept == 2


def test_a_tap_is_one_whole_gesture_too_and_goes_touch_by_touch_when_that_is_refused():
    aim, glass = a_caster(True)
    aim.tap("3", CALIB, hold=0.03)
    assert [[(a, round(x), round(y), w) for a, x, y, w in g] for g in glass.gestures] == [[(SC.DOWN, 1600, 773, 0.0), (SC.UP, 1600, 773, 0.03)]]
    assert glass.touches == []
    aim, glass = a_caster(False)
    aim.tap("3", CALIB, hold=0.01)
    assert glass.touches == [(SC.DOWN, 1600, 773), (SC.UP, 1600, 773)] and glass.gestures == []


def test_a_casts_rests_outlast_the_drivers_longest_gap_between_looks():
    """Flydigi's driver was seen not to look at the panel for up to 31 ms, and looks every 4.5 ms otherwise.
    The finger must still be on the button at the first look after such a gap (else the touch begins beside
    the button: no cast), and from leaving the button to lifting must be longer than one too (else a finger
    seen on the button is next seen gone: a tap)."""
    gap, look = 0.031, 0.0045
    aim, glass = a_caster(True)
    aim.fling("3", -90.0, CALIB)
    waits = [s[3] for s in glass.gestures[0]]
    assert waits[0] == 0.0 and waits[1] >= gap + look - 1e-9
    assert sum(waits[2:]) >= gap + look - 1e-9
    assert sum(waits) <= 0.075  # and no longer than that asks for: every cast waits this long


def test_a_tap_is_held_longer_than_the_drivers_longest_gap_too():
    aim, glass = a_caster(True)
    aim.tap("3", CALIB)
    assert glass.gestures[0][-1][3] >= 0.031 + 0.0045


def test_the_drivers_own_path_says_whether_it_looks_away():
    assert F.steady("driver quick\ndriver asked\n") and F.steady("Viewport INTERNAL: x\ndriver asked\n")  # the quick stand-in, or no driver at all
    assert not F.steady("driver slow\ndriver asked\n") and not F.steady("driver quick\ndriver slow\ndriver asked\n")
    assert not F.steady("") and not F.steady("driver quick\n")  # no answer, or half of one: not known is no


def test_the_asking_reads_the_rotation_and_the_drivers_way_together(monkeypatch):
    line = "Viewport INTERNAL: displayId=0, orientation=3, deviceSize=[2800, 1752], isActive=true"
    said = {"out": f"{line}\ndriver quick\ndriver asked\n"}

    class Done:
        returncode = 0

        @property
        def stdout(self):
            if said["out"] is None:
                raise OSError("no tablet")
            return said["out"]

    monkeypatch.setattr(F.subprocess, "run", lambda *a, **k: Done())
    f = F.Finger("nobody")
    f.ask()
    assert f.rotation == 3 and f.steady
    said["out"] = f"{line}\ndriver slow\ndriver asked\n"  # the driver was started some other way since
    f.ask()
    assert f.rotation == 3 and not f.steady
    said["out"] = None
    f.steady = True
    f.ask()
    assert f.rotation is None and not f.steady


# -- which node the touchscreen is: the numbers change with every start of the tablet ------------------------

LANDSCAPE = "Viewport INTERNAL: displayId=0, orientation=3, deviceSize=[2800, 1752], isActive=true"


def test_the_touchscreen_is_found_by_its_name(tmp_path):
    """The nodes of 2026-12-22 after the restart: what had been the touchscreen's was the grip sensor's."""
    for n, name in {0: "gpio-keys", 6: "grip_sensor", 10: "sec_touchscreen", 11: "sec_touchpad", 14: "Flydigi Wasp2"}.items():
        (tmp_path / f"event{n}" / "device").mkdir(parents=True)
        (tmp_path / f"event{n}" / "device" / "name").write_text(name + "\n")
    ask = F.PANEL.replace("/sys/class/input", str(tmp_path))
    assert ask != F.PANEL
    said = subprocess.run(["sh", "-c", ask], capture_output=True, text=True).stdout
    assert F.panel(LANDSCAPE + "\n" + said + "driver asked\n") == "/dev/input/event10"
    assert F.panel("panel /dev/input/event6\r\ndriver asked\r\n") == "/dev/input/event6"
    assert F.panel(LANDSCAPE + "\ndriver asked\n") is None


def a_tablet(monkeypatch, **said):
    """An adb whose tablet answers what `said["out"]` holds, and a finger that notes which node each writer got."""
    monkeypatch.setattr(F.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=said["out"]))
    f, nodes = F.Finger("nobody", every=1e9), []

    def start():
        nodes.append(f.node)
        return Proc()

    f._start_player = start
    return f, nodes, said


def test_after_a_restart_of_the_tablet_the_writer_gets_the_new_node(monkeypatch):
    f, nodes, said = a_tablet(monkeypatch, out=f"{LANDSCAPE}\npanel /dev/input/event6\ndriver asked\n")
    f.warm()
    assert nodes == ["/dev/input/event6"] and f.play(CAST) is True
    f.proc.gone = True  # the tablet went down, and the writer with it
    monkeypatch.setattr(F.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=f"{LANDSCAPE}\npanel /dev/input/event10\ndriver asked\n"))
    f._warmed = 0.0
    f.keep()
    settled(f)
    assert nodes == ["/dev/input/event6", "/dev/input/event10"] and f.play(CAST) is True


def test_a_writer_on_a_node_that_is_not_the_panel_any_more_is_stopped(monkeypatch):
    f, nodes, _ = a_tablet(monkeypatch, out=f"{LANDSCAPE}\npanel /dev/input/event10\ndriver asked\n")
    f.node, f.rotation, f.asked, f.proc, f.player = "/dev/input/event6", 3, 1.0, Proc(), True
    old = f.proc
    f.ask()  # the half-minute's asking
    assert old.gone and not f.alive() and f.play(CAST) is False
    settled(f)
    assert nodes == ["/dev/input/event10"] and f.play(CAST) is True


def test_a_tablet_without_a_touchscreen_of_that_name_is_not_written_to(monkeypatch):
    f, nodes, _ = a_tablet(monkeypatch, out=f"{LANDSCAPE}\ndriver asked\n")
    f.warm()
    assert f.rotation == 3 and nodes == [] and not f.alive()
    assert f.play(CAST) is False and f.touch(F.DOWN, 2333, 1128) is False


class Steady(Glass):
    def steady(self) -> bool:
        return True


def test_with_a_driver_that_does_not_look_away_the_rests_are_short_but_two_looks_long():
    aim, _ = a_caster(True)
    glass = Steady(True)
    aim.open = lambda: glass
    aim.fling("3", -90.0, CALIB)
    aim.tap("3", CALIB)
    cast, tap = ([s[3] for s in g] for g in glass.gestures)
    look, stand_in = 0.0045, 0.0044  # the driver's timer; the longest its stand-in took to answer, of 42
    assert cast[1] >= look + stand_in and sum(cast[2:]) >= look + stand_in and tap[-1] >= look + stand_in
    assert sum(cast) <= 0.030 and tap[-1] <= 0.016


def test_touch_by_touch_the_rests_stay_long_whatever_the_driver_does():
    aim, _ = a_caster(False)
    glass = Steady(False)
    aim.open = lambda: glass
    t0 = time.monotonic()
    aim.fling("3", -90.0, CALIB)
    assert time.monotonic() - t0 >= 0.036 + 0.028 and [t[0] for t in glass.touches] == [SC.DOWN, SC.MOVE, SC.MOVE, SC.UP]
    t0 = time.monotonic()
    aim.tap("3", CALIB)
    assert time.monotonic() - t0 >= 0.04


def test_the_hand_is_steady_only_with_the_player_on_the_tablet():
    h = a_hand(takes=True)
    h.finger = F.Finger("nobody")
    assert not h.steady()
    h.finger.steady = True
    assert not h.steady()  # a plain writer: each frame crosses the Wi-Fi alone
    h.finger.player = True
    assert h.steady()
    h.finger.steady = False  # a driver that looks away once a second
    assert not h.steady()
    h.finger.sees = True  # and a player that ends no rest before it has looked
    assert h.steady()
    h.finger.sees = False  # it has lost sight of it
    assert not h.steady()
    h.finger.sees, h.finger.player = True, False
    assert not h.steady()
    h.finger = None
    assert not h.steady()


# -- a driver that has the panel lets it go only when something is written ----------------------------------


def test_a_frame_that_is_no_touch_puts_no_finger_down_and_names_our_slot_last():
    ev = events(F.no_touch(F.SLOT))
    assert ev[-1] == (F.EV_SYN, F.SYN_REPORT, 0)
    assert {c for k, c, _ in ev if k == F.EV_ABS} == {F.ABS_MT_SLOT, F.ABS_MT_TOUCH_MINOR}  # no id, no place
    assert not [1 for k, _, _ in ev if k == F.EV_KEY]
    assert [v for _, c, v in ev if c == F.ABS_MT_SLOT] == [F.SLOT - 1, F.SLOT]
    # the kernel passes on only a change: of two sizes one is always another than what the slot holds
    sizes = [v for _, c, v in ev if c == F.ABS_MT_TOUCH_MINOR]
    assert len(sizes) == 4 and sizes[0] != sizes[1] and sizes[2] != sizes[3]


def test_the_panel_is_nudged_when_nothing_was_written_for_a_while():
    f = a_player()
    assert f.nudge(after=3.0) and f.nudges == 1  # nothing was ever written
    assert not f.nudge(after=3.0)  # the nudge itself was, just now
    assert f.nudge()  # a press has come in: at once
    assert f.play(CAST) and not f.nudge(after=3.0)  # a cast woke whoever has the panel
    assert [len(unpack(d)) for d in f.proc.stdin.wrote] == [1, 1, 4]


def test_the_panel_is_not_nudged_under_a_finger_of_ours_nor_upright_nor_without_a_writer():
    f = a_player()
    assert f.touch(F.DOWN, 2333, 1128) and not f.nudge()
    assert f.touch(F.UP, 2333, 1128) and f.nudge()
    assert not a_player(rotation=0).nudge() and not a_player(rotation=None).nudge()
    lost = a_player()
    lost.proc = None
    assert not lost.nudge()
    busy = a_player()
    with busy.lock:  # a gesture is being written: not waited for
        assert not busy.nudge()


# -- which driver the player waits for ----------------------------------------------------------------------


def test_the_drivers_are_known_by_their_numbers():
    assert F.drivers("driver slow 6316\r\ndriver quick 70000\ndriver asked\n") == (6316, 70000)
    assert F.drivers("driver asked\n") == () and F.drivers("driver slow\ndriver asked\n") == ()
    assert not F.steady("driver slow 6316\ndriver asked\n") and F.steady("driver quick 6316\ndriver asked\n")


def test_the_player_in_use_was_built_from_the_source_that_is_tested():
    """`tests/test_player.py` runs the source, the tablet runs the jar."""
    with zipfile.ZipFile(F.PLAYER) as jar:
        built = jar.read("source.sha256").decode().strip()
    source = Path(__file__).parents[1] / "tools/finger_player/hok/Finger.java"
    assert built == hashlib.sha256(source.read_bytes()).hexdigest(), "run tools/finger_player/build.sh"


def test_the_player_is_told_of_the_driver_before_the_gesture_and_only_when_it_is_news(monkeypatch):
    f, _, said = a_tablet(monkeypatch, out=f"{LANDSCAPE}\npanel /dev/input/event10\ndriver slow 6316\ndriver asked\n")
    f.warm()
    f.player = True
    n = len(f.proc.stdin.wrote)
    f.told = ()
    assert f.play(CAST) and f.play(CAST)
    first, *rest = f.proc.stdin.wrote[n:]
    assert first == F.watch((6316,)) and [len(unpack(d)) for d in rest] == [4, 4]
    f.drivers = (7000,)  # the watchdog started another one, and the half-minute's asking found it
    assert f.nudge() and f.proc.stdin.wrote[n + 3] == F.watch((7000,))  # told off a press's way
    assert f.play(CAST) and len(f.proc.stdin.wrote) == n + 6
    f.drivers = ()
    assert f.play(CAST) and f.proc.stdin.wrote[-2] == F.watch(())


def test_a_driver_that_starts_after_the_writer_is_known_before_the_first_press(monkeypatch):
    """The tablet has just been started: the writer is there first, and nobody has pressed anything yet."""
    asked: list = []

    def looks_in(f: F.Finger) -> None:  # whoever looks at the camp does this every three seconds
        f.wrote_at = 0.0
        f.nudge(F.NUDGE_S)
        until = time.monotonic() + 2.0
        while f._asking and time.monotonic() < until:
            time.sleep(0.005)

    f, _, _ = a_tablet(monkeypatch, out=f"{LANDSCAPE}\npanel /dev/input/event6\ndriver asked\n")
    f.every = 30.0
    f.warm()
    f.player = True
    assert f.drivers == () and f.steady  # no driver: Android reads the panel itself, the short rests are safe
    monkeypatch.setattr(F.subprocess, "run", lambda *a, **k: asked.append(a) or SimpleNamespace(returncode=0, stdout=f"{LANDSCAPE}\npanel /dev/input/event6\ndriver slow 5999\ndriver asked\n"))
    looks_in(f)
    assert asked == []  # asked a moment ago: not again yet
    f.asked -= 31.0
    looks_in(f)
    assert len(asked) == 1 and f.drivers == (5999,) and not f.steady
    looks_in(f)
    assert F.watch((5999,)) in f.proc.stdin.wrote  # told, off a press's way
    f.asked -= 31.0
    looks_in(f)
    assert len(asked) == 1  # it is known, and the player says when it ends: a dump is not free on a tablet that runs a game


def test_a_plain_writer_is_told_nothing_for_it_would_write_it_to_the_panel():
    f = a_finger()
    f.drivers = (6316,)
    assert f.touch(F.DOWN, 2333, 1128) and f.touch(F.UP, 2333, 1128) and f.nudge()
    assert all(len(d) % 24 == 0 for d in f.proc.stdin.wrote)


def test_a_player_that_cannot_see_the_driver_look_is_told_again_half_a_minute_later(monkeypatch):
    f = a_finger()
    f.player, f.drivers, f.told, f.sees = True, (6316,), (), None
    f._tell()
    assert f.proc.stdin.wrote == [F.watch((6316,))]
    f._tell()  # it has not answered yet
    f._hear(iter([b"blind\n"]))
    f._tell()
    assert f.sees is False and len(f.proc.stdin.wrote) == 1
    f._told_at -= F.TELL_AGAIN_S + 1
    f._tell()  # it had only just started, perhaps
    f._hear(iter([b"sees\n"]))
    f._told_at -= F.TELL_AGAIN_S + 1
    f._tell()
    assert f.sees is True and len(f.proc.stdin.wrote) == 2


def test_what_the_player_says_of_late_gestures_is_kept():
    f = a_player()
    f._hear(iter([b"late 11250\n", b"something else\n", b"\n", b"late x\n", b"late 900\r\n"]))
    assert [ms for _, ms in f.late] == [11.25, 0.9]


def test_a_gesture_that_was_held_longer_ended_later():
    f = a_player()
    assert f.held(100.0) == 0.0
    f.late = [(100.045, 30.0), (100.29, 20.0)]  # one that was to lift at 100.0 did so 30 ms late, said 15 ms after; the next was to at 100.25
    assert f.held(100.0) == 0.030 and f.held(100.25) == 0.020
    assert f.held(100.02) == 0.030  # the server woke up a little after the planned end
    assert f.held(99.0) == 0.0 and f.held(100.6) == 0.0


def test_the_next_skill_is_timed_from_the_real_lift_of_the_one_before():
    """After the ult the game takes a sword skill 0.30 s after the finger lifted and not at 0.24."""
    aim, _ = a_caster(True)
    f = a_player()
    aim.screen = SimpleNamespace(finger=f)
    aim.pressed("ult")
    before = aim.since()["ult"]
    f.late.append((aim._cast_at["ult"] + 0.045, 30.0))
    assert 0.025 < before - aim.since()["ult"] <= 0.030
    aim.screen = None
    assert aim.since()["ult"] >= before
