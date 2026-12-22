"""One auto-aimed cast: the aim loop behind the tablet's floating button.

    curl http://127.0.0.1:8791/cast           # what one press of the floating button does

What one press does, in order:

- Reads the minimap off the device's screen (`hok.live.screen`, a picture at a time, about 10 ms), which gives
  the player's own place and every enemy hero's place, in map units (0..1 across the map). No hero is picked
  from the main view: the roles the coach already knows (`hok.heroes`) rank them.
- Picks the target: the most valuable enemy hero inside the skill's reach -- 射手 (ADC) first, then 法师 (mid),
  刺客 (jungle), 战士 (clash), 坦克/辅助 (roam) -- nearest first within one rank. A high-value enemy out of reach
  does not hold the shot: the best one in reach is taken.
- Picks the skill: 技能三 (the upper 伤害 button, the longer of the two) when the target is inside its reach,
  else 技能二 (the lower one) when the target is inside its shorter reach; else nothing is cast.
- Turns the bearing into a direction on the glass (the camera's map -> screen matrix, measured on this device
  from the dummy heroes' health bars) and makes the gesture with adb's touch input: press on that skill
  button, drag out `DRAG_PX` along the bearing, hold, release. The drag is short on purpose: a longer one
  lands in the game's cancel zone and releases nothing, and for 干将莫邪 the two sword skills are aimed by
  direction only -- how far the finger travels does not set how far the swords go.

A skill that is on cooldown casts nothing: the button's look is read from the same picture (`ready`).

Not done yet (known gaps, in the order they matter):

- The reach of each skill (`CALIB[hero]["reach"]`) is a placeholder until it is measured on the training camp.
- No leading: the shot aims where the enemy stands now. From press to release is about 0.4 s.
- Only 干将莫邪 has a calibration; another hero needs its camera matrix measured first.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
import json
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .. import heroes
from ..paths import DATA
from . import finger as FI
from . import rotation as RO
from . import screen as SC
from . import sight as SI
from . import wave as WV

ON_DEVICE = "/data/local/tmp"  # noqa: F841  (kept for readers of the screen module's docstring)
DRAG_PX = 120  # how far the finger travels: enough to be a drag, short of the game's cancel zone
DRAG_S = 0.12  # how long the finger takes to travel: a flick was read as a tap, so the drag is given a real path
# The geometry aim's drag (`fling`). Measured on the tablet (2026-12-21, training camp): the game read the
# direction of every drag down to press 5 ms + 2 moves 5 ms apart + no rest (4 of 4, as it did a drag that kept
# the finger down for 0.32 s).
# The cast's drag: 72 ms from the finger going down to its lifting, of which it rests 36 ms on the button
# and 32 ms at the end of the drag. Those two rests are what must be long. With the player's controller
# connected, Flydigi's driver looks at the panel every 4.5 ms and passes on what it sees at that moment
# (`finger.PLAYER`) -- and now and then it does not look for 20 to 30 ms. What it then finds is all the game
# gets: a finger first seen after it left the button is a touch that began beside the button (no cast at
# all), and one seen on the button and next seen gone is a tap (the game aims by itself). Measured from
# the tablet's own log of what the driver injected, 2026-12-21, with rests of 14 and 18 ms: of 146 casts
# that followed the player's own tap, 10 were first seen 16 to 31 ms after they began, their finger already
# at the drag's end; of 143 casts of the bench with nobody at the tablet, one such and one tap (the swords
# went to the other enemy: the miss of 20:00:15). So each rest outlasts the longest of those gaps by one
# look. The way between needs no time: the game reads a drag of a single move (7 casts of 7, down to 20 ms
# in all, without the driver in between).
FLING_PRESS_S = 0.036  # the finger rests on the button before it travels
FLING_HOLD_S = 0.028  # and rests at the end of the drag before it lifts (after the last move's own 4 ms)
FLING_STEPS, FLING_STEP_S = 2, 0.004  # the drag is walked in this many moves, this far apart
TAP_HOLD_S = 0.04  # a tap is held longer than that gap too
# Those gaps have one cause, found on 2026-12-22 (`finger.DRIVER`), and it can be taken away. When it is, and the
# gesture is timed on the tablet, the rests need only outlast two looks and a stand-in's few ms: 28 ms in all. And
# they may be that short when the player on the tablet sees the driver look (`Finger.sees`), for it ends none before.
QUICK_PRESS_S, QUICK_HOLD_S, QUICK_TAP_S = 0.012, 0.008, 0.014
PRESS_S = 0.05  # the older aims' press: the finger rests on the button before it travels
HOLD_S = 0.05  # the finger rests at the far end before it lifts, as a player's does when aiming
TAP_S = 0.02  # a tap handed back to the game: down, then up
DRAG_DEV = 460.0  # the longest drag worth making, device px (a longer one enters the game's cancel zone)
# Where the swords converge, measured on the tablet in map units: skill 3 lands where the drag puts it,
# skill 2 lands at a fixed reach. The swords hurt only AT the convergence, so aiming is choosing the skill and
# the drag that puts that point on the enemy. (measured: skill 3 right 150 px -> 0.075, 300 -> 0.107,
# 460 -> 0.129 map units; down 300 -> 0.115, 460 -> 0.143; up capped at 0.103. skill 2: 0.088-0.092 both ways)
LAND_LAW = {"2": {"fixed": 0.090}, "3": {"min": 0.048, "per_drag": 0.000176, "max": 0.129}}
# 干将莫邪's two sword skills land at a FIXED reach in the drag's direction -- the drag's length does not move the
# landing point (measured: drags of 200..1000 px all put the landing cross at the same place). So a cast is aimed
# by direction alone, and the reach is what decides whether an enemy is in it.: one `input swipe`, so the tablet starts one helper, not eight
MIN_GAP_S = 0.0  # no gap of its own: the app debounces, and a cast already takes a quarter of a second
_LOG_LOCK = threading.Lock()  # the settle threads of two casts overlapping would lose an entry (read-modify-write)
AIM_LOG = "aim_log"  # per hero, in data/aim/: every cast and whether it hit -- what the aim learns from
HIT_SHRINK = 6  # device px a health bar has to be shorter, 0.5 s after the cast, to count as a hit
HIT_WAIT_S = 0.8  # how long after the release the bars are looked at: the swords need about that long to land
SERVO = False  # whether the marker reading turns the finger (it stalled: the reading barely follows the finger)
RETRIES = 0  # a missed cast is not fired again by itself: twelve blind re-fires on a miss that was misread as one buried the aim
# degrees off the press's own angle, in turn: its own again late (the 0s), after the wide swings
RETRY_NUDGES = (4.0, -4.0, 8.0, -8.0, 12.0, -12.0, 16.0, -16.0, 0.0, 4.0, -4.0, 0.0)
AIM_LEFT_OF_BAR = 0.0  # live-frame px left of a bar's centre: a hero's model is drawn a little left of its own
#                          bar (its arm and weapon push the bounding box right), so the trunk sits left of centre
AIM_BELOW_BAR = 40.0  # live-frame px below an enemy's health bar to aim at: his body, not his feet
DRAG_K = 1.2  # drag length = DRAG_K x the target's distance (device px): the tablet sweep's best value
FAR = False  # testing: take the farthest enemy in view instead of the nearest (a sweep flips it)
LEARN = False  # the cast log does not refit the aim: it was fitting to hits the bar reader had missed, and walked the bias to -24 deg
SWORD_HALF_DEG = 8.0  # how far off a direction may be and still hit (a guess: a sword's own width)
# A press uses the watcher's look at the newest picture, or at the one before it when the newest is still being
# read -- it does not wait for that reading. The device sends 30 pictures a second but over Wi-Fi they come in
# fits and starts: one press in six found the picture before more than 45 ms older than the newest and waited
# 5-24 ms for the reading (80 dry presses, 2026-12-21). The player asked for the press not to wait for the
# scene to be confirmed; so a look up to two and a half pictures old is taken as it is. Older than that, the
# watcher is asleep or behind, and the press waits for it or reads the picture itself.
GLANCE_MAX_S = 0.085
GLANCE_IDLE_S = 12.0  # the watcher rests when nobody has asked for this long (no press, no button asking for its colour)
ME_KEPT_S = 1.0  # the player's own bar, covered for a moment, is taken to be where it was last seen, for this long
TRACK_HZ = 12  # how often the tracker reads the minimap: cheap (about 15 ms a look), and it keeps a velocity fresh
TRACK_S = 0.7  # the window a velocity is fitted over: shorter is noise, longer is a turn the enemy has already made
V_MIN = 0.012  # map units a second: below this an enemy is taken as standing still (jitter is not a walk)
V_MAX = 0.09  # map units a second: faster than any hero walks, so the fit is noise
LEAD_GAIN = 0.0  # the sweeps said: any lead made it worse (the dummies jitter)
FLIGHT_DEV_PX_PER_S = 830.0  # the swords' flight: about 0.35 s across the whole reach (a guess until it is measured)

# What a hero is worth killing first, from the coaches' own hero table: the lane he is played on, and his class.
# (The value the player asked for: ADC and mid first, the squishy ones, then the jungler.)
LANE_WORTH = {"farm": 0, "mid": 1, "jungle": 2, "clash": 3, "roam": 4}
CLASS_WORTH = {"射手": 0, "法师": 1, "刺客": 2, "战士": 3, "坦克": 4, "辅助": 4}
UNKNOWN_WORTH = 5

# Per hero: how to aim and where the buttons are. `matrix` takes a map-unit bearing to screen px of the live
# picture (1920x1200); `buttons` are in device px (2800x1752); `reach` is in map units.
PRESETS = DATA / "aim"  # one preset a hero: its calibration and its floating buttons (like the pad configs of a controller)
BENCH = DATA / "live" / "aim_bench"  # the pictures a bench shot keeps (local only, like every picture of the screen)
STICK = (432.0, 1394.0)  # the movement stick's centre on the tablet, device px
CANCEL = (2537.0, 511.0)  # the cross the game shows while a skill is held: lifting the finger there casts nothing
CAMP_REF = DATA / "live" / "camp_ref.png"  # the training camp's wrench button, cut from this tablet's own screen (local only)
PANEL_REF = DATA / "live" / "camp_panel_ref.png"  # the top left of the same screen with the camp's panel open (local only)
TURN = 1  # which sword an arc shot sends through the enemy: +1 the purple one (finger turned clockwise off him), -1 the red one
LEARN_S = 0.25  # after the release the swords have not left the hero for this long: the enemy is still unmarked
WATCH_S = 2.6  # how long after a cast the enemy is watched for the swords' mark (they take up to 1.4 s to arrive)
FINGER_IDLE_S = 4.0  # a bench finger left down this long with no word from the script is taken off the glass


def default_preset(hero: str) -> dict:
    """What a preset file holds, in JSON: every number the aim needs, and the floating buttons to draw."""
    c = DEFAULT_CALIB[hero]
    out: dict = {"preset": c.get("preset", hero), "hero": hero}
    for k in ("matrix", "frame", "device", "buttons", "anchor", "feet", "reach_px", "ground", "drag", "vbuttons", "learned", "score", "n"):
        if k not in c:
            continue
        v = c[k]
        if isinstance(v, np.ndarray):
            v = v.tolist()
        elif isinstance(v, dict):
            v = {kk: list(vv) if isinstance(vv, tuple) else vv for kk, vv in v.items()}
        elif isinstance(v, tuple):
            v = list(v)
        out[k] = v
    return out


def load_presets() -> dict[str, dict]:
    """Every preset file in DATA/aim: {hero: preset}, with the numbers as numpy arrays again."""
    out: dict[str, dict] = {}
    if not PRESETS.exists():
        return out
    for f in sorted(PRESETS.glob("*.json")):
        try:
            p = json_loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(p, dict) or not p.get("hero"):
            continue
        p["matrix"] = np.array(p["matrix"], float)
        p["buttons"] = {k: tuple(v) for k, v in p.get("buttons", {}).items()}
        p["reach_px"] = {k: tuple(v) for k, v in p.get("reach_px", {}).items()}
        out[p["hero"]] = p
    return out


def save_preset(hero: str, **changes) -> dict:
    """Write (or update) the preset of a hero: what a new hero or a measurement changes."""
    PRESETS.mkdir(parents=True, exist_ok=True)
    p = load_presets().get(hero) or (default_preset(hero) if hero in DEFAULT_CALIB else {"preset": hero, "hero": hero})
    p = dict(p)
    for k, v in changes.items():
        if isinstance(v, np.ndarray):
            v = v.tolist()
        p[k] = v
    out = {}
    for k, v in p.items():
        out[k] = v.tolist() if isinstance(v, np.ndarray) else v
    (PRESETS / f"{hero}.json").write_text(json_dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def json_loads(text: str):
    import json

    return json.loads(text)


def json_dumps(value, **kw) -> str:
    import json

    return json.dumps(value, **kw)


DEFAULT_CALIB: dict[str, dict] = {
    "干将莫邪": {
        "preset": "干将",  # what the tablet's window calls this preset
        # measured on the tablet (Galaxy Tab S8+) from the enemy dummies' health bars against the minimap,
        # at levels 4 to 15, where his camera is the zoomed-out one
        "matrix": np.array([[2942.0, -364.0], [-576.0, 2138.0]]),
        "frame": (1920, 1200),
        "device": (2800, 1752),
        # 技能三 (upper 伤害), 技能二 (lower 伤害), 大招 (强化: a tap, no aim), 技能一 (位移: a jump the way the finger is dragged)
        "buttons": {"3": (2333, 1128), "2": (2140, 1320), "ult": (2596, 1095), "1": (2081, 1558)},
        "anchor": (970.0, 553.0),  # the bottom-centre of the player's own health bar, live-frame px
        "feet": (970.0, 615.0),  # where the player's own sprite stands, live-frame px (a direction is taken from here)
        # how far each skill's landing point sits from the hero, live-frame px, read off the game's own landing
        # cross: skill 3 = 0.10 map units (294 x 217 px), skill 2 = about 0.075 (221 x 163 px). The camera
        # foreshortens the world 0.72 vertically, so a round reach on the map is an ellipse on the glass.
        "reach_px": {"3": (294.0, 217.0), "2": (221.0, 163.0)},
        # where the hero's own ground point is, device px from the health bar's bottom-centre (anchor)
        "ground": (-25.0, 90.0),
        "drag": (60, 480),  # the shortest and longest drag worth making (a longer one enters the game's cancel zone)
        # The basic attack: the big button ("hero": it takes heroes first) and the small one beside it with the helmet
        # ("wave": minions and monsters only), and how near somebody has to stand to be hit from where the hero is.
        # Measured 2026-12-21: at 0.244 it lands; tapped at 0.43 the hero walks up to 0.244 by himself, which is not
        # wanted near an enemy, so it is not tapped beyond "reach"; the big monsters' bodies are hit from 0.34 ("big").
        # Every skill reaches him there too: the attack fills the time in which none can be cast (`rotation`).
        "attack": {"hero": (2552, 1526), "wave": (2304, 1606), "reach": 0.26, "big": 0.34},
        # the floating buttons the tablet's window draws for this hero: device px, r the radius. Open: another hero
        # is one more CALIB entry with its own list (its skills, its button places, its camera), and the app draws
        # whatever is listed here -- it knows nothing about 干将莫邪 itself.
        # "Kill" (it was "放一枪") names no skill ("auto"): the cast picks the skill and the direction itself. "清兵" ("farm")
        # is the wave button: enemy minions only, the cast that passes through the most of them.
        "vbuttons": [
            # Where they start (the player drags them from there, `POST /api/aim/buttons`): Kill above the gap between
            # skill 3 and the ult, where the user asked for it (2026-12-21), as low as its window's corners clear
            # both buttons' rings; 清兵 above it, with room for the little lock between the two.
            {"skill": "auto", "label": "Kill", "x": 2464.0, "y": 900.0, "r": 82.0},
            {"skill": "farm", "label": "清兵", "x": 2464.0, "y": 640.0, "r": 82.0},
            # "反打" ("counter", `Aim.counter`: skill 1 jumps the way the stick is pulled, then what Kill does) had a button here
            # until the user asked for it to go (2026-12-21 evening); `/cast?skill=counter` still answers. To bring it back:
            # {"skill": "counter", "label": "反打", "x": 2450.0, "y": 810.0, "r": 82.0}
        ],
    },
}


def _calib() -> dict[str, dict]:
    """Every hero the aim knows: the built-in numbers, with the preset files of DATA/aim laid over them.

    A preset (like a controller's pad config) is one JSON a hero: its camera numbers, its skill buttons,
    its floating buttons. The first run writes the built-in ones out, so they can be seen and edited; a new
    hero is a new file there (or `save_preset` from a measuring script) and nothing else changes.
    """
    out = {hero: dict(c) for hero, c in DEFAULT_CALIB.items()}
    for hero, c in load_presets().items():
        out[hero] = {**out.get(hero, {}), **c}
    if not PRESETS.exists():
        try:
            save_preset("干将莫邪")
        except OSError:
            pass
    return out


CALIB: dict[str, dict] = _calib()
# How far beyond the swords' far end an enemy is still shot at, in reaches. The user's rule (2026-12-21,
# 20:12): 17 of his last 60 presses had been refused as "太远" with the enemy at 1.21 to 1.28 reaches (far
# end 1.20) -- a press means "he is about in reach", and an enemy walking in is hit. The finger goes straight
# at him with the long skill; a standing one is not reached, so such a cast is not judged as an aim.
STRETCH = 0.10
LONG = max(SI.PASS, key=lambda k: SI.PASS[k][-1][0])  # the skill whose swords fly farthest (干将莫邪's skill 3)


def stretched(x: float, y: float) -> tuple[float, float]:
    """A place a little beyond the long skill's far end (`STRETCH`), pulled in to that end: where the finger
    points for it. Any other place as it is. For the wave button, whose minions "are far but I can hit them
    with skill 3" (the user, 2026-12-21): a minion at 1.25 reaches is aimed at as one at 1.20."""
    far = SI.PASS[LONG][-1][0]
    d = float(np.hypot(x, y))
    return (x, y) if not far < d <= far + STRETCH else (x * (far - 1e-3) / d, y * (far - 1e-3) / d)
AWAY_DEG = 60.0  # the stick pulled within this of straight away from an enemy on top of the hero: the player is getting away from him (`Aim.getting_away`)
READY = PRESETS / "ready"  # the picture kept of each skill button when the skill can be cast: <hero>_<button>.png
WAVE_S = 1.4  # how long after a wave cast its minions are looked at again
MAP_SCALE = 10.07  # reaches from one side of the map to the other (`mainview.jungle.MAP_SCALE`, measured on the camp's towers)
# The basic attack's rhythm (measured 2026-12-21 on 安琪拉 and the 暗影暴君): the blow lands 0.55 to 0.6 s after the tap
# and the next one 0.9 s after it however fast the button is tapped; a skill pressed less than about 0.35 s after the
# tap calls the blow off, one pressed later does not, and a blow asked for right after a skill is not lost either.
SWING_S = RO.SWING_S
CAMP_SIDE = "blue"  # the player's own side in the training camp (136 of 136 pictures of its minimap, `minimap.layers.own_side`): the other side's minions are the enemy's
NEAR_WAVE = 1.55  # reaches: with an enemy minion this near, a step out of the swords' reach, a press does not wake a sleeping monster (the user, 2026-12-22: "兵线应该比野怪优先级高")
BEASTS_S = 0.4  # the buttons' colour asks for the jungle's monsters no more often than this (their detector takes about 10 ms)
PAD_EDGE = 8.0  # device px a floating button's painted edge reaches past its radius (the app's stroke, gold the widest)
WAVE_LOG = DATA / "live" / "aim_bench" / "wave.jsonl"  # what each wave cast did (local)
WAVE_UNSEEN = DATA / "live" / "aim_bench" / "farm_none"  # pictures of wave presses that found no minion
KILL_UNSEEN = DATA / "live" / "aim_bench" / "kill_none"  # and of presses for an enemy that found nobody
CAMP_MIN = 0.70  # how well the training camp's wrench must match (the camp gives 0.95, a match under 0.47)


# The camp's panel (levels, cooldowns, waves, puppets) covers the wrench button that opened it. Its three
# headings 己方英雄, 敌方英雄 and 通用 stand at fixed places, px of a 1920 px wide picture; every one must match.
PANEL_HEADS = ((640, 5, 768, 46), (640, 142, 770, 184), (664, 277, 746, 319))
PANEL_MIN = 0.60  # scored 2026-12-21: 29 pictures with the panel open gave 0.888 and more, 6099 pictures of matches 0.319 and less


def _wrench(bgr: np.ndarray) -> np.ndarray:
    """Where a picture is the vivid blue of the training camp's wrench button, as 0/1."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((h >= 98) & (h <= 114) & (s >= 150) & (v >= 180)).astype(np.float32)


@dataclass
class Cast:
    """What one press did, or why it did nothing."""

    ok: bool = False
    why: str = ""  # why nothing was cast (player-facing, Chinese)
    hero: str = ""  # the player's hero
    anchor: list[float] = field(default_factory=list)  # the player's place on the live picture, px
    target: str = ""  # the enemy hero cast at
    skill: str = ""  # "2" or "3"
    distance: float = 0.0  # map units from the player to the target, or the span in px for a touch cast
    bearing: float = 0.0  # degrees on the device's screen, 0 = right, 90 = down
    targets: list[dict] = field(default_factory=list)  # every enemy seen, worth, distance


def worth(hero: str) -> int:
    """How valuable a kill on this hero is, 0 first: from his classes and lanes in the heroes' own table."""
    best = UNKNOWN_WORTH
    for lane in heroes.lanes(hero):
        best = min(best, LANE_WORTH.get(lane, UNKNOWN_WORTH))
    for cls in heroes.classes(hero):
        best = min(best, CLASS_WORTH.get(cls, UNKNOWN_WORTH))
    return best


class Hand(SC.Screen):
    """The screen, with its touches sent as a finger of the tablet's own touchscreen whenever that can be done.

    A touch down the control channel is another input device to Android, and Android 14 gives a window to one
    device at a time: it cancelled the player's thumb on the movement stick at every cast (`finger`). A
    gesture goes one way from its DOWN to its UP; the control channel is the way when the finger cannot be
    written (no answer about the screen's rotation, the writer would not start).
    """

    def __init__(self, serial: str, **kw) -> None:
        super().__init__(serial, **kw)
        self.finger: FI.Finger | None = FI.Finger(serial)
        self._by_finger = False
        self.by = {"finger": 0, "control": 0}  # gestures begun each way
        threading.Thread(target=self.finger.warm, daemon=True).start()  # the first press must not wait for it

    def touch(self, action: int, x: float, y: float, pressure: int = 0xFFFF) -> None:
        f = self.finger
        if f is not None and (action == SC.DOWN or self._by_finger):
            w, h = self.size or (SC.MAX_SIZE, int(SC.MAX_SIZE * 1200 / 1920))
            self._by_finger = f.touch(action, x * f.device[0] / w, y * f.device[1] / h)
            if self._by_finger:
                self.sent += 1
                if action == SC.DOWN:
                    self.by["finger"] += 1
                elif action == SC.UP:
                    self._by_finger = False
                return
        if action == SC.DOWN:
            self.by["control"] += 1
        super().touch(action, x, y, pressure)

    def gesture(self, steps: list[tuple[int, float, float, float]]) -> bool:
        """A whole gesture -- (action, x, y, seconds after the step before), picture px, DOWN first and UP
        last -- handed to the tablet in one piece, which keeps its timing itself (`finger.Finger.play`).
        False: not sent at all; the caller sends it touch by touch."""
        f = self.finger
        if f is None or self._by_finger:
            return False
        w, h = self.size or (SC.MAX_SIZE, int(SC.MAX_SIZE * 1200 / 1920))
        if not f.play([(action, x * f.device[0] / w, y * f.device[1] / h, wait) for action, x, y, wait in steps]):
            return False
        self.sent += len(steps)
        self.by["finger"] += 1
        self.by["whole"] = self.by.get("whole", 0) + 1
        return True

    def steady(self) -> bool:
        """Whether a gesture's rests may be short: it is timed on the tablet itself (`finger.PLAYER`), and whoever
        reads the panel looks at it without long breaks (`finger.steady`), or no rest ends before it was seen to
        look (`Finger.sees`)."""
        f = self.finger
        return f is not None and f.player and (f.steady or f.sees is True)

    def keep(self) -> None:
        """The finger's writer, started again if it is gone (`finger.Finger.keep`); costs nothing when it is there."""
        if self.finger is not None:
            self.finger.keep()

    def nudge(self, after: float = 0.0) -> None:
        """A press has come in and its touch will follow: a driver that has the panel and no more use for it is
        made to let go now, not by that touch (`finger.Finger.nudge`)."""
        if self.finger is not None:
            self.finger.nudge(after)

    def stop(self) -> None:
        if self.finger is not None:
            self.finger.close()
        super().stop()


def adb(*args: str, serial: str | None = None, timeout: float = 10.0) -> str:
    """One adb call; its output (the touch commands print nothing)."""
    r = subprocess.run(["adb", *(("-s", serial) if serial else ()), *args], capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise SC.ScreenError("adb", f"adb {args[0]} 失败：{(r.stderr or r.stdout).strip()[:200]}")
    return r.stdout


def _log_path(hero: str) -> Path:
    d = PRESETS / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{hero}.json"


def fit_aim(samples: list[dict], calib: dict) -> dict:
    """Read the cast log back and work out what the aim is getting wrong.

    Every cast says: the target was this far and this way from the hero, the finger went this way, and the
    swords did (or did not) hurt him. A sword hits if the direction it went was within about SWORD_HALF_DEG
    of the true bearing to the target. So the ground point the aim assumes (and a small constant bias) are
    searched over a small grid: the pair that explains the most hits is the one kept. Binary feedback, counted.
    """
    if len(samples) < 5:
        return {}
    # a log that only ever shot one way cannot tell a wrong ground point from a wrong bias: wait for a spread
    angles = np.sort(np.array([s["dir"] for s in samples], float) % 360.0)
    gaps = np.diff(np.r_[angles, angles[0] + 360.0])
    spread = 360.0 - float(gaps.max())
    if spread < 90.0:
        return {"need_spread": round(spread, 0), "n": len(samples)}
    gx0, gy0 = calib.get("ground", (0.0, 0.0))
    pts = np.array([(s["dx"], s["dy"], s["dir"], 1.0 if s["hit"] else 0.0) for s in samples], float)
    dx, dy, used, hit = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3] > 0.5
    # the search is around what was measured by hand (never around the last answer: a fit that searched its own
    # neighbourhood walked the bias round and round until the aim was pointing at nothing)
    best = None
    for bx in np.arange(gx0 - 120.0, gx0 + 121.0, 10.0):
        for by in np.arange(gy0 - 120.0, gy0 + 121.0, 10.0):
            true = np.degrees(np.arctan2(dy - by, dx - bx))
            for bias in np.arange(-30.0, 30.5, 2.0):
                err = np.abs((used - bias - true + 180.0) % 360.0 - 180.0)
                score = float(np.where(hit, err <= SWORD_HALF_DEG, err > SWORD_HALF_DEG).mean())
                score -= 0.0015 * (abs(bx - gx0) + abs(by - gy0) + abs(bias))  # stay near the measured values
                if best is None or score > best[0]:
                    best = (score, bx, by, bias)
    score, bx, by, bias = best
    return {"learned": {"ground": [round(float(bx), 1), round(float(by), 1)], "bias": round(float(bias), 1)}, "score": round(score, 3), "n": int(len(pts))}


def _bars(frame: np.ndarray) -> list[tuple[float, float, float]]:
    """The enemy health bars in the main view: (centre x, centre y, how much of it is red), live-frame px."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 150, 150), (8, 255, 255)) | cv2.inRange(hsv, (172, 150, 150), (180, 255, 255))
    m[:250, :] = 0
    m[900:, :] = 0
    rows = (m > 0).sum(1)
    out = []
    y = 0
    while y < len(rows):
        if rows[y] > 40:
            y2 = y
            while y2 < len(rows) and rows[y2] > 40:
                y2 += 1
            cols = np.where(m[y:y2].any(0))[0]
            # two enemies at the same height put their bars on the same rows: split each row band into runs,
            # or the pair reads as one bar a thousand pixels wide and the middle of it is nothing
            for run in np.split(cols, np.where(np.diff(cols) > 8)[0] + 1):
                w = float(run.max() - run.min())
                if w > 130:  # a hero's bar is about 225 px wide, a minion's about 115: 130 tells them apart
                    # (a drained hero bar is shorter, but a minion bar in the list made every cast miss)
                    out.append((float((run.min() + run.max()) / 2), float((y + y2) / 2), w))
            y = y2
        else:
            y += 1
    return out


class Aim:
    """The device being watched for aiming, and the one picture a press is aimed from."""

    def __init__(self, serial: str, readers=None) -> None:
        from ..minimap.reader import MinimapReader

        self.serial = serial
        self.screen: SC.Screen | None = None
        self.profile = None
        self.reader = readers or MinimapReader()
        self.lock = threading.Lock()
        self.last = (0.0, 0.0)  # (when, what) of the last press: a double tap casts once
        self.known: tuple[str, tuple[float, float], list] | None = None  # the last minimap read: hero, place, enemies
        self.names: deque[str] = deque(maxlen=7)  # the player's hero as the last pictures named him: a majority, not one look
        self.hero = ""  # the name the majority gives
        self.me: tuple[float, float] | None = None  # the player's place on the minimap, map units
        self.tracks: list[dict] = []  # every enemy seen lately: {"hero", "hist": deque[(t, x, y)]}, for the lead
        self.monsters: list[tuple[str, float, float]] = []  # jungle beasts the minimap shows right now ("怪:...", x, y)
        self.pending: dict | None = None  # the cast whose outcome has not been looked at yet
        self.retry_left: int = 0  # a miss is fired again on its own, with the angle nudged (RETRIES per press)
        self.retry_skill: str | None = None
        self.retry_base_bias: float | None = None  # the bias a press started with, so nudges do not accumulate
        self._bars_before: list = []  # the enemy health bars just before it
        self.watching = False
        self._watch: threading.Thread | None = None
        self._det_lock = threading.Lock()  # the detector answers one picture at a time
        self._glance: tuple | None = None  # the watcher's last look: (when its picture arrived, the picture, its view)
        self._pictured: tuple | None = None  # the picture a press or a status took last: (when it arrived, the picture)
        self._asked_at = 0.0  # when a view was last asked for: the watcher rests after `GLANCE_IDLE_S` without
        self.glanced = {"used": 0, "read": 0}  # views taken from the watcher / read at the asking
        self._status_lock = threading.Lock()  # one status is worked out at a time
        self._open_lock = threading.Lock()  # one screen is opened at a time

    # -- the device ---------------------------------------------------------
    def open(self) -> SC.Screen:
        """Start watching the device if it is not watched yet, and find where its minimap is."""

        def spent(scr: SC.Screen) -> bool:
            return time.monotonic() - getattr(self, "_opened_at", 0.0) > 8.0 and (scr.state != "on" or scr.frame() is None)

        scr = self.screen
        if scr is not None and not spent(scr):
            getattr(scr, "keep", lambda: None)()  # every asker, the button's status three times a second among them
            return scr
        # One opening at a time: a press, the button's status and the bench may all find no screen at the same
        # moment, and two screens would be two streams and two fingers on the tablet.
        if getattr(self, "_open_lock", None) is None:
            self._open_lock = threading.Lock()
        with self._open_lock:
            scr = self.screen
            if scr is not None and spent(scr):
                # The stream ended by itself, or never gave a picture (2026-12-21: started two seconds after
                # the last one was stopped, it gave none, and every press answered "设备没有画面" until the
                # server was started again): it is given up, and the next lines start another. The watchers
                # stay: they take whatever screen there is.
                scr.stop()
                self.screen = None
            if self.screen is None:
                from . import session as L

                self.profile = L.profile_for(self.serial)
                if self.profile is None:
                    raise SC.ScreenError("no-profile", f"{self.serial}：还没有录过这台设备的对局，先 `hok live record` 一场")
                self._opened_at = time.monotonic()
                scr = Hand(self.serial, control=True)  # the channel a touch goes down is open on it
                scr.start()
                until = time.monotonic() + 5
                while time.monotonic() < until and scr.frame() is None:
                    time.sleep(0.03)
                self.screen = scr
                self.ensure_tracking()
            return self.screen

    def close(self) -> None:
        self.watching = False
        if self.screen is not None:
            self.screen.stop()
            self.screen = None

    def track(self) -> None:
        """Read the minimap over and over, so a cast knows which way an enemy is walking without waiting for it."""
        self.watching = True
        while self.watching:
            try:
                self.see()
            except SC.ScreenError:
                pass
            time.sleep(1.0 / TRACK_HZ)

    def ensure_tracking(self) -> None:
        if not self.watching:
            self._watch = threading.Thread(target=self.track, daemon=True)
            self._watch.start()
        if getattr(self, "_glancer", None) is None or not self._glancer.is_alive():
            # The watcher works all the time in this very process, and a press's finger is a handful of short
            # sleeps: after each, Python hands the press its turn back only at the next switch (5 ms by
            # default). A millisecond instead, so the finger keeps its own timing.
            sys.setswitchinterval(0.001)
            self._glancer = threading.Thread(target=self.glance, daemon=True)
            self._glancer.start()

    def glance(self) -> None:
        """Read every picture of the training camp as it arrives, so a press finds the scene already read.

        A press used to take the newest picture and wait for the detector (about 25 ms) before the finger
        moved. The detector is as fast as the pictures come (30 a second), so it is run on each as it
        arrives instead, and a press takes the answer that is there (`look`): the scene it acts on is as old
        as before (the picture's own age plus the detector's time), the wait is gone. Rests when nobody has
        asked for `GLANCE_IDLE_S`, and anywhere but the training camp.
        """
        seen = None
        while True:
            scr = self.screen
            if scr is None:
                return  # the screen was closed: `open` starts a new watcher with the next one
            if time.monotonic() - getattr(self, "_asked_at", 0.0) > GLANCE_IDLE_S:
                self._glance = None
                time.sleep(0.05)
                continue
            got = scr.frame()
            if got is None or got[0] == seen:
                time.sleep(0.002)
                continue
            seen = got[0]
            try:
                if not self.camp(got[1]):
                    self._glance = None
                    time.sleep(0.1)
                    continue
                self._glancing = got[0]  # the picture being read now: a press that needs it waits for it (`look`)
                self._glance = (got[0], got[1], self.view(got[1], posts=True))
            except Exception:  # noqa: BLE001  a look that fails is a look not had: the press reads the picture itself
                self._glance = None
                time.sleep(0.05)
            finally:
                self._glancing = None

    def look(self, frame: np.ndarray, posts: bool = True, ms: dict | None = None, at: float | None = None) -> dict:
        """`view` of a picture just taken (`_picture`, or `_shot` with its time as `at`): the watcher's, if it has read this picture, the one
        before it or one that came since; else read now. When the watcher is in the middle of such a picture
        its answer is waited for (it is nearer than a second run of the detector, which would wait for the
        first besides). `ms["glance"]` says how much older than `frame` the picture read was (ms)."""
        self._asked_at = time.monotonic()
        p = (at, frame) if at is not None else getattr(self, "_pictured", None)
        if p is not None and p[1] is frame:
            until = time.monotonic() + 0.04
            while True:
                g = getattr(self, "_glance", None)
                if g is not None and abs(p[0] - g[0]) <= GLANCE_MAX_S:
                    self.glanced = getattr(self, "glanced", None) or {"used": 0, "read": 0}
                    self.glanced["used"] += 1
                    if ms is not None:
                        ms["glance"] = round((p[0] - g[0]) * 1000, 1)
                    v = g[2]
                    return v if posts else {"me": v["me"], "enemies": [e for e in v["enemies"] if e["what"] != "post"]}
                doing = getattr(self, "_glancing", None)
                if doing is None or abs(p[0] - doing) > GLANCE_MAX_S or time.monotonic() > until:
                    break
                time.sleep(0.001)
        own = getattr(self, "_own_look", None)  # a press may ask twice about one picture (Kill, then the wave): it is read once
        if own is not None and own[0] is frame and (own[1] or not posts):
            v = own[2]
            return v if posts else {"me": v["me"], "enemies": [e for e in v["enemies"] if e["what"] != "post"]}
        self.glanced = getattr(self, "glanced", None) or {"used": 0, "read": 0}
        self.glanced["read"] += 1
        v = self.view(frame, posts=posts)
        self._own_look = (frame, posts, v)
        return v

    def velocity(self, x: float, y: float, within: float = 0.03) -> tuple[float, float, float]:
        """(vx, vy, how recent) in map units a second of the enemy seen near (x, y): a line fitted over TRACK_S."""
        best, best_d = None, within
        for tr in self.tracks:
            if not tr["hist"]:
                continue
            t, px, py = tr["hist"][-1]
            d = float(np.hypot(px - x, py - y))
            if d < best_d:
                best, best_d = tr, d
        if best is None or len(best["hist"]) < 5:
            return 0.0, 0.0, 0.0
        now = time.monotonic()
        pts = np.array([h for h in best["hist"] if now - h[0] <= TRACK_S], float)
        if len(pts) < 5 or pts[-1, 0] - pts[0, 0] < 0.3:
            return 0.0, 0.0, 0.0
        t = pts[:, 0] - pts[0, 0]
        vx = float(np.polyfit(t, pts[:, 1], 1)[0])
        vy = float(np.polyfit(t, pts[:, 2], 1)[0])
        speed = float(np.hypot(vx, vy))
        age = now - best["hist"][-1][0]
        if speed < V_MIN:  # a dummy that jitters, not one that walks: no lead
            return 0.0, 0.0, float(age)
        if speed > V_MAX:
            vx, vy = vx * V_MAX / speed, vy * V_MAX / speed
        return vx, vy, float(age)

    def landing_of(self, frame: np.ndarray, base: np.ndarray | None, ground: tuple[float, float], deg: float) -> tuple[float, float] | None:
        """The point the game draws as the landing while the finger is held: the little cyan sword.

        Found as a cyan blob that also changed since the frame before the press (so terrain and the fixed HUD
        are out), narrow and sword-shaped, lying along the line the finger is dragging on.
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        cyan = cv2.inRange(hsv, (82, 110, 190), (102, 255, 255))
        if base is not None and base.shape == frame.shape:
            diff = (np.abs(frame.astype(np.int16) - base.astype(np.int16)).sum(2) > 45).astype(np.uint8) * 255
            m = cv2.bitwise_and(cyan, cv2.dilate(diff, np.ones((25, 25), np.uint8)))
        else:
            m = cyan
        m[:90, :] = 0
        m[1010:, :] = 0
        m[:, :360] = 0
        m[:, 1620:] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n, _, stats, cent = cv2.connectedComponentsWithStats(m, 8)
        best = None
        for i in range(1, n):
            aw, ah = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
            a = int(stats[i, cv2.CC_STAT_AREA])
            if not (16 <= aw <= 140 and 16 <= ah <= 140 and 130 <= a <= 1400):
                continue
            cx, cy = cent[i]
            dx, dy = cx - ground[0], cy - ground[1]
            d = float(np.hypot(dx, dy))
            if d < 60 or d > 520:
                continue
            off = (np.degrees(np.arctan2(dy, dx)) - deg + 180) % 360 - 180
            if abs(off) > 30:  # the marker lies on the drag's own line
                continue
            # a sword is longer than it is wide: reject round blobs (the skill ring, lamps, orbs)
            fill = a / max(1.0, float(aw * ah))
            if fill > 0.75:  # a solid round blob
                continue
            score = (abs(off), -a)
            if best is None or score < best[0]:
                best = (score, float(cx), float(cy))
        return None if best is None else (best[1], best[2])

    def detect(self, frame: np.ndarray) -> list[tuple]:
        """The trained main-view detector's boxes: (side, x0, y0, x1, y1, conf), surest first."""
        if getattr(self, "_det_lock", None) is None:
            self._det_lock = threading.Lock()
        try:
            if getattr(self, "_detector", None) is None:
                from ..mainview.detector import HeroDetector

                self._detector = HeroDetector()
            with self._det_lock:  # the watcher and a press may both ask: the detector answers one at a time
                return [(h.side, h.x0, h.y0, h.x1, h.y1, h.conf) for h in self._detector.find(frame)]
        except Exception:  # noqa: BLE001  no weights or no ultralytics: fall back to the colour reader
            self._detector = False
            return []

    def _frame_size(self, calib: dict) -> tuple[float, float]:
        """The pixels the control channel's touches are in: the video's own (the size the screen reports)."""
        scr = self.open()
        for _ in range(20):
            if scr.size:
                return float(scr.size[0]), float(scr.size[1])
            time.sleep(0.03)
        return float(calib["frame"][0]), float(calib["frame"][1])

    def drag(self, from_dev: tuple[float, float], to_dev: tuple[float, float], calib: dict, steps: int = 5) -> None:
        """Press, travel, lift -- as touch events straight down scrcpy's control channel.

        Nothing is started on the device for this, so the tablet's frame rate does not feel it, and the whole
        gesture takes about a tenth of a second (adb shell input needs about a third, and loads the tablet).
        """
        scr = self.open()
        w, h = self._frame_size(calib)
        kx, ky = w / calib["device"][0], h / calib["device"][1]
        x0, y0 = from_dev[0] * kx, from_dev[1] * ky
        x1, y1 = to_dev[0] * kx, to_dev[1] * ky
        if not scr.control:
            adb("shell", "input", "swipe", str(int(from_dev[0])), str(int(from_dev[1])), str(int(to_dev[0])), str(int(to_dev[1])), str(int(DRAG_S * 1000)), serial=self.serial)
            return
        scr.touch(SC.DOWN, x0, y0)
        time.sleep(PRESS_S)
        for i in range(1, steps + 1):
            scr.touch(SC.MOVE, x0 + (x1 - x0) * i / steps, y0 + (y1 - y0) * i / steps)
            time.sleep(DRAG_S / steps)
        time.sleep(HOLD_S)
        scr.touch(SC.UP, x1, y1, 0)

    def tap_back(self, x_dev: float, y_dev: float, calib: dict) -> None:
        """Hand the player's own tap back to the game: an ordinary tap at that place."""
        scr = self.open()
        w, h = self._frame_size(calib)
        x, y = x_dev * w / calib["device"][0], y_dev * h / calib["device"][1]
        if scr.control:
            scr.touch(SC.DOWN, x, y)
            time.sleep(TAP_S)
            scr.touch(SC.UP, x, y, 0)
        else:
            adb("shell", "input", "tap", str(int(x_dev)), str(int(y_dev)), serial=self.serial)

    # -- the bench: one gesture and the pictures around it, for measuring a skill (never what a press does) --
    def shot(self, skill: str, deg: float, length: float, hold: float = 0.5, after: float = 1.5, tag: str = "") -> dict:
        """Press a skill, walk the finger `length` device px out at `deg` (0 = right, 90 = down), hold, let go.

        Every picture the device sends from just before the press until `after` seconds past the release is
        kept in `BENCH/<tag>/` with the moment it came: "b" before, "h" while the finger is held (the game
        draws where the skill will go), "a" after. The measuring scripts read the skill's path and whether it
        hurt anyone off these; nothing here aims.
        """
        calib = CALIB.get(self.hero) or next(iter(CALIB.values()))
        if skill not in calib["buttons"]:
            raise SC.ScreenError("no-skill", f"没有技能 {skill} 的按键位置")
        scr = self.open()
        self.bench_only()
        w, h = self._frame_size(calib)
        kx, ky = w / calib["device"][0], h / calib["device"][1]
        bx, by = calib["buttons"][skill]
        vx, vy = float(np.cos(np.radians(deg)) * length), float(np.sin(np.radians(deg)) * length)
        got: list[tuple[str, float, np.ndarray]] = []
        t0 = time.monotonic()
        last = [-1.0]

        def keep(kind: str) -> None:
            f = scr.frame()
            if f is not None and f[0] != last[0]:
                last[0] = f[0]
                got.append((kind, time.monotonic() - t0, f[1]))

        with self.lock:
            keep("b")
            scr.touch(SC.DOWN, bx * kx, by * ky)
            time.sleep(PRESS_S)
            for i in range(1, 6):
                scr.touch(SC.MOVE, (bx + vx * i / 5) * kx, (by + vy * i / 5) * ky)
                time.sleep(0.03)
            until = time.monotonic() + hold
            while time.monotonic() < until:
                keep("h")
                time.sleep(0.01)
            scr.touch(SC.UP, (bx + vx) * kx, (by + vy) * ky, 0)
            up = time.monotonic() - t0
            until = time.monotonic() + after
            while time.monotonic() < until:
                keep("a")
                time.sleep(0.01)
            self.last = (time.monotonic(), f"{skill}:bench")
        folder = BENCH / (tag or time.strftime("%m%d_%H%M%S"))
        folder.mkdir(parents=True, exist_ok=True)
        files = []
        for i, (kind, at, img) in enumerate(got):
            name = f"{i:03d}{kind}.jpg"
            cv2.imwrite(str(folder / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            files.append({"file": name, "kind": kind, "t": round(at, 3)})
        return {"ok": True, "dir": str(folder), "skill": skill, "deg": deg, "len": length, "up_t": round(up, 3), "size": [int(w), int(h)], "frames": files}

    def walk(self, deg: float, secs: float, reach: float = 170.0, at: tuple[float, float] | None = None) -> dict:
        """Push the movement stick `reach` device px out at `deg` for `secs`: the bench moving the hero to its next place."""
        calib = CALIB.get(self.hero) or next(iter(CALIB.values()))
        scr = self.open()
        self.bench_only()
        w, h = self._frame_size(calib)
        kx, ky = w / calib["device"][0], h / calib["device"][1]
        sx, sy = at or calib.get("stick", STICK)
        vx, vy = float(np.cos(np.radians(deg)) * reach), float(np.sin(np.radians(deg)) * reach)
        with self.lock:
            scr.touch(SC.DOWN, sx * kx, sy * ky)
            time.sleep(PRESS_S)
            for i in range(1, 5):
                scr.touch(SC.MOVE, (sx + vx * i / 4) * kx, (sy + vy * i / 4) * ky)
                time.sleep(0.02)
            time.sleep(max(0.0, secs))
            scr.touch(SC.UP, (sx + vx) * kx, (sy + vy) * ky, 0)
        return {"ok": True, "deg": deg, "secs": secs}

    def finger(self, action: str, x: float, y: float) -> dict:
        """One touch event at a place on the glass (device px): the bench script holding a skill across several looks.

        "down", "move" and "up" are passed on as they are; "cancel" walks the finger to the game's cancel cross
        and lifts it there, so the held skill is not cast. A finger the script forgets (it stopped, or crashed)
        is cancelled the same way after FINGER_IDLE_S, never left pressing.
        """
        calib = CALIB.get(self.hero) or next(iter(CALIB.values()))
        scr = self.open()
        w, h = self._frame_size(calib)
        kx, ky = w / calib["device"][0], h / calib["device"][1]
        now = time.monotonic()
        held = getattr(self, "_finger", None)
        if action == "down":
            if self.lock.locked():
                return {"ok": False, "why": "a cast is on the glass"}
            self.bench_only()
            scr.touch(SC.DOWN, x * kx, y * ky)
            self._finger = [now, x, y]
            if not getattr(self, "_finger_watch", None):
                self._finger_watch = threading.Thread(target=self._finger_guard, daemon=True)
                self._finger_watch.start()
        elif action == "move" and held:
            scr.touch(SC.MOVE, x * kx, y * ky)
            self._finger = [now, x, y]
        elif action == "up" and held:
            scr.touch(SC.UP, x * kx, y * ky, 0)
            self._finger = None
            self.last = (now, "bench")
        elif action == "cancel" and held:
            cx, cy = calib.get("cancel", CANCEL)
            for i in range(1, 5):
                scr.touch(SC.MOVE, (held[1] + (cx - held[1]) * i / 4) * kx, (held[2] + (cy - held[2]) * i / 4) * ky)
                time.sleep(0.03)
            time.sleep(0.08)
            scr.touch(SC.UP, cx * kx, cy * ky, 0)
            self._finger = None
        else:
            return {"ok": False, "why": "no finger down" if action != "down" else "bad action"}
        got = scr.frame()
        return {"ok": True, "t": round(got[0], 3) if got else None}

    def lag(self, skill: str = "3", timeout: float = 1.0) -> dict:
        """How long from a touch to the picture that shows it: press a skill (never cast: it is cancelled) and time
        until the game's cancel cross shows on the screen. That is the way there (the touch) plus the way back (the
        game drawing it, the tablet filming it, the picture arriving and being unpacked): a picture a press is
        aimed from is younger than this.
        """
        calib = CALIB.get(self.hero) or next(iter(CALIB.values()))
        scr = self.open()
        w, h = self._frame_size(calib)
        kx, ky = w / calib["device"][0], h / calib["device"][1]
        bx, by = calib["buttons"][skill]
        cx, cy = calib.get("cancel", CANCEL)
        px, py, r = int(cx * kx), int(cy * ky), int(45 * kx)
        got = scr.frame()
        if got is None:
            raise SC.ScreenError("no-picture", "设备没有画面")
        before = got[1][py - r:py + r, px - r:px + r].astype(np.int16)
        answer = self.finger("down", bx, by)
        if not answer.get("ok"):
            return answer
        t0, last, n, seen = time.perf_counter(), got[0], 0, None
        try:
            while time.perf_counter() - t0 < timeout:
                got = scr.frame()
                if got is not None and got[0] != last:
                    last, n = got[0], n + 1
                    if float(np.abs(got[1][py - r:py + r, px - r:px + r].astype(np.int16) - before).mean()) > 10.0:
                        seen = time.perf_counter() - t0
                        break
                time.sleep(0.001)
        finally:
            self.finger("cancel", 0.0, 0.0)
        return {"ok": seen is not None, "ms": round(seen * 1000, 1) if seen is not None else None, "pictures": n}

    def _finger_guard(self) -> None:
        while True:
            time.sleep(0.5)
            held = getattr(self, "_finger", None)
            if held and time.monotonic() - held[0] > FINGER_IDLE_S:
                try:
                    self.finger("cancel", 0.0, 0.0)
                except Exception:  # noqa: BLE001  the device went away: nothing is pressing any more
                    self._finger = None

    def _shot(self) -> tuple[float, np.ndarray]:
        """The newest picture of the device's screen, and when it arrived (the stream's own clock)."""
        scr = self.open()
        last = None
        for _ in range(10):
            got = scr.frame()
            if got is not None and got is not last:
                return got
            last = got
            time.sleep(0.03)
        raise SC.ScreenError("no-picture", "设备没有画面")

    def _picture(self) -> np.ndarray:
        """The newest picture of the device's screen."""
        self._pictured = self._shot()  # (when it arrived, the picture): `look` knows the picture by it
        return self._pictured[1]

    # -- what is on it ------------------------------------------------------
    def see(self, frame: np.ndarray | None = None) -> tuple[str, tuple[float, float], list[tuple[str, float, float]]]:
        """Read the minimap: (the player's hero, his place, [(enemy hero, x, y), ...]) in map units."""
        frame = self._picture() if frame is None else frame
        x0, y0, w, h = self.profile.minimap
        avatars = self.reader.read([frame[y0 : y0 + h, x0 : x0 + w]], None)[0]
        mine = [a for a in avatars if a.team == "self"]
        if not mine and self.me is None:
            raise SC.ScreenError("no-self", "小地图上没有找到你自己的位置")
        if not mine:
            # an enemy standing on the hero hides the hero's marker on the minimap (they overlap at this size):
            # keep the last place the hero was seen; the aim only needs it as a rough centre
            me = self.me
            enemies = [(a.hero, a.cx, a.cy) for a in avatars if a.team == "enemy"]
            self.known = (self.hero, me, enemies)
            return self.hero, me, enemies
        me = (mine[0].cx, mine[0].cy)
        enemies = [(a.hero, a.cx, a.cy) for a in avatars if a.team == "enemy"]
        try:  # the jungle beasts on the map right now: an orange marker (a camp or buff) or a live dragon
            from ..minimap import layers as L

            side = cv2.resize(frame[y0 : y0 + h, x0 : x0 + w], (L.SIDE, L.SIDE))
            masks = L.colours(side)
            self.monsters = [
                ("怪:" + st.name, st.x, st.y)
                for st in L.SITES
                if st.kind in ("camp", "buff", "river") and L.read_site(st, masks) in ("up", "beast:alive", "dragon:alive")
            ]
        except Exception:  # noqa: BLE001  the beasts are a bonus: a map that cannot be read just answers with none
            self.monsters = []
        # the avatar is a 14 px icon: one look misnames it now and then (干将莫邪 came back as 上官婉儿 or 司马懿 while
        # the player never changed hero). Seven looks, the commonest name.
        self.names.append(mine[0].hero)
        top, count = Counter(self.names).most_common(1)[0]
        if not self.hero or count >= 5:  # a new name needs most of the last seven looks: one look wanders
            self.hero = top
        self.me = me
        self.known = (self.hero, me, enemies)
        now = time.monotonic()
        for name, ex, ey in enemies:
            tr = None
            for cand in self.tracks:
                if cand["hero"] != name or not cand["hist"]:
                    continue
                if np.hypot(cand["hist"][-1][1] - ex, cand["hist"][-1][2] - ey) < 0.03:
                    tr = cand
                    break
            if tr is None:
                tr = {"hero": name, "hist": deque(maxlen=24)}
                self.tracks.append(tr)
            tr["hist"].append((now, ex, ey))
        self.tracks = [tr for tr in self.tracks if tr["hist"] and now - tr["hist"][-1][0] < 1.2][:12]
        return self.hero, me, enemies

    # -- the aim by the swords' own geometry (hok.live.sight) ----------------
    def camp(self, frame: np.ndarray) -> bool:
        """Whether the picture is the training camp: its wrench button is beside the minimap, and the screen is lit.

        The bench and the geometry aim are for the training camp's dummy and stop anywhere else. The wrench is
        matched against a picture of it kept on this machine (`data/live/camp_ref.png`, cut from the tablet's
        own training camp); with no such picture nothing is taken for the camp.
        """
        ref = getattr(self, "_camp_ref", None)
        if ref is None:
            ref = cv2.imread(str(CAMP_REF))
            self._camp_ref = ref if ref is not None else False
        if ref is False or ref is None or float(frame[::8, ::8].mean()) < 40.0:  # every eighth pixel each way: the whole picture's mean took 2.7 ms
            return False
        k = frame.shape[1] / 1920.0
        corner = frame[: int(130 * k), int(340 * k) : int(480 * k)]
        if abs(k - 1.0) > 1e-3:
            corner = cv2.resize(corner, (140, 130))
        # The button is see-through: the ground behind it changes its colours as the hero walks, and a match
        # of the colours fell to 0.745 over water (it had to reach 0.75), so the camp was not known for the
        # camp. The wrench itself is one vivid blue whatever lies behind it, so its shape is matched instead.
        # Scored 2026-12-21: 695 pictures of the camp gave 0.947 and more, 1353 pictures of 123 recorded
        # matches 0.461 and less.
        shape = _wrench(corner)
        if float(shape.sum()) >= 50.0 and float(cv2.matchTemplate(shape, _wrench(ref), cv2.TM_CCOEFF_NORMED).max()) >= CAMP_MIN:
            return True
        return self.panel_open(frame)

    def panel_open(self, frame: np.ndarray) -> bool:
        """Whether the training camp's own panel is open: only the camp has it, and it lies over the wrench
        button, so a press made while it was open was told "not the training camp"."""
        ref = getattr(self, "_panel_ref", None)
        if ref is None:
            ref = cv2.imread(str(PANEL_REF), cv2.IMREAD_GRAYSCALE)
            self._panel_ref = ref if ref is not None else False
        if ref is False or ref is None:
            return False
        k, pad = frame.shape[1] / 1920.0, 8  # px the headings may lie off their place
        for x0, y0, x1, y1 in PANEL_HEADS:
            top, left = max(0, y0 - pad), max(0, x0 - pad)
            part = cv2.cvtColor(frame[int(top * k) : int((y1 + pad) * k), int(left * k) : int((x1 + pad) * k)], cv2.COLOR_BGR2GRAY)
            if abs(k - 1.0) > 1e-3:
                part = cv2.resize(part, (x1 + pad - left, y1 + pad - top))
            if float(cv2.matchTemplate(part, ref[y0:y1, x0:x1], cv2.TM_CCOEFF_NORMED).max()) < PANEL_MIN:
                return False
        return True

    def refused(self, frame: np.ndarray) -> dict | None:
        """The answer to a press outside the training camp -- nothing is cast there, whatever asked for it -- or None in the camp.

        Every way to a cast asks this first: `cast` (the tablet's buttons, the page, the bench) and
        `cast_toward` (a tap on the glass). The check used to sit in `aimed` alone, and a press it turned down
        went on to the old aim further down `cast` and was cast in a match all the same.
        """
        if self.camp(frame):
            return None
        return Cast(ok=False, why="只在训练营里出手：现在的画面不是训练营", hero=self.hero).__dict__ | {"note": "只在训练营"}

    def bench_only(self) -> None:
        """Stop a bench gesture anywhere but the training camp."""
        if not self.camp(self._picture()):
            raise SC.ScreenError("not-camp", "测试台只在训练营里用：现在的画面不是训练营")
        self.wake()

    def wake(self, after: float = 0.0) -> None:
        """In the training camp, with a touch to follow: see `Hand.nudge`. A screen without a finger has nothing to wake."""
        getattr(self.screen, "nudge", lambda after=0.0: None)(after)

    def view(self, frame: np.ndarray, posts: bool = False, boxes: list | None = None, whole: bool = False) -> dict:
        """Who stands where in the main view: the player's hero, and every enemy with the ways to hit him.

        The trained detector gives the boxes; the player's own is the friendly one with the green bar (a
        teammate's is blue). Places are on the ground about the hero, in skill 3's reaches (`sight.Ground`).
        `posts` adds the training camp's post dummies ("what": "post"), which only the camp has: those whose
        bars lie within the swords' reach and 2 cm more (`sight.reach_window`), which is all a press can
        use -- or, with `whole`, wherever they are in the picture (the bench walks the hero by a post's
        place, however far it is).
        """
        boxes = self.detect(frame) if boxes is None else boxes
        fw = float(frame.shape[1])
        out: dict = {"me": None, "enemies": []}
        mine = [b for b in boxes if b[0] == "friendly"]
        me = max(mine, key=lambda b: (SI.is_green(frame, b[1:5]) > 0.5, -abs((b[1] + b[3]) / 2.0 - fw / 2.0))) if mine else None
        if me is not None and SI.is_green(frame, me[1:5]) < 0.02 and abs((me[1] + me[3]) / 2.0 - fw / 2.0) > 0.5 * (me[3] - me[1]):
            me = None  # no green in it, and not in the middle of the picture, where the camera keeps the hero: a teammate
        now = time.monotonic()
        if me is not None:
            self._mine = (now, me)
        else:
            # His own bar cannot be read in this picture: a burst or a damage figure lies over it. The camera is
            # fixed to him, so he stands where he stood a moment ago. (The user in the camp's jungle, 2026-12-21
            # 23:58: of 58 quick presses two found no hero; one was refused, one went out by the old aim.)
            was = getattr(self, "_mine", None)
            if was is None or now - was[0] > ME_KEPT_S:
                return out
            me = was[1]
        # The detector has the left end of his bar to within a pixel, the right end not (202 to 211 px long, 206.5 by the
        # median of 1010): the length is that of the looks before.
        widths = self.__dict__.setdefault("_bar_ws", deque(maxlen=61))
        w = float(me[3] - me[1])
        if len(widths) >= 9 and abs(w - float(np.median(widths))) < 0.04 * w:
            me = (me[0], me[1], me[2], me[1] + float(np.median(widths)), *me[4:])
        widths.append(w)
        origin = SI.my_ground(me[1:5])
        out["me"] = {"box": [round(float(v), 1) for v in me[1:5]], "ground": [round(origin[0], 1), round(origin[1], 1)], "green": round(SI.is_green(frame, me[1:5]), 2)}
        for side, x0, y0, x1, y1, conf in boxes:
            if side != "enemy":
                continue
            box = (float(x0), float(y0), float(x1), float(y1))
            mine = tuple(float(v) for v in me[1:5])
            g = SI.his_ground(box, mine)
            spot = SI.mark_at(box, mine)
            x, y = SI.GROUND.to_world(g, origin, fw)
            out["enemies"].append({
                "box": [round(v, 1) for v in box], "ground": [round(g[0], 1), round(g[1], 1)], "world": [round(x, 4), round(y, 4)],
                "d": round(float(np.hypot(x, y)), 4), "phi": round(float(np.degrees(np.arctan2(y, x))), 2), "conf": round(float(conf), 2),
                "mark": SI.purple(frame, spot), "hidden": round(SI.hidden(spot, mine), 2), "spot": list(spot),
                "ways": [w.__dict__ for w in SI.solve(x, y, turn=TURN)], "what": "hero",
            })
        if posts:  # the camp's post dummies: plain bars the detector leaves alone, found by their colour and size
            mine = tuple(float(v) for v in me[1:5])
            for bar in SI.post_bars(frame, mine[2] - mine[0], pads=self.pads(fw), window=None if whole else SI.reach_window(origin, frame.shape)):
                g, spot = SI.post_ground(bar), SI.post_mark_at(bar)
                x, y = SI.GROUND.to_world(g, origin, fw)
                out["enemies"].append({
                    "box": [round(v, 1) for v in bar], "ground": [round(g[0], 1), round(g[1], 1)], "world": [round(x, 4), round(y, 4)],
                    "d": round(float(np.hypot(x, y)), 4), "phi": round(float(np.degrees(np.arctan2(y, x))), 2), "conf": 0.0,
                    "mark": SI.purple(frame, spot), "hidden": round(SI.hidden(spot, mine), 2), "spot": list(spot),
                    "ways": [w.__dict__ for w in SI.solve(x, y, turn=TURN)], "what": "post",
                })
        out["enemies"].sort(key=lambda e: e["d"])
        return out

    def pads(self, fw: float) -> list[tuple[float, float, float]]:
        """Where the tablet's own floating buttons lie on a picture `fw` px wide: discs (x, y, r) in its px.

        The app paints them on the screen the readers read, so whatever is under one cannot be seen
        (`sight.post_bars` mends a bar that runs under one). Their places are the preset's `vbuttons` -- the
        app posts them here whenever the player drags one. The small lock and close cross the app keeps above
        the first button (128 x 58 device px, or below it at the top of the screen) count as one more disc.
        """
        calib = CALIB.get(self.hero) or (next(iter(CALIB.values())) if len(CALIB) == 1 else None)
        if not calib:
            return []
        k = fw / float(calib["device"][0])
        vb = calib.get("vbuttons", [])
        out = [(float(b["x"]) * k, float(b["y"]) * k, (float(b["r"]) + PAD_EDGE) * k) for b in vb]
        if vb:
            x, y, r = float(vb[0]["x"]), float(vb[0]["y"]), float(vb[0]["r"])
            up = y - r - 16.0 - 58.0
            out.append((x * k, ((up if up >= 0 else y + r + 16.0) + 29.0) * k, 70.0 * k))
        return out

    def ready(self, frame: np.ndarray, calib: dict, hero: str) -> dict:
        """Which skills can be cast now, read off their buttons: {"2": True, "3": False, "ult": True}.

        Each button is compared with the picture kept of it ready (`READY`, `sight.button_match`): a skill with
        no charge left, cooling, barred or not yet learned does not look like it. A button with no such
        picture is left out of the answer, and whoever asks takes that skill as ready.
        """
        cache = self.__dict__.setdefault("_ready_refs", {})
        if hero not in cache:
            cache[hero] = {}
            for path in sorted(READY.glob(f"{hero}_*.png")):
                img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    cache[hero][path.stem.split("_", 1)[1]] = img
        kx, ky = frame.shape[1] / float(calib["device"][0]), frame.shape[0] / float(calib["device"][1])
        out = {}
        for name, (bx, by) in calib.get("buttons", {}).items():
            ref = cache[hero].get(name)
            if ref is not None:
                out[name] = bool(SI.button_match(SI.button_cut(frame, (bx * kx, by * ky)), ref) >= SI.READY_MIN)
        return out

    def tap(self, name: str, calib: dict, hold: float | None = None) -> float:
        """Press a button and lift on the spot: a skill that takes no aim (the ult), or a basic attack ("hero",
        "wave": `calib["attack"]`). Answers when it lifted. Held longer than whoever reads the panel may look
        away (`TAP_HOLD_S`, `QUICK_TAP_S`), or for `hold` seconds."""
        scr = self.open()
        quick = getattr(scr, "steady", None) is not None and scr.steady()
        given, hold = hold, hold if hold is not None else QUICK_TAP_S if quick else TAP_HOLD_S
        w, h = self._frame_size(calib)
        kx, ky = w / calib["device"][0], h / calib["device"][1]
        bx, by = calib["buttons"][name] if name in calib["buttons"] else calib["attack"][name]
        # As one piece, timed on the tablet, when the hand can: a DOWN and an UP sent one after the other over
        # Wi-Fi may arrive together, and a driver that looks at the panel every 4.5 ms then sees no finger
        # at all (`finger.PLAYER`).
        if getattr(scr, "gesture", None) is not None and scr.gesture([(SC.DOWN, bx * kx, by * ky, 0.0), (SC.UP, bx * kx, by * ky, hold)]):
            time.sleep(hold)
            return time.monotonic()
        scr.touch(SC.DOWN, bx * kx, by * ky)
        time.sleep(TAP_HOLD_S if given is None else given)
        scr.touch(SC.UP, bx * kx, by * ky, 0)
        return time.monotonic()

    def since(self) -> dict:
        """Seconds since each thing was last pressed ("2", "3", "ult", "1", and "a", the basic attack), for `rotation`:
        since its finger really lifted, for the tablet holds some gestures a little longer (`finger.Finger.held`) and the
        game counts from there."""
        now, finger = time.monotonic(), getattr(getattr(self, "screen", None), "finger", None)
        at = getattr(self, "_cast_at", {}) | {"a": getattr(self, "_swing_at", -1e9)}
        return {k: now - t - (finger.held(t) if finger is not None else 0.0) for k, t in at.items()}

    def pressed(self, what: str) -> None:
        """Keep when a skill was pressed (its finger has just lifted), and what that leaves in the store of casts: the
        number on the buttons follows a cast only 0.2 s later, the ult 0.45 s."""
        now = time.monotonic()
        self._cast_at = getattr(self, "_cast_at", {}) | {what: now}
        left = getattr(self, "_left_seen", None)
        if left is not None and what in (*SI.PASS, "ult"):
            left = left + RO.BACK if what == "ult" else max(0, left - 1)
            self._left_own = (left, now + (0.6 if what == "ult" else 0.35))
            self._left_seen = left

    def casts_left(self, frame: np.ndarray, calib: dict) -> int | None:
        """How many sword casts are left: the number beside the skill buttons (`sight.charges`), or what our own last press
        left of them while the number has not followed yet. None when it cannot be read."""
        kx, ky = frame.shape[1] / float(calib["device"][0]), frame.shape[0] / float(calib["device"][1])
        read = [SI.charges(frame, (calib["buttons"][s][0] * kx, calib["buttons"][s][1] * ky)) for s in SI.PASS if s in calib.get("buttons", {})]
        read = [r for r in read if r is not None]
        left = max(read, key=lambda r: r[1])[0] if read else None  # one store, two numbers: the clearer of them
        own = getattr(self, "_left_own", None)
        if own is not None and time.monotonic() < own[1]:
            left = own[0]
        self._left_seen = left
        return left

    def press_ult(self, state: dict, calib: dict, dry: bool, ms: dict, about: dict) -> dict:
        """The ult, which gives both sword skills casts back (`rotation` says when). `about` is what the answer says besides."""
        said = {"src": "sight", "kind": "refresh", "ready": state, "note": "开大刷新"}
        if dry:
            return Cast(ok=True, skill="ult", **about).__dict__ | said | {"dry": True}
        t1 = time.perf_counter()
        up = self.tap("ult", calib)
        ms["finger"] = round((time.perf_counter() - t1) * 1000, 1)
        if "t0" in ms:
            ms["total"] = round((time.perf_counter() - ms.pop("t0")) * 1000, 1)
        self.last = (up, "ult:sight")
        self.pressed("ult")
        return Cast(ok=True, skill="ult", **about).__dict__ | said | {"ms": ms}

    def dash(self, e: dict, state: dict, calib: dict, dry: bool, ms: dict, about: dict) -> dict:
        """Skill 1 at an enemy on top of the hero: it throws him back and the hero the other way."""
        said = {"src": "sight", "kind": "dash", "ready": state, "d": e["d"], "phi": e["phi"], "note": "技1 推开"}
        if dry:
            return Cast(ok=True, skill="1", bearing=round(e["phi"], 1), **about).__dict__ | said | {"dry": True}
        t1 = time.perf_counter()
        up = self.fling("1", e["phi"], calib)[0]
        ms["finger"] = round((time.perf_counter() - t1) * 1000, 1)
        if "t0" in ms:
            ms["total"] = round((time.perf_counter() - ms.pop("t0")) * 1000, 1)
        self.last = (up, "1:sight")
        self.pressed("1")
        return Cast(ok=True, skill="1", bearing=round(e["phi"], 1), **about).__dict__ | said | {"ms": ms}

    def getting_away(self, frame: np.ndarray, e: dict, calib: dict) -> bool:
        """Whether skill 1 at this enemy would reach him and take the hero where the player is going: he is on top of the
        hero, and the stick is pulled away from him. (The user's rule: the hero's only direction is the joystick's.)"""
        if e["d"] > SI.HUG or "1" not in calib.get("buttons", {}) or not calib.get("dash", True):
            return False
        pull = SI.stick_dir(frame)
        return pull is not None and abs((pull[0] - e["phi"]) % 360.0 - 180.0) <= AWAY_DEG

    def strike(self, button: str, frame: np.ndarray, calib: dict, dry: bool, ms: dict, about: dict, said: dict) -> dict:
        """One basic attack. The game picks whom it hits, out of those near enough; so it is only asked for when
        somebody is (`calib["attack"]`), and with the button that means them: "hero" or "wave"."""
        said = {"src": "sight", "kind": "attack"} | said
        if dry:
            return Cast(ok=True, skill="a", **about).__dict__ | said | {"dry": True}
        t1 = time.perf_counter()
        up = self.tap(button, calib)
        ms["finger"] = round((time.perf_counter() - t1) * 1000, 1)
        if "t0" in ms:
            ms["total"] = round((time.perf_counter() - ms.pop("t0")) * 1000, 1)
        now = time.monotonic()
        if now - getattr(self, "_swing_at", -9.0) >= SWING_S - 0.05:  # tapped again while he swings, he goes on swinging: that is no new blow
            self._swing_at = now
        self.last = (up, "a:sight")
        self.settled = None
        self._settling = threading.Thread(target=self.settle_strike, args=({"t": time.time(), "up": up, "button": button, "d": said.get("d"), "note": said.get("note", ""), "before": SI.locked_digits(frame)},), daemon=True)
        self._settling.start()
        return Cast(ok=True, skill="a", **about).__dict__ | said | {"ms": ms}

    def settle_strike(self, p: dict) -> dict:
        """Whether a basic attack landed: the health figures of the locked target, at the top of the screen,
        change ("hit"), or he is gone from there ("gone": dead, or no longer locked)."""
        base, hit, locked, gone = p["before"], False, False, False
        while time.monotonic() < p["up"] + WAVE_S and not hit:
            got = self.screen.frame() if self.screen is not None else None
            now = None if got is None else SI.locked_digits(got[1])
            if now is not None:
                locked, gone = True, False
                if base is None:
                    base = now
                hit = not SI.same_figures(base, now)
            elif locked:
                gone = True
            time.sleep(0.03)
        self._vain = base if locked and not hit and not gone and p["d"] is None else None  # nobody was seen, and nobody was hit (`_hidden_beast`)
        return self._log_wave({"t": round(p["t"], 2), "what": "attack", "button": p["button"], "d": p["d"], "note": p["note"], "locked": locked, "hit": hit, "gone": gone})

    def _log_wave(self, entry: dict) -> dict:
        """Keep what a wave cast, a cast at monsters or a basic attack did (`WAVE_LOG`)."""
        self.wave_log = (getattr(self, "wave_log", []) + [entry])[-200:]
        self.settled = entry
        try:
            WAVE_LOG.parent.mkdir(parents=True, exist_ok=True)
            with WAVE_LOG.open("a", encoding="utf-8") as fh:
                fh.write(json_dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass
        return entry

    def _load_beasts(self) -> None:
        try:
            from ..mainview.jungle import MonsterDetector

            got = MonsterDetector()
            with self._det_lock:
                got.find(np.zeros((1200, 1920, 3), np.uint8))  # the first picture takes long: not a press's
            self._beast_det = got
        except Exception:  # noqa: BLE001  no weights or no ultralytics: hurt monsters and the river's bosses are still found by their bars
            self._beast_det = False

    def _load_lanes(self) -> None:
        try:
            from ..mainview.lane import LaneDetector

            got = LaneDetector()
            with self._det_lock:
                got.find(np.zeros((1200, 1920, 3), np.uint8), (222, 99, 1698, 1160))  # the first picture takes long: not a press's
            self._lane_det = got
        except Exception:  # noqa: BLE001  no weights or no ultralytics: hurt minions are still found by their bars
            self._lane_det = False

    def lane(self, frame: np.ndarray, window: tuple[int, int, int, int] | None = None) -> list:
        """The minions, towers and bases the trained detector sees in this part of the picture (`mainview.lane`), read
        once however often it is asked. None of them until the detector is loaded, behind the scenes, at the first asking."""
        was = getattr(self, "_lane_of", None)
        if was is not None and was[0] is frame:
            return was[1]
        if getattr(self, "_det_lock", None) is None:
            self._det_lock = threading.Lock()
        if getattr(self, "_lane_det", None) is None:
            self._lane_det = False
            if getattr(self, "screen", None) is not None:
                threading.Thread(target=self._load_lanes, daemon=True).start()
        seen = []
        if self._lane_det:
            with self._det_lock:
                seen = self._lane_det.find(frame, window)
        self._lane_of = (frame, seen)
        return seen

    def everybody(self, frame: np.ndarray, v: dict) -> list[dict]:
        """The enemies of a view, nearest first, with what the game's lock says about the one beside the hero.

        An enemy hero within the basic attack's reach is always locked: the game draws an orange outline round his bar
        (`sight.locked_bar`) and an orange ring under his feet (`sight.lock_ring`). They serve twice:

        - He stands so near that his bar lies under the player's own, which the game draws over it: no reader of bars
          has him (but one whose bar sticks out to the right, `sight.beside_bar`, locked or not), the detector finds him only 28 px or more below. (2026-12-22, 00:46: of the user's 50 presses at an
          enemy on top of the hero 25 found nobody and struck a basic attack, with every skill ready.) He is added,
          marked "covered".
        - His bar is read, but where he stands is only reckoned from it, for a figure of the usual height, and one half
          under the player's own bar is read 40 px off. This near that is the difference between both swords and none.
          The ring's place is taken instead ("ringed"), or that of the outline where grass or his own figure hides the ring.
        """
        if v.get("me") is None:
            return v["enemies"]
        if "all" not in v:
            v["all"] = self._everybody(frame, v)
        return v["all"]

    def _everybody(self, frame: np.ndarray, v: dict) -> list[dict]:
        fw, mine, origin = float(frame.shape[1]), tuple(float(t) for t in v["me"]["box"]), (float(v["me"]["ground"][0]), float(v["me"]["ground"][1]))
        k, w, foes = fw / 1920.0, mine[2] - mine[0], v["enemies"]
        ox, oy = SI.LOCK_OFF[0] * k, SI.LOCK_OFF[1] * k

        def here(ground: tuple[float, float]) -> dict:
            x, y = SI.GROUND.to_world(ground, origin, fw)
            return {
                "ground": [round(ground[0], 1), round(ground[1], 1)], "world": [round(x, 4), round(y, 4)], "d": round(float(np.hypot(x, y)), 4),
                "phi": round(float(np.degrees(np.arctan2(y, x))), 2), "ways": [o.__dict__ for o in SI.solve(x, y, turn=TURN)],
            }

        def add(box: tuple, sure: float, ring: tuple | None) -> list[dict]:
            """The foes with the owner of this bar among them, once: his bar as the detector has it is within a few px of
            it in the open, up to 65 px off half under the player's own."""
            place = here((ring[0] - ox, ring[1] - oy) if ring is not None else SI.his_ground(box, mine))
            same = [n for n, e in enumerate(foes) if e["what"] == "hero" and abs(e["box"][0] - box[0]) < 65 * k and abs(e["box"][1] - box[1]) < 45 * k]
            if not same:
                return sorted([self._covered(frame, mine, box, place, sure), *foes], key=lambda e: e["d"])
            his = min(same, key=lambda n: abs(foes[n]["box"][0] - box[0]) + abs(foes[n]["box"][1] - box[1]))
            return sorted([foes[his] | place | {"ringed": True}, *(e for n, e in enumerate(foes) if n not in same)], key=lambda e: e["d"])

        bar, side = SI.locked_bar(frame, mine), SI.beside_bar(frame, mine)
        if side is not None and (bar is None or abs(side[0][0] - bar[0][0]) > 40 * k):
            foes = add(*side, None)
        if bar is not None:
            g = SI.his_ground(bar[0], mine)
            return add(*bar, SI.lock_ring(frame, origin, at=(g[0] + ox, g[1] + oy)))
        ring = None
        if foes and foes[0]["what"] == "hero" and foes[0]["d"] < 0.42:  # by his bar: behind the hero, half of the ring lies under his own figure
            ring = SI.lock_ring(frame, origin, at=(foes[0]["ground"][0] + ox, foes[0]["ground"][1] + oy))
        ring = ring or SI.lock_ring(frame, origin, least=SI.RING_WEAK)
        if ring is None:
            return foes
        spot = (ring[0] - ox, ring[1] - oy)
        # whose ring it is: the one whose bar puts him there
        off = [(float(np.hypot(e["ground"][0] - spot[0], e["ground"][1] - spot[1])), n) for n, e in enumerate(foes)]
        near = min(off, default=(9e9, -1))
        if near[0] < 24 * k:
            his = foes[near[1]]
            if his["what"] != "hero":  # a post's bar is read to a pixel, and hangs over its own middle
                return foes
            return sorted([his | here(spot) | {"ringed": True}, *(e for n, e in enumerate(foes) if n != near[1])], key=lambda e: e["d"])
        box = SI.his_box(spot, mine)
        if abs(box[1] - mine[1]) > 0.18 * w or abs(box[0] - mine[0]) > 1.1 * w:
            return foes  # a hero's bar would be in the open there: it is something else that is locked
        line = SI.hero_outline(frame, box, mine)
        if line is not None and line < SI.OUTLINE_MIN:
            return foes  # the locked one's bar is not a hero's
        if line is None:  # nothing of it shows: he is one, unless something known there explains the ring
            if ring[2] < SI.RING_MIN:
                return foes
            if any(np.hypot(m.ground[0] - ring[0], m.ground[1] - ring[1]) < 70 * k for m in self.bodies(frame)):
                return foes
            bars = SI.minion_bars(frame, w, window=SI.reach_window(origin, frame.shape))
            if any(np.hypot(g[0] - ring[0], g[1] - ring[1]) < 30 * k for g in (SI.minion_ground(b, w) for b in bars)):
                return foes
        # A bar half under the player's own is read in the wrong place, never far off: that one is he.
        rest = [e for (far, _), e in zip(off, foes) if e["what"] != "hero" or far > 65 * k]
        return sorted([self._covered(frame, mine, box, here(spot), ring[2]), *rest], key=lambda e: e["d"])

    @staticmethod
    def _covered(frame: np.ndarray, mine: tuple, box: tuple, place: dict, sure: float) -> dict:
        """An enemy hero the reader of bars does not have, told as it tells the others."""
        spot = SI.mark_at(box, mine)
        return place | {
            "box": [round(t, 1) for t in box], "conf": round(sure, 2), "mark": SI.purple(frame, spot), "hidden": round(SI.hidden(spot, mine), 2), "spot": list(spot),
            "what": "hero", "covered": True,
        }

    def bodies(self, frame: np.ndarray) -> list:
        """The monsters the trained detector sees in this picture (`mainview.jungle`), read once however often it is
        asked: `minions` holds a lone bar against them, `beasts` goes on from them. None of them until the detector
        is loaded, behind the scenes, at the first asking."""
        was = getattr(self, "_bodies_of", None)
        if was is not None and was[0] is frame:
            return was[1]
        if getattr(self, "_det_lock", None) is None:
            self._det_lock = threading.Lock()
        if getattr(self, "_beast_det", None) is None:
            self._beast_det = False
            if getattr(self, "screen", None) is not None:
                threading.Thread(target=self._load_beasts, daemon=True).start()
        seen = []
        if self._beast_det:
            with self._det_lock:
                seen = self._beast_det.find(frame)
        self._bodies_of = (frame, seen)
        return seen

    def beasts(self, frame: np.ndarray, v: dict) -> list[dict]:
        """The jungle's monsters about the hero, nearest first, each with its place on the ground ("world", "d").

        Three readers, each sure where another is blind: the large bar of the river's bosses, which is always
        shown; the bar of a monster that has been hurt, which gives its place to a pixel ("left": the health it
        has left); and the detector trained on this camp's pictures (`bodies`), which sees the unhurt ones too,
        says which kind each is, and finds one whose bar lies under the player's own.
        """
        box = v["me"]["box"]
        bar_w, fw, origin = float(box[2] - box[0]), float(frame.shape[1]), (float(v["me"]["ground"][0]), float(v["me"]["ground"][1]))
        k, window, seen = fw / 1920.0, SI.reach_window(origin, frame.shape), self.bodies(frame)
        out = [{"kind": m.kind, "name": m.name, "ground": m.ground, "left": None, "conf": round(m.conf, 2)} for m in seen]

        def meet(ground: tuple[float, float], within: float, kinds: tuple = ()) -> dict:
            """The one of `out` a bar belongs to (its place is then the bar's), or a new one."""
            near = [m for m in out if m["left"] is None and (not kinds or m["kind"] in kinds) and np.hypot(m["ground"][0] - ground[0], m["ground"][1] - ground[1]) < within * k]
            if not near:
                near = [{"kind": "", "name": "野怪", "conf": 0.0}]
                out.append(near[0])
            return min(near, key=lambda m: np.hypot(m["ground"][0] - ground[0], m["ground"][1] - ground[1]) if "ground" in m else 0.0)

        for bar in SI.monster_bars(frame, bar_w, window=window):
            under = any(m.kind == "parrot" and abs((m.x0 + m.x1 - bar[0] - bar[2]) / 2) < 45 * k and -20 * k < m.y1 - bar[1] < 110 * k for m in seen)
            g = SI.monster_ground(bar, bar_w, "parrot" if under else "")
            meet(g, 60.0).update(ground=g, left=float(bar[4]), bar=[round(t) for t in bar[:4]])
        for bar in SI.boss_bars(frame, bar_w, window=window):
            g = SI.boss_ground(bar, bar_w)
            m = meet(g, 110.0, ("tyrant", "overlord"))
            m.update(ground=g, left=float(bar[4]), bar=[round(t) for t in bar[:4]], kind=m["kind"] or "boss", name=m["name"] if m["kind"] else "大龙")
        for m in out:
            x, y = SI.GROUND.to_world(m["ground"], origin, fw)
            m["world"], m["d"] = (float(x), float(y)), round(float(np.hypot(x, y)), 3)
            m["big"] = m["kind"] in ("red", "blue", "tyrant", "overlord", "boss") or ("bar" in m and m["bar"][2] - m["bar"][0] > 0.8 * bar_w)
        return sorted(out, key=lambda m: m["d"])

    def minions(self, frame: np.ndarray, v: dict) -> list[WV.Minion]:
        """The enemy's minions about the hero, each once: the bodies the trained detector sees (`lane`) with the health
        bars over them (`sight.minion_bars`). A minion at full health has no bar (2026-12-22: a fresh wave beside the hero
        was invisible to the bars' reader, and the presses went to the jungle's monsters).

        A monster's bar with something across it reads as a minion's: with the camp's waves off, 84 times in 2629
        pictures of fights in the jungle. One or two bars with no minion's body under them are therefore held against the
        monsters seen: 64 of those 84 go, and of 1721 bars from the bench and from matches 125, every one of them a
        monster's (2026-12-22). A wave of three or more is taken as it is: nothing in the jungle looks like that, and a
        press at a wave does not wait for a second look.
        """
        box = v["me"]["box"]
        bar_w, origin = float(box[2] - box[0]), (float(v["me"]["ground"][0]), float(v["me"]["ground"][1]))
        window = SI.reach_window(origin, frame.shape)
        bars = SI.minion_bars(frame, bar_w, window=window)
        wave = WV.muster([b for b in self.lane(frame, window) if b.minion and b.side != CAMP_SIDE], bars, bar_w)
        for m in wave:
            if m.bar is None:
                m.bar = SI.spent_bar(frame, m.ground, bar_w, m.kind == "cart")
                m.left = 1.0 if m.bar is None else m.bar[4]
        if len(bars) > 2 or all(m.box is not None for m in wave):
            return wave
        lone = [m for m in wave if m.box is None and not SI.on_monster_bar(frame, m.bar, bar_w)]
        seen = self.bodies(frame) if lone else []
        return [m for m in wave if m.box is not None] + [m for m in lone if not any(SI.over_monster(m.bar, (b.x0, b.y0, b.x1, b.y1), bar_w) for b in seen)]

    def wave(self, frame: np.ndarray, v: dict) -> list[dict]:
        """The enemy's living minions with their places on the ground about the hero ("world", "d"; "spot": on the map, so
        that two looks can be compared while the hero walks) and the swords each still takes to die ("need": 0 when those
        on their way are enough), by what a sword was seen to take (`wave.Toll`)."""
        was = getattr(self, "_wave_of", None)
        if was is not None and was[0] is frame:  # a second asking about one picture (Kill, then its status) sees the same
            return was[1]
        if getattr(self, "toll", None) is None:
            self.toll, self.flight, self.fallen = WV.Toll(), WV.Flight(), WV.Fallen()
        fw, origin, now = float(frame.shape[1]), (float(v["me"]["ground"][0]), float(v["me"]["ground"][1])), time.monotonic()
        me, out = tuple(MAP_SCALE * float(t) for t in (getattr(self, "me", None) or (0.0, 0.0))), []
        for m in self.minions(frame, v):
            x, y = (float(t) for t in SI.GROUND.to_world(m.ground, origin, fw))
            out.append({"kind": m.kind, "left": m.left, "bar": None if m.bar is None else [round(float(t)) for t in m.bar[:4]], "box": m.box, "ground": m.ground, "world": (x, y), "d": round(float(np.hypot(x, y)), 3), "spot": (x + me[0], y + me[1])})
        spots = [m["spot"] for m in out]
        dead = self.fallen.look(now, spots, [m["bar"] is not None for m in out])
        struck, due = self.flight.landed(now, spots), self.flight.due(now, spots)
        for m, n in zip(out, due):
            m["need"] = max(0, self.toll.need(m["kind"], m["left"]) - n)
        out = [m for m, gone, hit in zip(out, dead, struck) if not gone and not (hit and m["bar"] is None)]
        self._wave_of = (frame, out)
        return out

    @staticmethod
    def being_fought(m: dict) -> bool:
        """Whether a monster has lost health (a boss's bar reads 0.98 to 1.0 when it is full)."""
        return m["left"] is not None and m["left"] < (0.97 if m["kind"] in ("tyrant", "overlord", "boss") else 0.995)

    def _hidden_beast(self, frame: np.ndarray, found: list[dict]) -> bool:
        """Whether a monster is being fought that none of the readers sees: it stands right beside the hero, bar
        and body under his own bar. The game still says that a target is locked, and the attack button goes on
        hitting that one.

        The lock alone does not say so: it stays on a monster that went back to its camp, out of reach. (2026-12-22 09:55:
        the red buff, whole again, 0.86 away; 20 presses of the user's in a row struck the air, with both skills ready.) So
        he must have lost health, and once a blow has changed nothing on his figures he is not here."""
        left, now = SI.locked_left(frame), SI.locked_digits(frame)
        if left is None or now is None or left >= 0.95 or any(m["d"] <= 0.45 or self.being_fought(m) for m in found):
            return False
        vain = getattr(self, "_vain", None)
        return vain is None or not SI.same_figures(vain, now)

    def struck_from_here(self, m: dict, calib: dict) -> bool:
        """Whether a basic attack hits this one from where the hero stands."""
        hand = calib.get("attack")
        return bool(hand) and m["d"] <= hand["big" if m.get("big") else "reach"]

    def choose(self, shots: list, state: dict, left: int | None) -> tuple:
        """The cast at a crowd to make now: (shot, 0), or (None, seconds until there is one), (None, None) with none in sight.

        The best one, whichever skill that is (the user's rule, `Shot.wave_worth`), of those the game takes at this moment.
        A better one that is only a moment off is waited for: at a wave whose minions' health is known when that saves a
        whole cast ("用越少技能清空越好"), otherwise when it is worth twice as much."""
        since = self.since()
        now = [s for s in shots if RO.castable(s.skill, left, state, since)]
        if now:
            shot, top = (max(them, key=lambda s: (*s.wave_worth, s.room)) for them in (now, shots))
            soon = RO.due([top.skill], left, state, since)
            better = top.casts < shot.casts if shot.casts else top.swords >= 2 * shot.swords
            if not 0 < soon <= RO.HOLD_S or not better:
                return shot, 0.0
            return None, soon
        soon = RO.due([s.skill for s in shots], left, state, since)
        return None, soon if soon < RO.LONG_AGO else None

    def hunt(self, frame: np.ndarray, me_hero: str, calib: dict, v: dict, dry: bool, ms: dict, wake: bool = True) -> dict | None:
        """One press at the jungle's monsters: a skill at those the swords reach, a basic attack at one that
        stands too near for them, and between two casts of a skill at a big one that both reach. None when there is
        no monster at all; "nobody" when there is one, out of reach.

        Those that are being fought already come first, the ones about the hero before any farther off: a press
        never wakes a second camp while the first still stands. With a target locked, the nearest beside the hero
        is it, whether its bar can be read or not. The ult is not spent on them, as with minions. `wake` False: only
        those being fought.
        """
        found = self.beasts(frame, v)
        about = {"hero": me_hero, "anchor": [float(t) for t in v["me"]["ground"]]}
        base = {"src": "sight", "kind": "wave", "seen": 0, "beasts": len(found)}
        # (with an enemy in view, out of reach, the locked target may be he: the button would walk the hero up to him)
        if not v["enemies"] and self._hidden_beast(frame, found) and calib.get("attack"):
            return self.strike("hero", frame, calib, dry, ms, about, base | {"kind": "attack", "note": "普攻"})
        if not found:
            return None
        shots: list = []
        near: list = []
        locked = SI.locked_digits(frame) is not None
        fought = [m for i, m in enumerate(found) if self.being_fought(m) or (i == 0 and locked and m["d"] <= 0.45)]
        if not wake and not fought:
            return None
        for some in ([m for m in fought if m["d"] <= 0.6], fought, found if wake else []):
            shots = SI.solve_wave([stretched(*m["world"]) for m in some]) if some else []
            near = [m for m in some if self.struck_from_here(m, calib)]
            if shots or near:
                break
        if not shots and not near:
            if not wake:
                return None
            return Cast(ok=False, why=f"野怪不在射程里（最近的{found[0]['name']}离你 {found[0]['d']:.2f} 个射程）", **about).__dict__ | base | {"note": "够不着", "d": found[0]["d"], "nobody": True}
        state, left = self.ready(frame, calib, me_hero), self.casts_left(frame, calib)
        shot, soon = self.choose(shots, state, left)
        blow = RO.BLOW_S - self.since()["a"] if near else 0.0
        if shot is not None and blow > 0:  # a skill now would call off the blow that is on its way
            return Cast(ok=False, why="普攻正在出手，这时放技能会打断它", **about).__dict__ | base | {"ready": state, "note": "普攻中", "wait": round(blow, 3)}
        if shot is None and near and (soon is None or soon >= RO.BLOW_S):
            return self.strike("wave", frame, calib, dry, ms, about, base | {"kind": "attack", "d": near[0]["d"], "what": near[0]["kind"], "note": f"普攻 {near[0]['name']}"})
        if shot is None and soon is not None and soon <= RO.HOLD_S:
            return Cast(ok=False, why="同一个技能要隔一会儿才能再放", **about).__dict__ | base | {"ready": state, "note": "连招中", "wait": round(soon, 3)}
        if shot is None:
            return Cast(ok=False, why="技能还没好：冷却中、充能用完了，或者没蓝了（打野不用大招）", **about).__dict__ | base | {"ready": state, "note": "冷却中"}
        hit = [(m, h) for m, h in zip(some, shot.hits) if h]
        names = list(dict.fromkeys(m["name"] for m, _ in hit))
        note = f"技{shot.skill} " + ("双剑 " if shot.both else "") + (names[0] if len(names) == 1 else "打野") + (f"×{len(hit)}" if len(hit) > 1 else "")
        said = base | {"n": shot.count, "both": shot.both, "swords": shot.swords, "ready": state, "note": note, "what": hit[0][0]["kind"], "d": hit[0][0]["d"]}
        if dry:
            return Cast(ok=True, target="野怪", skill=shot.skill, bearing=round(shot.deg, 1), **about).__dict__ | said | {"dry": True}
        t1 = time.perf_counter()
        up, _ = self.fling(shot.skill, shot.deg, calib)
        ms["finger"] = round((time.perf_counter() - t1) * 1000, 1)
        if "t0" in ms:
            ms["total"] = round((time.perf_counter() - ms.pop("t0")) * 1000, 1)
        self.last = (up, f"{shot.skill}:hunt")
        self.pressed(shot.skill)
        self.settled = None
        pending = {"t": time.time(), "up": up, "skill": shot.skill, "deg": round(shot.deg, 1), "bar_w": float(v["me"]["box"][2] - v["me"]["box"][0]), "before": SI.locked_digits(frame), "aimed": [m | {"hit": h} for m, h in hit]}
        self._settling = threading.Thread(target=self.settle_hunt, args=(pending,), daemon=True)
        self._settling.start()
        return Cast(ok=True, target="野怪", skill=shot.skill, bearing=round(shot.deg, 1), **about).__dict__ | said | {"ms": ms}

    def settle_hunt(self, p: dict) -> dict:
        """What a cast at monsters did, a moment on. For each it was aimed at: its health before and after
        (None: no bar there -- unhurt, or under the player's own bar). "hit": one of them has lost health, by
        its bar, by a bar where there was none, or by the figures of the locked target; or its bar is gone from
        where nothing can cover it, which a hurt monster's is only when it is dead ("gone": how many)."""
        time.sleep(max(0.0, p["up"] + WAVE_S - time.monotonic()))
        try:
            pic = self._picture()
        except SC.ScreenError:
            return {}
        w, each, figures = p["bar_w"], [], SI.locked_digits(pic)
        now = [(SI.monster_ground(b, w), b[4]) for b in SI.monster_bars(pic, w)] + [(SI.boss_ground(b, w), b[4]) for b in SI.boss_bars(pic, w)]
        for m in p["aimed"]:
            same = [left for g, left in now if np.hypot(g[0] - m["ground"][0], g[1] - m["ground"][1]) < 0.5 * w]
            each.append([m["kind"], m["hit"], m["d"], None if m["left"] is None else round(m["left"], 3), round(float(min(same)), 3) if same else None])
        gone = sum(left is not None and after is None and d > 0.45 for _, _, d, left, after in each)
        hit = gone > 0 or any(after is not None and after < (1.0 if left is None else left) - 0.005 for _, _, _, left, after in each)
        hit = hit or (figures is not None and p["before"] is not None and not SI.same_figures(p["before"], figures))
        return self._log_wave({"t": round(p["t"], 2), "what": "beast", "skill": p["skill"], "deg": p["deg"], "hit": bool(hit), "gone": gone, "each": each})

    def fling(self, skill: str, deg: float, calib: dict, gesture: dict | None = None) -> tuple[float, list[np.ndarray]]:
        """Press a skill, drag straight out along `deg` (0 = right, 90 = down), rest, lift.

        Answers when it lifted, and the pictures that came while the finger was down (what the enemy looked
        like before the swords left, for `sight.Marks`). `gesture` (the bench's) gives other timings than the
        module's: "press", "hold", "gap" in seconds and "steps".
        """
        g = gesture or {}
        scr = self.open()
        quick = getattr(scr, "steady", None) is not None and scr.steady()
        press, hold = float(g.get("press", QUICK_PRESS_S if quick else FLING_PRESS_S)), float(g.get("hold", QUICK_HOLD_S if quick else FLING_HOLD_S))
        steps, gap = max(1, int(g.get("steps", FLING_STEPS))), float(g.get("gap", FLING_STEP_S))
        w, h = self._frame_size(calib)
        kx, ky = w / calib["device"][0], h / calib["device"][1]
        bx, by = calib["buttons"][skill]
        vx, vy = float(np.cos(np.radians(deg)) * SI.DRAG_DEV), float(np.sin(np.radians(deg)) * SI.DRAG_DEV)
        came: list[np.ndarray] = []
        last = [None]

        def keep() -> None:
            got = scr.frame()
            if got is not None and got[0] != last[0]:
                last[0] = got[0]
                came.append(got[1])

        keep()
        # The whole gesture in one piece, its timing kept on the tablet, when the hand can do that: sent
        # touch by touch over Wi-Fi the drag and the lift may arrive together (`finger.PLAYER`).
        path = [(SC.MOVE, (bx + vx * i / steps) * kx, (by + vy * i / steps) * ky, press if i == 1 else gap) for i in range(1, steps + 1)]
        whole = [(SC.DOWN, bx * kx, by * ky, 0.0), *path, (SC.UP, (bx + vx) * kx, (by + vy) * ky, gap + hold)]
        if getattr(scr, "gesture", None) is not None and scr.gesture(whole):
            until = time.monotonic() + sum(s[3] for s in whole)
            while time.monotonic() < until:
                keep()
                time.sleep(0.004)
            return time.monotonic(), came
        press, hold = float(g.get("press", FLING_PRESS_S)), float(g.get("hold", FLING_HOLD_S))  # touch by touch over the Wi-Fi: never the short rests
        scr.touch(SC.DOWN, bx * kx, by * ky)
        time.sleep(press)
        for i in range(1, steps + 1):  # a jump straight there reads as a tap: the finger is given a path
            scr.touch(SC.MOVE, (bx + vx * i / steps) * kx, (by + vy * i / steps) * ky)
            time.sleep(gap)
            keep()
        until = time.monotonic() + hold
        while time.monotonic() < until:
            keep()
            time.sleep(0.005)
        scr.touch(SC.UP, (bx + vx) * kx, (by + vy) * ky, 0)
        return time.monotonic(), came

    def aimed(self, frame: np.ndarray, me_hero: str, calib: dict, skill: str | None = None, dry: bool = False, deg: float | None = None, what: str | None = None,
              gesture: dict | None = None, camp: bool | None = None, ms: dict | None = None, first: tuple[float, float] | None = None, strike: bool = False) -> dict | None:
        """Cast by the swords' geometry at an enemy seen in the main view; None outside the training camp (or with no hero seen).

        With several enemies in the picture one of them matters most: the one nearest `first` (a place on the
        picture, px, given by whoever asks) or, with none given, a hero before a post and the nearest a sword
        reaches. He gets both swords where a skill's swords meet at his distance; whatever he gets, the aim is
        then turned, without giving that up, so that the swords' arcs take in as many of the others as they
        can (`sight.solve_many`). Who is worth the most is never worked out here: it is said by the caller.

        Both swords on an enemy who stands where a skill's swords meet, the finger straight at him; else
        one sword, the finger turned so that its arc runs through him (`sight.solve`). An enemy hero the
        detector sees comes before the camp's post dummies, the nearest a sword can reach first; one no arc
        passes through is not shot at, and the answer says so. `what` ("hero" or "post") keeps to one kind.
        `deg` (the bench's) fires that direction whatever the geometry says, to measure what hits.

        Which skill, and when the ult: `rotation.next_move`, by the number of casts left and the clock of our own presses.
        An answer with "wait" says that the next cast is that many seconds off (`cast` holds the press until then).
        `strike` (the Kill button's) adds the basic attack, which fills the time in which nothing can be cast at an enemy
        within its reach, and skill 1 while the player gets away from one on top of the hero.
        """
        t0 = time.perf_counter()
        ms = {} if ms is None else ms
        if not (self.camp(frame) if camp is None else camp):
            return None  # not the training camp: this aim does nothing there
        v = self.look(frame, posts=what != "hero", ms=ms)  # the camp's post dummies too: a sword's arc may take one in on its way
        if v["me"] is None:
            return None
        only = skill if skill in ("2", "3") else None
        foes = [e for e in self.everybody(frame, v) if what in (None, "", e["what"])]
        ms["see"] = round((time.perf_counter() - t0) * 1000, 1)
        anchor = [float(v["me"]["ground"][0]), float(v["me"]["ground"][1])]
        if not foes:
            # No enemy's bar in the picture -- or his bar is under the player's own, which the game draws on
            # top. Nothing is fired blind: the old straight aim sends both swords round whoever is near.
            return Cast(ok=False, why="画面里没有认出敌人（贴身时他的血条会被你自己的血条挡住）", hero=me_hero, anchor=anchor).__dict__ | {"src": "sight", "note": "没认出敌人", "nobody": True}
        seen = [{"hero": "木桩" if e["what"] == "post" else "?", "worth": 5, "distance": e["d"], "span": round(e["d"] * SI.GROUND.alpha), "px": [round(e["ground"][0]), round(e["ground"][1])]} for e in foes]
        every = tuple(SI.PASS)
        # what can be cast now, by the number on the buttons and the clock of our own presses (a skill named by the
        # caller is cast as asked)
        own = deg is None and only is None
        state = self.ready(frame, calib, me_hero) if own else {}
        left, since = (self.casts_left(frame, calib), self.since()) if own else (None, {})
        can = tuple(k for k in every if RO.castable(k, left, state, since)) if own else every
        close = next((f for f in sorted(foes, key=lambda f: (0 if f["what"] == "hero" else 1, f["d"])) if self.struck_from_here(f, calib)), None) if strike else None

        def best(ways: list) -> SI.Option:
            """The way that lands both swords, or else the one with most room."""
            return min(ways, key=lambda w: (w.kind != "cross", -w.room))

        def plan(allowed: tuple) -> tuple | None:
            """Whom to shoot and how, with these skills only: (enemy, way, also)."""
            choices = []
            for f in foes:
                ways = [w for w in SI.solve(f["world"][0], f["world"][1], only=only, turn=TURN) if w.skill in allowed]
                if ways:
                    choices.append((0 if f["what"] == "hero" else 1, f["d"], f, ways))
            if not choices:
                return None
            _, _, e, ways = min(choices, key=lambda c: (c[0], c[1]))  # a hero before a post, the nearest first
            if first is not None:  # the caller's own choice of who matters most, if a sword reaches him
                k = frame.shape[1] / 1920.0
                near = min(choices, key=lambda c: (c[2]["ground"][0] - first[0]) ** 2 + (c[2]["ground"][1] - first[1]) ** 2)
                if np.hypot(near[2]["ground"][0] - first[0], near[2]["ground"][1] - first[1]) < 160.0 * k:
                    _, _, e, ways = near
            way = best(ways)
            also: list[dict] = []
            others = [f for f in foes if f is not e]
            if others:
                shots = [s for s in SI.solve_many([tuple(e["world"])] + [tuple(f["world"]) for f in others], only=only, turn=TURN) if s.skill in allowed]
                if shots and shots[0].worth[1] > 0:  # a cast that takes in others too, at no cost to what he gets
                    shot = shots[0]
                    way = SI.Option(shot.skill, shot.deg, shot.kind, shot.off, shot.room)
                    also = [{"what": f["what"], "d": f["d"], "phi": f["phi"], "sword": hit, "hidden": f["hidden"], "spot": list(f["spot"])} for f, hit in zip(others, shot.hits[1:]) if hit]
            return e, way, also

        also: list[dict] = []
        if deg is not None:
            e = min(foes, key=lambda e: (0 if e["what"] == "hero" else 1, e["d"]))
            way = SI.Option(only or "3", float(deg), "bench", 0.0, 0.0)
            # A probe with a skill that cannot be cast (no charge, no mana) is no measurement: the game casts
            # nothing and the shot reads as a miss (2026-12-21: a ladder's last bearing, out of mana, "missed"
            # every other shot from places that hit). So it is not pressed, and the answer says so.
            probe = self.ready(frame, calib, me_hero)
            if probe.get(way.skill) is False and not dry:
                return Cast(ok=False, why="技能还没好：冷却中、充能用完了，或者没蓝了（测试台不放）", hero=me_hero, targets=seen, anchor=anchor).__dict__ | {"src": "sight", "ready": probe, "note": "冷却中"}
        else:
            got = plan(can)
            aim = got or plan(every)  # whom a press would take if everything could be cast
            if aim is None:
                # Nobody stands where a sword's arc passes. One a little beyond the far end is shot at all the
                # same (`STRETCH`); with nobody that near either nothing is cast (the user's rule, once the
                # tables' far end had been measured), and the answer says how far he is.
                near = foes[0]["d"]
                far = SI.PASS[LONG][-1][0]
                beyond = sorted((f for f in foes if far < f["d"] <= far + STRETCH), key=lambda f: (0 if f["what"] == "hero" else 1, f["d"]))
                if not beyond or only not in (None, LONG):
                    why = f"够不着：敌人离你 {near:.2f} 个射程，剑飞不到那么远（最远 {far:.2f}）"
                    return Cast(ok=False, why=why, hero=me_hero, targets=seen, anchor=anchor).__dict__ | {"src": "sight", "d": near, "note": "太远", "nobody": True}
                aim = (beyond[0], SI.Option(LONG, beyond[0]["phi"], "far", 0.0, 0.0), [])
                got = aim if LONG in can else None
            e, way, also = got or aim
            if own:
                others = [w for w in sorted(SI.solve(e["world"][0], e["world"][1], turn=TURN), key=lambda w: (w.kind != "cross", -w.room)) if w.skill != way.skill]
                ways = ((way.skill, way.kind), *((w.skill, w.kind) for w in others))
                about = {"hero": me_hero, "targets": seen, "anchor": anchor}
                move = RO.next_move(RO.Situation(ways=ways, left=left, ready=state, since=since, swing=close is not None, dash=got is None and strike and self.getting_away(frame, e, calib)))
                if move.what == "ult":
                    return self.press_ult(state, calib, dry, ms, about)
                if move.what == "dash":
                    return self.dash(e, state, calib, dry, ms, about)
                if move.what == "attack":
                    return self.strike("hero", frame, calib, dry, ms, about, {"d": close["d"], "phi": close["phi"], "what": close["what"], "ready": state, "note": "普攻"})
                if move.what != "cast":  # "wait": `cast` holds the press until then
                    return Cast(ok=False, why=move.why, **about).__dict__ | {"src": "sight", "ready": state, "left": left, "d": e["d"], "note": "连招中" if move.what == "wait" else "冷却中"} | ({"wait": round(move.secs, 3)} if move.what == "wait" else {})
        said = {"src": "sight", "kind": way.kind, "off": way.off, "d": e["d"], "phi": e["phi"], "hidden": e["hidden"], "what": e["what"], "room": way.room,
                "also": [{k: a[k] for k in ("what", "d", "phi", "sword")} for a in also]}
        said["note"] = f"技{way.skill} " + {"cross": "双剑", "far": "远射"}.get(way.kind, "单剑") + (f"+{len(also)}" if also else "")
        if state:
            said |= {"ready": state, "left": left}
        walk = SI.to_cross(e["d"], only=only) if way.kind == "arc" else None
        if walk is not None:  # he does not stand where the swords meet: how far to walk for both swords on him
            said["cross"] = {"skill": walk[0], "move": walk[1]}
            said["hint"] = f"主目标离交汇点还差一点：{'后退' if walk[1] > 0 else '走近'} {abs(walk[1]):.2f} 个射程，技能 {walk[0]} 就能双剑打他"
        if dry:
            return Cast(ok=True, hero=me_hero, target="?", skill=way.skill, distance=e["d"], bearing=round(way.deg, 1), targets=seen, anchor=anchor).__dict__ | said | {"dry": True}
        # the last cast's mark is still on him: this one's outcome cannot be read off him
        # (nor can a shot at one beyond the swords' end say anything about the aim: he is hit only if he walks in)
        stale = e["mark"] >= SI.PURPLE_MIN or time.monotonic() < getattr(self, "_marked_until", 0.0) or way.kind == "far"
        t1 = time.perf_counter()
        up, came = self.fling(way.skill, way.deg, calib, gesture)
        at = round(time.time(), 3)  # when the finger lifted, for whoever lays the tablet's own log beside the casts
        ms["finger"] = round((time.perf_counter() - t1) * 1000, 1)
        if "t0" in ms:
            ms["total"] = round((time.perf_counter() - ms.pop("t0")) * 1000, 1)  # from the press arriving to the finger lifting
        self.last = (up, f"{way.skill}:sight")
        self.pressed(way.skill)
        dk = calib["device"][0] / float(frame.shape[1])
        pending = {
            "hero": me_hero, "skill": way.skill, "deg": float(way.deg), "kind": way.kind, "off": way.off, "d": e["d"], "phi": e["phi"],
            "box": tuple(e["box"]), "spot": tuple(e["spot"]), "learn": [frame, *came], "up": up, "stale": bool(stale), "hidden": e["hidden"], "what": e["what"],
            "dx": (e["ground"][0] - anchor[0]) * dk, "dy": (e["ground"][1] - anchor[1]) * dk, "also": also,
        }
        self._settling = threading.Thread(target=self.settle_mark, args=(pending,), daemon=True)
        self._settling.start()
        return Cast(ok=True, hero=me_hero, target="?", skill=way.skill, distance=e["d"], bearing=round(way.deg, 1), targets=seen, anchor=anchor).__dict__ | said | {"stale": bool(stale), "ms": ms, "at": at}

    def farm(self, frame: np.ndarray, me_hero: str, calib: dict, dry: bool = False, ms: dict | None = None, keep: bool = True) -> dict:
        """The wave button, in the training camp: one cast that lands as many swords on enemy minions as it can.

        Enemy minions are found by their bars (`sight.minion_bars`). None of them matters more than another, so
        the skill and the direction are the ones that do the most to the crowd (`sight.solve_wave`: the cross
        on the clump, the sides on those that stand alone), among the skills that can be cast now; between
        casts worth as much a skill cast a moment ago gives way to the other, so quick
        presses send both. The ult is never pressed for minions: with no skill ready the press does nothing
        and says so. Heroes and posts are not looked at. The Kill button comes here too when it has no enemy to
        hit (`cast`); `keep` False then: a picture of nobody there is nothing the finder has to learn.

        A minion too near for the swords is hit with a basic attack, and so is one in the attack's reach while no
        skill can be cast. With no minion in reach at all the press goes to the jungle's monsters (`hunt`).
        """
        t0 = time.perf_counter()
        ms = {} if ms is None else ms
        v = self.look(frame, posts=False, ms=ms)
        if v["me"] is None:
            return Cast(ok=False, why="画面里没有认出自己的英雄", hero=me_hero).__dict__ | {"src": "sight", "kind": "wave", "note": "没认出自己"}
        origin = (float(v["me"]["ground"][0]), float(v["me"]["ground"][1]))
        everyone = self.wave(frame, v)
        foes = [f for f in everyone if f["need"] > 0]
        ms["see"] = round((time.perf_counter() - t0) * 1000, 1)
        about = {"hero": me_hero, "anchor": [origin[0], origin[1]]}
        base = {"src": "sight", "kind": "wave", "seen": len(everyone)}
        shots = SI.solve_wave([stretched(*f["world"]) for f in foes], need=[f["need"] for f in foes]) if foes else []
        near = sorted((f for f in foes if self.struck_from_here(f, calib)), key=lambda f: f["d"])
        if not shots and not near:
            # The wave comes before the monsters (the user's order): with minions a step out of reach a press wakes no
            # sleeping camp, it only goes on with one that is being fought.
            close = any(f["d"] <= NEAR_WAVE for f in everyone)
            beast = self.hunt(frame, me_hero, calib, v, dry, ms, wake=not close)
            if beast is not None and (not everyone or not beast.get("nobody")):
                return beast
        if not everyone:
            if not dry and keep:
                self.keep_unseen(frame)
            return Cast(ok=False, why="画面里没有敌方小兵，也没有野怪", **about).__dict__ | base | {"note": "没有小兵", "nobody": True}
        if not foes:  # every one of them dies of the swords on their way
            return Cast(ok=False, why="剑还在路上，够把这几个兵打死了，不用再放", **about).__dict__ | base | {"note": "剑在路上", "wait": round(self.flight.lands_in(time.monotonic()), 3)}
        if not shots and not near:
            near = min(f["d"] for f in foes)
            return Cast(ok=False, why=f"小兵不在剑的射程里（最近的离你 {near:.2f} 个射程）", **about).__dict__ | base | {"note": "够不着", "d": near, "nobody": True}
        state, left = self.ready(frame, calib, me_hero), self.casts_left(frame, calib)
        # The user's rules: the fewest casts until the wave is gone; the cross on the clump, the sides on those that
        # stand alone (`sight.solve_wave`).
        shot, soon = self.choose(shots, state, left)
        blow = RO.BLOW_S - self.since()["a"] if near else 0.0
        if shot is not None and blow > 0:  # a skill now would call off the blow that is on its way
            return Cast(ok=False, why="普攻正在出手，这时放技能会打断它", **about).__dict__ | base | {"ready": state, "note": "普攻中", "wait": round(blow, 3)}
        if shot is None and near and (soon is None or soon >= RO.BLOW_S):
            return self.strike("wave", frame, calib, dry, ms, about, base | {"kind": "attack", "d": near[0]["d"], "what": "minion", "ready": state, "note": "普攻 小兵"})
        if shot is None and soon is not None and soon <= RO.HOLD_S:
            return Cast(ok=False, why="同一个技能要隔一会儿才能再放", **about).__dict__ | base | {"ready": state, "note": "连招中", "wait": round(soon, 3)}
        if shot is None:  # the ult is never spent on minions (the user's rule): the press waits for a skill
            return Cast(ok=False, why="技能还没好：冷却中、充能用完了，或者没蓝了（清兵不用大招）", **about).__dict__ | base | {"ready": state, "note": "冷却中"}
        alone = shot.count - shot.both
        note = f"技{shot.skill} 清{shot.count}兵" if not shot.both else f"技{shot.skill} 叉{shot.both}" + (f"带{alone}" if alone else "")
        said = base | {"n": shot.count, "both": shot.both, "swords": shot.swords, "casts": shot.casts, "ready": state, "note": note}
        if dry:
            return Cast(ok=True, target="小兵", skill=shot.skill, bearing=round(shot.deg, 1), **about).__dict__ | said | {"dry": True}
        t1 = time.perf_counter()
        up, _ = self.fling(shot.skill, shot.deg, calib)
        ms["finger"] = round((time.perf_counter() - t1) * 1000, 1)
        if "t0" in ms:
            ms["total"] = round((time.perf_counter() - ms.pop("t0")) * 1000, 1)
        self.last = (up, f"{shot.skill}:wave")
        self.pressed(shot.skill)
        alone = up - self.flight.last > WAVE_S  # no other cast's swords are on their way: what is lost next is this one's doing
        self.flight.cast(up, [(f["spot"], SI.SWORDS[hit]) for f, hit in zip(foes, shot.hits)])
        pending = {"t": time.time(), "up": up, "alone": alone, "skill": shot.skill, "deg": round(shot.deg, 1), "seen": len(everyone), "casts": shot.casts, "aimed": [f | {"hit": hit} for f, hit in zip(foes, shot.hits) if hit]}
        self.settled = None  # whoever waits for this press's outcome is not given the last one's
        self._settling = threading.Thread(target=self.settle_wave, args=(pending,), daemon=True)
        self._settling.start()
        return Cast(ok=True, target="小兵", skill=shot.skill, bearing=round(shot.deg, 1), **about).__dict__ | said | {"ms": ms}

    def counter(self, frame: np.ndarray, me_hero: str, calib: dict, dry: bool = False, ms: dict | None = None) -> dict:
        """The fight-back button, in the training camp: an enemy is on top of the hero. One step a press.

        The button is pressed over and over. A press first casts skill 1 when it is ready and there is a
        reason to (`sight.dash_plan`): the hero jumps the way the player pulls the movement stick (the
        user's rule; the stick is read off the picture, `sight.stick_dir`, and the skill is dragged the
        opposite way, since the hero jumps against the drag); with the stick at rest he jumps away from an
        enemy on top of him. Every other press is what the Kill button does (`aimed`): the skill and the
        direction that reach the enemy from where the hero now stands, by the distance, and the ult once
        neither sword skill has a charge. While the jump is under way the picture moves and nothing is aimed.
        """
        ms = {} if ms is None else ms
        base = {"src": "sight", "via": "counter"}
        if time.monotonic() < getattr(self, "_dash_until", 0.0):
            return Cast(ok=False, why="位移还没落地", hero=me_hero).__dict__ | base | {"kind": "counter", "note": "位移中"}
        state = self.ready(frame, calib, me_hero)
        pull = SI.stick_dir(frame)
        said = base | {"ready": state, "stick": None if pull is None else round(pull[0], 1)}
        if state.get("1", False) and self.since().get("1", 9e9) >= RO.DASH_AGAIN_S:
            near = None
            if pull is None:  # only then does the jump depend on where the enemy stands
                v = self.look(frame, posts=True)
                foes = sorted(self.everybody(frame, v), key=lambda e: (0 if e["what"] == "hero" else 1, e["d"]))
                near = (foes[0]["d"], foes[0]["phi"]) if foes else None
            plan = SI.dash_plan(None if pull is None else pull[0], near)
            if plan is not None:
                how, deg = plan
                note = "技1 朝摇杆方向跳" if pull is not None else ("技1 后跳" if how == "drag" else "技1 点放")
                out = said | {"kind": "dash", "how": how, "note": note, "d": near[0] if near else None}
                if dry:
                    return Cast(ok=True, skill="1", bearing=deg or 0.0, hero=me_hero).__dict__ | out | {"dry": True}
                t1 = time.perf_counter()
                up = self.fling("1", deg, calib)[0] if how == "drag" else self.tap("1", calib)
                ms["finger"] = round((time.perf_counter() - t1) * 1000, 1)
                if "t0" in ms:
                    ms["total"] = round((time.perf_counter() - ms.pop("t0")) * 1000, 1)
                self.last = (up, "1:counter")
                self.pressed("1")
                self._dash_until = time.monotonic() + SI.DASH["still"]
                return Cast(ok=True, skill="1", bearing=deg or 0.0, hero=me_hero).__dict__ | out | {"ms": ms}
        got = self.aimed(frame, me_hero, calib, dry=dry, camp=True, ms=ms)
        if got is None:
            return Cast(ok=False, why="画面里没有认出敌人，技能 1 也还没好", hero=me_hero).__dict__ | said | {"kind": "counter", "note": "没认出敌人"}
        return got | {"via": "counter", "stick": said["stick"]}

    def status(self) -> dict:
        """What the tablet's buttons show between presses: whether a press of each would find something in reach.

        Looks, and touches nothing. "auto": an enemy (hero dummy or post) stands where one of the swords' arcs
        passes -- whether or not a skill is ready, since a press then casts or brings the swords back; "cross":
        the skill whose two swords both land on that enemy from where the hero stands ("2", "3" or ""), the
        place where the damage is whole -- the tablet's button turns gold, and a gold crescent is painted
        either side of the hero: "me" is where he stands on the device's screen and "aura" which crescents
        ("lr", "l", "r", "") cover nothing that is read here; "farm": an enemy minion does, or with none in reach a
        jungle monster ("beasts": how many are seen). Somebody within the basic attack's reach counts for both. Outside the training camp both are False: the buttons do nothing there. A press
        being served at this moment is not made to wait: the last answer is given again.
        """
        last = dict(getattr(self, "_status", {"camp": False, "auto": False, "farm": False})) | {"busy": True}
        if self.lock.locked():  # a press is being served: it has the machine to itself
            return last
        # One status at a time -- but not under the press's lock: a press that came while a status was being
        # worked out used to wait until it was done.
        if getattr(self, "_status_lock", None) is None:
            self._status_lock = threading.Lock()
        if not self._status_lock.acquire(blocking=False):
            return last
        try:
            out: dict = {"camp": False, "auto": False, "farm": False, "counter": False, "cross": "", "d": None, "minions": 0}
            at, frame = self._shot()
            hand = self.screen
            if isinstance(hand, Hand) and hand.finger is not None:  # which way the touches go: as a finger of the touchscreen, or down the control channel
                out["touch"] = dict(hand.by) | {"rotation": hand.finger.rotation, "player": hand.finger.player, "node": (hand.finger.node or "").rpartition("/")[2],
                                                        "driver": list(hand.finger.told), "sees": hand.finger.sees, "late": [len(hand.finger.late), round(max((ms for _, ms in hand.finger.late), default=0.0))]}  # "whole": gestures the tablet timed itself; "late": how many of them it held longer because the driver looked away, and by how much at most, ms
            out["looks"] = dict(getattr(self, "glanced", {}))  # views a press or a status took from the watcher ("used") / had to read itself ("read")
            known = self.hero if self.hero in CALIB else (next(iter(CALIB)) if len(CALIB) == 1 else "")
            if known and self.camp(frame):
                out["camp"] = True
                self.wake(FI.NUDGE_S)
                pull = SI.stick_dir(frame)
                out["stick"] = None if pull is None else round(pull[0])  # where the player pulls the movement stick (degrees), None at rest
                v = self.look(frame, posts=True, at=at)
                if v["me"] is not None:
                    v = v | {"enemies": self.everybody(frame, v)}
                    # whom a press would take: a hero before a post, the nearest first (as `aimed` picks)
                    reached = sorted((e for e in v["enemies"] if e["ways"]), key=lambda e: (0 if e["what"] == "hero" else 1, e["d"]))
                    out["auto"] = bool(reached) or any(self.struck_from_here(e, CALIB[known]) for e in v["enemies"])  # too near for the swords: the attack
                    out["d"] = (reached or v["enemies"] or [{"d": None}])[0]["d"]
                    # "cross": the skill whose two swords both land on him from here (full damage), "" if none does
                    out["cross"] = next((w["skill"] for w in reached[0]["ways"] if w["kind"] == "cross"), "") if reached else ""
                    # "counter": an enemy stands within the swords' far end -- too near for them counts too, the jump is for that
                    out["counter"] = any(e["d"] <= SI.PASS["3"][-1][0] for e in v["enemies"])
                    fw, origin = float(frame.shape[1]), (float(v["me"]["ground"][0]), float(v["me"]["ground"][1]))
                    wave = self.wave(frame, v)
                    # Where the hero stands on the tablet's screen, and which of the gold aura's two crescents
                    # may be painted there without covering a bar or a body these readers need (`sight.aura_sides`).
                    # While the hero walks, what was clear a moment ago is not: the further the nearest enemy
                    # has shifted since the last answer, the more room is kept.
                    k = fw / float(CALIB[known]["device"][0])
                    out["me"] = [round(origin[0] / k), round(origin[1] / k)]
                    rel = [(e["ground"][0] - origin[0], e["ground"][1] - origin[1]) for e in v["enemies"][:1]]
                    was = getattr(self, "_aura_rel", None)
                    shift = float(np.hypot(rel[0][0] - was[1][0], rel[0][1] - was[1][1])) if rel and was and time.monotonic() - was[0] < 1.0 else 0.0
                    self._aura_rel = (time.monotonic(), rel[0]) if rel else None
                    keep = [tuple(e["box"]) for e in v["enemies"]] + [tuple(e["spot"]) for e in v["enemies"]] + [tuple(b) for m in wave for b in (m["bar"], m["box"]) if b]
                    out["aura"] = SI.aura_sides(origin, keep, k, margin=(40.0 + min(160.0, 2.0 * shift)) * fw / 1920.0) if out["cross"] else ""
                    out["minions"] = len(wave)
                    waves = SI.solve_wave([stretched(*m["world"]) for m in wave], need=[max(1, m["need"]) for m in wave]) if wave else []
                    out["farm"] = bool(waves) or any(self.struck_from_here(m, CALIB[known]) for m in wave)
                    if not out["farm"]:  # no minion in reach: both buttons go on to the jungle's monsters (`hunt`)
                        out["farm"], out["beasts"] = self._beasts_in_reach(frame, v, CALIB[known], wake=not any(m["d"] <= NEAR_WAVE for m in wave))
                    out["farm_casts"] = waves[0].casts if waves else 0  # how many casts it takes from here until they are all dead
                    out["farm_cross"] = waves[0].both if waves else 0  # how many minions the best cast puts both swords on
                    out["farm_gold"] = SI.wave_gold(waves, len(wave))  # the tablet's wave button turns gold: the cross is on the clump
                    out["auto"] = out["auto"] or out["farm"]  # with no enemy to hit the Kill button casts at the wave: it is not "red, a press does nothing"
            self._status = out
            return out
        finally:
            self._status_lock.release()

    def _beasts_in_reach(self, frame: np.ndarray, v: dict, calib: dict, wake: bool = True) -> tuple[bool, int]:
        """(whether a press would find a monster it can hit, how many are seen), looked at every `BEASTS_S`. `wake`
        False: only those being fought count (`hunt`)."""
        was = getattr(self, "_beasts_seen", None)
        if was is not None and time.monotonic() - was[0] < BEASTS_S:
            return was[1]
        found = self.beasts(frame, v)
        found = found if wake else [m for m in found if self.being_fought(m)]
        hit = any(self.struck_from_here(m, calib) for m in found) or bool(found and SI.solve_wave([stretched(*m["world"]) for m in found])) or (not v["enemies"] and self._hidden_beast(frame, found))
        self._beasts_seen = (time.monotonic(), (hit, len(found)))
        return hit, len(found)

    def keep_unseen(self, frame: np.ndarray, where: Path = WAVE_UNSEEN) -> None:
        """Keep the picture of a press that found nothing to hit: what the user pressed the button at is what the
        finder does not know yet (a jungle monster, a boss). Local only, one a second, 300 in all in each folder."""
        now = time.monotonic()
        if now - getattr(self, "_kept_at", 0.0) < 1.0:
            return
        self._kept_at = now
        try:
            where.mkdir(parents=True, exist_ok=True)
            if sum(1 for _ in where.iterdir()) < 300:
                cv2.imwrite(str(where / f"f_{int(time.time() * 100)}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        except OSError:
            pass

    def settle_wave(self, p: dict) -> dict:
        """What a wave cast did, a moment on: how many of the minions it was meant for have lost health ("hurt") or are
        not there any more ("gone": dead, or walked on -- a rough count, good for comparing casts and no more).

        When no other cast's swords were on their way, what each of them lost is this cast's doing and teaches `toll` how
        much a sword takes."""
        time.sleep(max(0.0, p["up"] + WAVE_S - time.monotonic()))
        try:
            pic = self._picture()
            v = self.look(pic, posts=False)
        except SC.ScreenError:
            return {}
        if v["me"] is None:
            return {}
        alone, taken = p["alone"] and self.flight.last <= p["up"], set()
        now = self.wave(pic, v)
        spots, each, hurt, gone = [m["spot"] for m in now], [], 0, 0
        for f in p["aimed"]:  # what kind, what was meant for it ("both", "purple", "red"), its health before, and after (None: nobody there)
            i = WV.nearest(spots, f["spot"], WV.NEAR, taken)
            if i is None:
                gone += 1
                each.append([f["kind"], f["hit"], round(float(f["left"]), 2), None])
            else:
                taken.add(i)
                hurt += now[i]["left"] < f["left"] - 0.02
                each.append([f["kind"], f["hit"], round(float(f["left"]), 2), round(float(now[i]["left"]), 2)])
            if alone:
                self.toll.note(f["kind"], SI.SWORDS[f["hit"]], f["left"], each[-1][3])
        entry = {"t": round(p["t"], 2), "skill": p["skill"], "deg": p["deg"], "seen": p["seen"], "aimed": len(p["aimed"]), "hurt": int(hurt), "gone": gone, "casts": p["casts"], "alone": bool(alone), "each": each}
        return self._log_wave(entry)

    def settle_mark(self, p: dict) -> dict:
        """Watch the enemy for the swords' marks after a cast, say whether it hit, and log it (`sight.judge`)."""
        marks = SI.Marks(p["spot"])
        more = [(a, SI.Marks(tuple(a["spot"])), []) for a in p.get("also", [])]  # the others the cast should take in
        for f in p["learn"]:
            marks.learn(f)
            for _, m, _ in more:
                m.learn(f)
        seen: list[tuple[float, int, int]] = []
        kept: list[tuple[float, np.ndarray]] = []  # a few pictures of the watch, written out if the cast missed
        last_t = None
        while time.monotonic() < p["up"] + WATCH_S:
            got = self.screen.frame() if self.screen is not None else None
            if got is not None and got[0] != last_t:
                last_t = got[0]
                t = time.monotonic() - p["up"]
                if t < LEARN_S:
                    marks.learn(got[1])  # the swords have not left yet: this is still what he looks like unhurt
                    for _, m, _ in more:
                        m.learn(got[1])
                else:
                    seen.append((t, *marks.see(got[1])))
                    for _, m, their in more:
                        their.append((t, *m.see(got[1])))
                    if not kept or t - kept[-1][0] >= 0.2:
                        kept.append((t, got[1]))
            time.sleep(0.015)
        res = SI.judge(seen)
        moved = False
        if p["what"] == "post" and kept:
            # A post dummy that is not invincible loses health to a sword, and one it kills carries no mark:
            # its own bar then says what the mark cannot, and whether the picture moved under the watch
            # (`sight.health_verdict`).
            how = SI.health_verdict(p["learn"][0], kept[-1][1], p["box"], burst=any(m >= SI.BURST for _, m, _ in seen))
            moved = how == "moved"
            if not res["hit"] and how in ("hurt", "killed"):
                res = res | {"hit": True, "by": how}
        # The hero sees about 1.1 reaches far, less than skill 3 carries: an enemy at the edge goes out of sight
        # between the press and the swords' arrival, and with him whatever they did. That is neither hit nor miss.
        # (The hero himself must be found in that picture: a reader that finds nobody at all says nothing.)
        lost = False
        if p["what"] == "hero" and kept and not res["hit"]:
            sides = {b[0] for b in self.detect(kept[-1][1])}
            lost = "friendly" in sides and "enemy" not in sides
        if not res["hit"] and not p["stale"] and p["kind"] != "bench":  # the bench's own probes miss on purpose
            self._keep_miss(p, kept, seen, res)
        if res["hit"] or p["stale"]:
            self._marked_until = p["up"] + SI.MARK_S
        entry = {
            "dx": round(p["dx"], 1), "dy": round(p["dy"], 1), "dir": round(p["deg"], 1), "hit": res["hit"], "double": res["double"],
            "purple": res["purple"], "red": res["red"], "skill": p["skill"], "kind": p["kind"], "off": p["off"], "d": p["d"], "phi": p["phi"],
            "stale": p["stale"], "hidden": p["hidden"], "what": p["what"], "judge": res.get("by", "mark"), "t": round(time.time(), 1),
        }
        if moved:
            entry["moved"] = True  # the picture moved during the watch: this cast is not to be counted either way
        if lost:
            entry["lost"] = True  # nobody to be seen any more: not to be counted either way
        if more:
            entry["also"] = [{k: a[k] for k in ("what", "d", "phi", "sword", "hidden")} | {k: v for k, v in SI.judge(their).items() if k != "n"} for a, _, their in more]
        path = _log_path(p["hero"])
        with _LOG_LOCK:
            try:
                samples = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                samples = []
            samples.append(entry)
            samples = samples[-5000:]
            try:
                path.write_text(json.dumps(samples, ensure_ascii=False), encoding="utf-8")
            except OSError:
                pass
        self.settled = entry
        return entry

    def _keep_miss(self, p: dict, kept: list[tuple[float, np.ndarray]], seen: list[tuple[float, int, int]], res: dict) -> None:
        """Write a missed cast's pictures to `BENCH/miss/<time>/` (this machine only), so the miss can be looked at."""
        try:
            d = BENCH / "miss" / time.strftime("%m%d_%H%M%S")
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / "before.jpg"), p["learn"][0], [cv2.IMWRITE_JPEG_QUALITY, 92])
            for t, f in kept:
                cv2.imwrite(str(d / f"{int(t * 100):03d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 92])
            said = {k: p[k] for k in ("skill", "deg", "kind", "off", "d", "phi", "box", "spot", "hidden", "what")} | {"judge": res, "seen": [[round(t, 2), m, r] for t, m, r in seen]}
            (d / "cast.json").write_text(json.dumps(said, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    def outcome(self, timeout: float = WATCH_S + 6.0) -> dict | None:
        """The last cast's outcome, waited for: what `settle_mark` logged."""
        t = getattr(self, "_settling", None)
        if t is None:
            return None
        t.join(timeout)
        return None if t.is_alive() else getattr(self, "settled", None)

    # -- the shot -----------------------------------------------------------
    def on_screen(self, frame: np.ndarray, calib: dict, enemies: list[tuple[str, float, float]], me: tuple[float, float]) -> list[dict]:
        """The enemies standing in the main view, off the trained main-view detector (hok.mainview.detector).

        The detector answers with a box per hero -- enemy or friendly -- so the body's own place is known
        directly, not inferred from the health bar: the hero's box gives his feet (the ground the aim is
        measured from) and each enemy box gives the body to aim at. Falls back to the colour bar reader
        when the model says nothing.
        """
        dk = np.array([calib["device"][0] / calib["frame"][0], calib["device"][1] / calib["frame"][1]])
        gk = np.array(calib.get("learned", {}).get("ground", calib["ground"]), float)
        anchor = np.array(calib["anchor"], float)
        ground_frame = anchor + gk / dk  # the hero's ground point, live-frame px
        boxes = self.detect(frame)
        if boxes:
            mine = [b for b in boxes if b[0] == "friendly"]
            if mine:  # his own box: the feet are the ground point every angle is measured from
                ground_frame = np.array([(mine[0][1] + mine[0][3]) / 2.0, mine[0][4]], float)
            out = []
            for side, x0, y0, x1, y1, conf in boxes:
                if side != "enemy":
                    continue
                aim = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0], float)  # the body, not the bar above it
                off = aim - ground_frame
                d = float(np.hypot(*off))
                if d > 460 or d < 12:
                    continue
                name, best_d = "?", 1e9
                for nm, ex, ey in enemies:
                    pred = anchor + calib["matrix"] @ np.array([ex - me[0], ey - me[1]])
                    dd = float(np.hypot(pred[0] - x0, pred[1] - y0))
                    if dd < best_d:
                        name, best_d = nm, dd
                hero = name if best_d < 260.0 else "?"
                out.append({"hero": hero, "worth": worth(hero) if hero != "?" else 5, "off": off * dk, "d": d,
                            "px": [round((x0 + x1) / 2.0), round((y0 + y1) / 2.0)], "conf": round(conf, 2)})
            if out:
                return out
        out = []
        for bx, by, bw in _bars(frame):
            off = np.array([bx - AIM_LEFT_OF_BAR, by + AIM_BELOW_BAR]) - ground_frame  # frame px from the hero's ground
            d = float(np.hypot(*off))
            if d > 430 or d < 12:  # a tower far off, or the bar of something at the hero's own feet
                continue
            best, best_d = None, 1e9
            for name, ex, ey in enemies:  # which hero is this bar?
                pred = anchor + calib["matrix"] @ np.array([ex - me[0], ey - me[1]])
                dd = float(np.hypot(pred[0] - bx, pred[1] - by))
                if dd < best_d:
                    best, best_d = name, dd
            if best is None or best_d > 220.0:
                out.append({"hero": "?", "worth": 5, "off": off * dk, "d": d, "px": [bx, by]})
            else:
                out.append({"hero": best, "worth": worth(best), "off": off * dk, "d": d, "px": [bx, by]})
        return out

    def pick(self, me_hero: str, me: tuple[float, float], enemies: list[tuple[str, float, float]], skill: str | None = None):
        """The enemy to cast at and the skill to cast: the best one in reach, or None.

        Worth ranks first (射手/法师/刺客 alike, then 战士, then 坦克/辅助), distance breaks the tie. `skill`
        (for measuring one skill's reach) takes the best enemy whether or not it is in reach.
        """
        calib = CALIB.get(me_hero)
        if calib is None:
            raise SC.ScreenError("no-calib", f"还没有量过{me_hero}的镜头参数")
        seen, in_reach, ranked = [], [], []
        anchor = np.array(calib.get("anchor", (0.0, 0.0)))
        for name, x, y in enemies:
            d = float(np.hypot(x - me[0], y - me[1]))
            w = 6 if name.startswith("怪:") else worth(name)  # a jungle beast comes after every hero
            rel = calib["matrix"] @ np.array([x - me[0], y - me[1]])
            px = anchor + rel
            feet = np.array(calib.get("feet", calib.get("anchor")), float)
            off = rel + (anchor - feet)  # from the hero's ground point, live-frame px
            reach = float(np.hypot(*off))
            seen.append({"hero": name, "worth": w, "distance": round(d, 3), "span": round(reach), "px": [round(float(px[0])), round(float(px[1]))]})
            ranked.append((w, reach, name, x, y))
            for s in ("3", "2"):  # the longer first: if both reach, the longer one is cast
                rx, ry = calib["reach_px"][s]
                if (off[0] / rx) ** 2 + (off[1] / ry) ** 2 <= 1.0:
                    in_reach.append((w, reach, s, name, x, y))
                    break
        seen.sort(key=lambda t: (t["worth"], t["distance"]))
        if not enemies:
            return None, None, seen
        if skill in ("2", "3"):
            # a floating button names the skill: take the best enemy this skill can reach, else the best one anyway
            rx, ry = calib["reach_px"][skill]
            feet = np.array(calib.get("feet", calib.get("anchor")), float)
            scored = []
            for w, reach, name, x, y in ranked:
                rel = calib["matrix"] @ np.array([x - me[0], y - me[1]])
                off = rel + (anchor - feet)
                e = (off[0] / rx) ** 2 + (off[1] / ry) ** 2
                scored.append((e > 1.0, w, reach, name, x, y))
            _, w, reach, name, x, y = min(scored)
            return (name, skill, float(np.hypot(x - me[0], y - me[1])), (x, y)), None, seen
        if not in_reach:
            return None, None, seen
        w, d, s, name, x, y = min(in_reach, key=lambda t: (t[0], t[1]))
        return (name, s, d, (x, y)), None, seen

    def cast_toward(self, x: float, y: float, dry: bool = False) -> dict:
        """Cast toward a place on the glass (device px): the player's finger is the aim, the minimap only says
        whether the player is alive and which hero he is on."""
        if getattr(self, "_finger", None):
            return Cast(ok=False, why="测试台正按着技能").__dict__
        if not self.lock.acquire(blocking=False):
            return Cast(ok=False, why="上一枪还在放").__dict__
        try:
                self.open()
                elsewhere = self.refused(self._picture())
                if elsewhere is not None:
                    return elsewhere
                deadline = time.monotonic() + 0.25
                while (self.known is None or self.me is None) and time.monotonic() < deadline:
                    self.see()
                if self.known is None:
                    raise SC.ScreenError("no-self", "小地图上没有找到你自己的位置")
                me_hero, me, enemies = self.known
                calib = CALIB.get(me_hero)
                if calib is None:
                    return Cast(ok=False, why=f"还没有量过{me_hero}的镜头参数", hero=me_hero).__dict__
                fx, fy = calib["frame"]
                dk = np.array([calib["device"][0] / fx, calib["device"][1] / fy])  # device px per live-frame px
                tap = np.array([x, y], float)
                learned = calib.get("learned", {})
                ground = np.array(calib["anchor"], float) * dk + np.array(learned.get("ground", calib["ground"]), float)
                bias_deg = float(learned.get("bias", 0.0))
                # lead: the enemy the finger landed nearest is walking; aim where he will be when the swords arrive
                nearest, near_d = None, 1e9
                for name, ex, ey in enemies:
                    rel = calib["matrix"] @ np.array([ex - me[0], ey - me[1]])
                    px = np.array(calib["anchor"], float) * dk + rel * dk
                    d = float(np.hypot(*(px - tap)))
                    if d < near_d:
                        nearest, near_d = (name, ex, ey, px), d
                lead_px = np.zeros(2)
                if nearest is not None and near_d < 120 * dk[0]:
                    vx, vy, age = self.velocity(nearest[1], nearest[2])
                    if age < 0.6:
                        flight = float(np.hypot(*(tap - ground))) / FLIGHT_DEV_PX_PER_S
                        v_screen = (calib["matrix"] @ np.array([vx, vy])) * dk  # device px a second
                        lead_px = v_screen * flight * LEAD_GAIN
                        cap = 0.025 * float(calib["matrix"][0, 0]) * float(dk[0])
                        if float(np.hypot(*lead_px)) > cap:
                            lead_px = lead_px * cap / float(np.hypot(*lead_px))
                        tap = tap + lead_px
                off = tap - ground  # from where the hero stands to where the swords should land, device px
                span = float(np.hypot(*off))
                # the game draws the landing cross along the drag's own direction on the glass: the measured
                # landing of a drag at 0, 45, 90 and 135 deg sat within about 5 deg of the drag (identity, not the
                # camera's foreshortening). So the drag is the screen direction to the target, plus what the cast
                # log has taught the aim to add.
                bearing = float(np.degrees(np.arctan2(off[1], off[0])) + bias_deg)
                d_px = np.array([np.cos(np.radians(bearing)), np.sin(np.radians(bearing))])
                rx, ry = calib["reach_px"]["3"][0] * dk[0], calib["reach_px"]["3"][1] * dk[1]
                r2x, r2y = calib["reach_px"]["2"][0] * dk[0], calib["reach_px"]["2"][1] * dk[1]
                e3 = (off[0] / rx) ** 2 + (off[1] / ry) ** 2
                e2 = (off[0] / r2x) ** 2 + (off[1] / r2y) ** 2
                skill = "3" if e3 <= 1.0 else "2" if e2 <= 1.0 else "3"
                drag_px = int(DRAG_DEV)
                near = min(enemies, key=lambda e: float(np.hypot(e[1] - me[0], e[2] - me[1]))) if enemies else ("", 0.0, 0.0)
                if dry:
                    return Cast(ok=True, hero=me_hero, target=near[0], skill=skill, distance=round(span, 1), bearing=round(bearing, 0), anchor=list(calib.get("anchor", ()))).__dict__ | {"dry": True, "drag": drag_px, "lead": [round(float(lead_px[0])), round(float(lead_px[1]))]}
                bx, by = calib["buttons"][skill]
                self._bars_before = _bars(self.screen.frame()[1]) if self.screen and self.screen.frame() else []
                self.drag((bx, by), (bx + d_px[0] * drag_px, by + d_px[1] * drag_px), calib)
                self.last = (time.monotonic(), f"{skill}:tap")
                self.note(me_hero, float(tap[0] - np.array(calib["anchor"], float)[0] * dk[0]), float(tap[1] - np.array(calib["anchor"], float)[1] * dk[1]), bearing, (float(tap[0] / dk[0]), float(tap[1] / dk[1])))
                threading.Thread(target=self.settle, daemon=True).start()
                return Cast(ok=True, hero=me_hero, target=near[0], skill=skill, distance=round(span, 1), bearing=round(bearing, 0), anchor=list(calib.get("anchor", ()))).__dict__ | {"drag": drag_px}
        except SC.ScreenError as e:
            return Cast(ok=False, why=e.message).__dict__
        finally:
            self.lock.release()

    def note(self, hero: str, dx: float, dy: float, used: float, target_px: tuple[float, float] = (0.0, 0.0)) -> None:
        """Remember one cast's numbers until its outcome is known (the bars are looked at HIT_WAIT_S later)."""
        self.pending = {"hero": hero, "dx": dx, "dy": dy, "dir": used, "px": target_px}

    def settle(self) -> dict | None:
        """Look at the enemy health bars: did the last cast draw blood? Then log it and refit the aim."""
        if not self.pending:
            return None
        p, self.pending = self.pending, None
        tx, ty = p.get("px", (0.0, 0.0))
        before = [b for b in self._bars_before if abs(b[0] - tx) < 70 and abs(b[1] - ty) < 45]
        hit = False
        # look for over a second, and take any moment: a dummy that heals could otherwise put its bar back
        # before the one look was taken (0.8 s was sometimes too late, and a hit was logged as a miss)
        deadline = time.monotonic() + 1.3
        while time.monotonic() < deadline and not hit:
            time.sleep(0.04)  # fast: a dummy that heals can put its bar back between two slow looks
            try:
                frame = self._picture()
            except SC.ScreenError:
                break
            after = _bars(frame)
            near = [a for a in after if abs(a[0] - tx) < 80 and abs(a[1] - ty) < 50]
            for a in near:
                for b in before:
                    if abs(a[0] - b[0]) < 80 and abs(a[1] - b[1]) < 50 and a[2] < b[2] - HIT_SHRINK:
                        hit = True
            if not hit and before and not near:
                hit = True  # his bar is gone outright: he was killed (or walked out of the picture)
        entry = {"dx": round(p["dx"], 1), "dy": round(p["dy"], 1), "dir": round(p["dir"], 1), "hit": hit}
        path = _log_path(p["hero"])
        with _LOG_LOCK:
            try:
                samples = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                samples = []
            samples.append(entry)
            samples = samples[-5000:]
            try:
                path.write_text(json.dumps(samples, ensure_ascii=False), encoding="utf-8")
            except OSError:
                pass
        cur = CALIB.get(p["hero"])
        base = self.retry_base_bias if self.retry_base_bias is not None else 0.0
        if not hit and self.retry_left > 0:  # a miss: fire it again by itself, a few degrees off the base
            self.retry_left -= 1
            step = RETRIES - self.retry_left  # 1, 2, 3...
            nudge = RETRY_NUDGES[min(step - 1, len(RETRY_NUDGES) - 1)]
            if cur is not None:
                lg = dict(cur.get("learned", {}))
                lg["bias"] = base + nudge
                cur["learned"] = lg
            try:
                self.cast(skill=self.retry_skill, retry=0)
            except Exception:  # noqa: BLE001
                pass
        if hit:
            self.retry_left = 0
        if (hit or self.retry_left == 0) and cur is not None and self.retry_base_bias is not None:
            lg = dict(cur.get("learned", {}))
            lg["bias"] = base  # put the aim back the way the press found it
            cur["learned"] = lg
        learned = fit_aim(samples, CALIB.get(p["hero"], {})) if LEARN else {}
        if learned.get("learned"):
            cur = CALIB[p["hero"]]
            cur["learned"] = learned["learned"]
            cur["score"] = learned["score"]
            cur["n"] = learned["n"]
            save_preset(p["hero"], learned=learned["learned"], score=learned["score"], n=learned["n"])
        return entry | {"of": len(samples), **{k: v for k, v in learned.items() if k != "learned"}}

    def _press(self, frame: np.ndarray, known: str, skill: str | None, dry: bool, deg: float | None, what: str | None, gesture: dict | None, first: tuple[float, float] | None, ms: dict) -> dict:
        """What a press does with this picture, in the training camp, with the hero that is calibrated."""
        if skill == "farm":
            return self.farm(frame, known, CALIB[known], dry=dry, ms=ms)
        if skill == "counter":
            return self.counter(frame, known, CALIB[known], dry=dry, ms=ms)
        plain = skill is None and what is None and deg is None and first is None  # the Kill button itself, not the bench
        got = self.aimed(frame, known, CALIB[known], skill=skill, dry=dry, deg=deg, what=what, gesture=gesture, camp=True, ms=ms, first=first, strike=plain)
        if got is None:
            # his own bar is nowhere, nor was a second ago (`view`): there is no place to aim from, and the older aim
            # further down, which works from the minimap, is not good enough to stand in
            return Cast(ok=False, why="画面里没有认出自己的英雄", hero=known).__dict__ | {"src": "sight", "note": "没认出自己"}
        if got.get("nobody") and plain:
            # The Kill button with no enemy to hit does what the wave button does (the user, 2026-12-21: "if no
            # target enemy, it should also do the minion killing"). Only that button: the bench names whom it wants,
            # and a skill asked for by name is for him. Enemy, then minion, then monster (the user's order).
            crowd = self.farm(frame, known, CALIB[known], dry=dry, ms=ms, keep=False)
            if not crowd.get("nobody") or (crowd.get("seen") and got.get("note") == "没认出敌人"):  # a wave out of reach says more than "nobody"
                return crowd
        if got.get("note") == "没认出敌人" and not dry:
            self.keep_unseen(frame, KILL_UNSEEN)  # 7 of 197 presses of 2026-12-22 ended here, and nothing told whether he was in the picture
        return got

    def cast(self, skill: str | None = None, dry: bool = False, retry: int | None = None, deg: float | None = None, what: str | None = None, gesture: dict | None = None, first: tuple[float, float] | None = None) -> dict:
        """One press: aim at the best enemy in reach and cast the skill that reaches him.

        `skill` forces 2 or 3 (for measuring a skill's reach); `dry` says what would be cast and touches nothing.
        A miss is fired again by itself up to RETRIES times, each time with the angle nudged a couple of degrees.
        """
        if getattr(self, "_finger", None) and not dry:
            return Cast(ok=False, why="测试台正按着技能").__dict__
        if getattr(self, "_holding", False) and not dry:  # one press waits for its moment (below); more of them would go on casting after the button is let go
            return Cast(ok=False, why="上一下还在等出手的时机，到点就放").__dict__ | {"src": "sight", "note": "连招中"}
        if retry is None and not dry:
            self.retry_left = RETRIES
            self.retry_skill = skill if skill in ("2", "3") else None
            self.retry_base_bias = None
        with self.lock:
            now = time.monotonic()
            if now - self.last[0] < MIN_GAP_S:
                return Cast(ok=False, why="刚放完，慢一点", **{}).__dict__
            try:
                ms = {"t0": time.perf_counter()}
                frame = self._picture()
                ms["picture"] = round((time.perf_counter() - ms["t0"]) * 1000, 1)
                elsewhere = self.refused(frame)
                if elsewhere is not None:
                    return elsewhere
                if not dry:
                    self.wake()
                # the training camp: the main view alone aims, so the minimap (the slow read) is not waited for
                known = self.hero if self.hero in CALIB else (next(iter(CALIB)) if len(CALIB) == 1 else "")
                if known:
                    until = time.monotonic() + RO.HOLD_S + 0.05
                    while True:
                        got = self._press(frame, known, skill, dry, deg, what, gesture, first, ms)
                        wait = got.get("wait")
                        if dry or wait is None or time.monotonic() + wait > until:
                            return got
                        # The next cast is a moment off (`rotation`): the press waits for it, and then looks again, for
                        # both heroes have moved on. The player's quick presses land on the beat this way instead of
                        # between two beats.
                        self._holding = True
                        try:
                            time.sleep(wait + 0.005)
                        finally:
                            self._holding = False
                        ms = {"t0": time.perf_counter(), "held": round(ms.get("held", 0.0) + wait * 1000)}
                        frame = self._picture()
                        ms["picture"] = round((time.perf_counter() - ms["t0"]) * 1000, 1)
                        elsewhere = self.refused(frame)
                        if elsewhere is not None:
                            return elsewhere
                if skill in ("farm", "counter"):
                    return Cast(ok=False, why="清兵键和反打键只对校准过的英雄用").__dict__ | {"note": "没校准"}
                try:
                    me_hero, me, enemies = self.see(frame)
                except SC.ScreenError:
                    # the hero's marker is under an enemy's on the minimap: the main view still says where the
                    # enemies stand (the hero is at the centre of the picture), so carry on with the last name
                    me_hero, me, enemies = self.hero, (0.5, 0.5), []
                if me_hero not in CALIB and len(CALIB) == 1:
                    me_hero = next(iter(CALIB))  # nothing read: the only calibrated hero is the one being played
                calib = CALIB.get(me_hero)
                if calib is None:
                    return Cast(ok=False, why=f"还没有量过{me_hero or '这位英雄'}的镜头参数", hero=me_hero).__dict__
                got = self.aimed(frame, me_hero, calib, skill=skill, dry=dry, deg=deg, what=what, gesture=gesture, first=first)
                if got is not None:  # the detector sees an enemy: the swords' own geometry aims (or says he is out of their way)
                    return got
                beasts = list(getattr(self, "monsters", []))
                on_screen = self.on_screen(frame, calib, enemies, me)
                if on_screen:
                    # straight off the glass: the nearest bar that the skill can reach, best worth first
                    dk = np.array([calib["device"][0] / calib["frame"][0], calib["device"][1] / calib["frame"][1]])
                    Mi = np.linalg.inv(calib["matrix"])
                    ranked = []
                    for t in on_screen:
                        ox, oy = float(t["off"][0]), float(t["off"][1])
                        dw = float(np.hypot(*(Mi @ (np.array([ox, oy]) / dk))))  # map units
                        if skill in ("2", "3"):
                            sk = skill
                        else:
                            sk = "2" if dw < 0.12 else "3"
                        ranked.append((t["worth"], t["d"], dw, sk, t))
                    # The swords only hurt a target in a band of world distance: measured on the tablet, 6/8 hits at
                    # 0.142 map units, nothing at 0.09 and nothing at 0.05. So a target in the band comes first,
                    # then the most valuable, and the aim snaps at the one nearest the middle of the band.
                    ranked.sort(key=lambda r: (0 if 0.12 <= r[2] <= 0.26 else 1, r[0], abs(r[2] - 0.17), -r[1] if FAR else r[1]))
                    w_, d_, d_w, sk, t = ranked[0]
                    off = np.array(t["off"], float)  # device px, from the hero's ground point to the bar's feet
                    span = float(np.hypot(*off))
                    learned = calib.get("learned", {})
                    if retry is None and self.retry_base_bias is None:  # remember what a press started with
                        self.retry_base_bias = float(learned.get("bias", 0.0))
                    bearing = float(np.degrees(np.arctan2(off[1], off[0])) + float(learned.get("bias", 0.0)))
                    d_px = np.array([np.cos(np.radians(bearing)), np.sin(np.radians(bearing))])
                    if skill in ("2", "3"):  # a caller asked for this skill: keep it (the sweep uses it)
                        sk = skill
                    bx, by = calib["buttons"][sk]
                    anchor_dev = np.array(calib["anchor"], float) * dk
                    target_dev = np.array(t["px"], float) * dk
                    seen = sorted(
                        [{"hero": x["hero"], "worth": x["worth"], "distance": round(x["d"] / dk[0], 1), "span": round(x["d"]), "px": [round(x["px"][0]), round(x["px"][1])]} for x in on_screen],
                        key=lambda t: (t["worth"], t["span"]),
                    )
                    if dry:
                        return Cast(ok=True, hero=me_hero, target=t["hero"], skill=sk, distance=round(span, 1), bearing=round(bearing, 0), targets=seen, anchor=list(calib.get("anchor", ()))).__dict__ | {"dry": True, "src": "screen"}
                    self._bars_before = _bars(frame)
                    # closed loop: hold the finger on the skill, read the landing point the game draws, steer it
                    # onto him, and only then let go (the open-loop drag landed short or long by direction)
                    scr = self.open()
                    fw, fh = self._frame_size(calib)
                    kx, ky = fw / calib["device"][0], fh / calib["device"][1]
                    gk_ = np.array(calib.get("learned", {}).get("ground", calib["ground"]), float)
                    ground_frame = np.array(calib["anchor"], float) + gk_ / dk  # device px -> live-frame px
                    tgt_frame = np.array([t["px"][0] - AIM_LEFT_OF_BAR, t["px"][1] + AIM_BELOW_BAR], float)
                    want = float(np.hypot(*(tgt_frame - ground_frame)))
                    fx, fy = bx * kx, by * ky
                    scr.touch(SC.DOWN, fx, fy)
                    time.sleep(0.07)
                    drag_now = 240.0
                    probe: list[tuple] = []  # what the marker read back at each turn: (angle, landing, error).
                    # `seen` stays the enemies the bench draws; the probe is only the servo's own record.
                    # The marker the game draws is the aim. Swept on the tablet: a drag along the enemy's line
                    # hits him when the finger travels about 1.4x his distance in frame px (300-380 px for a
                    # 238 px enemy), and misses both shorter and longer. So: the screen angle to him, and that
                    # length -- the closed loop is kept only to confirm the marker sits on his line.
                    t_ang = float(np.degrees(np.arctan2(tgt_frame[1] - ground_frame[1], tgt_frame[0] - ground_frame[0])))
                    ang = t_ang + float(learned.get("bias", 0.0))
                    drag_now = float(np.clip(DRAG_K * span, 60.0, DRAG_DEV))
                    drag_vec = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))]) * drag_now
                    # The marker the game draws IS where the swords will land. Read it, turn the finger by the
                    # angle it is off the enemy's line by, read it again, and let go when it sits on him.
                    for it in range(4):
                        if it == 0:
                            for i in range(1, 5):  # a jump straight there reads as a tap: walk the finger out
                                scr.touch(SC.MOVE, (bx + drag_vec[0] * i / 4) * kx, (by + drag_vec[1] * i / 4) * ky)
                                time.sleep(0.03)
                        else:  # walk the finger to the new spot too: a single jump is not read the same way
                            for i in range(1, 5):
                                scr.touch(SC.MOVE, (bx + drag_vec[0] * i / 4) * kx, (by + drag_vec[1] * i / 4) * ky)
                                time.sleep(0.02)
                        time.sleep(0.20)  # let the picture catch up with the finger, or the marker read is stale
                        f2 = self._picture()
                        land = self.landing_of(f2, frame, (float(ground_frame[0]), float(ground_frame[1])), ang)
                        if land is None:
                            probe.append((round(ang, 1), -999, 0))
                            break
                        got_ang = float(np.degrees(np.arctan2(land[1] - ground_frame[1], land[0] - ground_frame[0])))
                        err = (t_ang - got_ang + 180.0) % 360.0 - 180.0
                        probe.append((round(ang, 1), round(got_ang, 1), round(err, 1)))
                        if abs(err) < 1.5 or it == 3 or not SERVO:
                            break
                        ang = ang + 0.5 * err
                        drag_vec = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))]) * drag_now
                    drag_now = float(np.hypot(*drag_vec))
                    scr.touch(SC.UP, (bx + drag_vec[0]) * kx, (by + drag_vec[1]) * ky, 0)
                    self.last = (time.monotonic(), f"{sk}:{t['hero']}")
                    self.servo_seen = {"want": round(want), "drag": round(drag_now), "seen": [tuple(round(v) for v in x) for x in probe]}
                    self.note(me_hero, float(target_dev[0] - anchor_dev[0]), float(t["px"][1] * dk[1] + 90.0 - anchor_dev[1]), bearing, (float(t["px"][0]), float(t["px"][1])))
                    threading.Thread(target=self.settle, daemon=True).start()
                    return Cast(ok=True, hero=me_hero, target=t["hero"], skill=sk, distance=round(span, 1), bearing=round(bearing, 0), targets=seen, anchor=list(calib.get("anchor", ()))).__dict__ | {"src": "screen", "servo": getattr(self, "servo_seen", None)}
                got, _, seen = self.pick(me_hero, me, list(enemies) + beasts, skill=skill)
                if got is None:
                    why = "小地图上没有敌人" if not enemies and not beasts else "射程内没有敌人"
                    return Cast(ok=False, why=why, hero=me_hero, targets=seen, anchor=list(calib.get("anchor", ()))).__dict__
                name, skill, dist, where = got
                bx, by = calib["buttons"][skill]
                d_map = np.array([where[0] - me[0], where[1] - me[1]])
                vx, vy, age = self.velocity(where[0], where[1])
                rel = calib["matrix"] @ d_map
                dk = np.array([calib["device"][0] / calib["frame"][0], calib["device"][1] / calib["frame"][1]])
                if age < 0.6:  # where he will be when the swords arrive
                    flight = float(np.hypot(*rel)) * dk[0] / FLIGHT_DEV_PX_PER_S  # seconds the swords are in the air
                    lead = np.array([vx, vy]) * flight * LEAD_GAIN
                    cap = 0.025  # no lead bigger than this many map units: a bad fit must not throw the aim
                    if float(np.hypot(*lead)) > cap:
                        lead = lead * cap / float(np.hypot(*lead))
                    d_map = d_map + lead
                    rel = calib["matrix"] @ d_map
                learned = calib.get("learned", {})
                gk = np.array(learned.get("ground", calib["ground"]), float)  # where the hero stands, from his bar, device px
                anchor_dev = np.array(calib["anchor"], float) * dk
                target_dev = anchor_dev + rel * dk  # the enemy's bar
                off = target_dev + np.array([0.0, 90.0]) - (anchor_dev + gk)  # his ground from the hero's ground, device px
                span = float(np.hypot(*off))
                bearing = float(np.degrees(np.arctan2(off[1], off[0])) + float(learned.get("bias", 0.0)))
                d_px = np.array([np.cos(np.radians(bearing)), np.sin(np.radians(bearing))])
                drag_px = int(DRAG_DEV)
                if dry:
                    return Cast(ok=True, hero=me_hero, target=name, skill=skill, distance=round(dist, 3), bearing=round(bearing, 0), targets=seen, anchor=list(calib.get("anchor", ()))).__dict__ | {"dry": True}
                self._bars_before = _bars(self.screen.frame()[1]) if self.screen and self.screen.frame() else []
                self.drag((bx, by), (bx + d_px[0] * drag_px, by + d_px[1] * drag_px), calib)
                self.last = (time.monotonic(), f"{skill}:{name}")
                self.note(me_hero, float(target_dev[0] - anchor_dev[0]), float(target_dev[1] + 90.0 - anchor_dev[1]), bearing, (float(target_dev[0] / dk[0]), float(target_dev[1] / dk[1])))
                threading.Thread(target=self.settle, daemon=True).start()
                return Cast(ok=True, hero=me_hero, target=name, skill=skill, distance=round(dist, 3), bearing=round(bearing, 0), targets=seen, anchor=list(calib.get("anchor", ()))).__dict__
            except SC.ScreenError as e:
                return Cast(ok=False, why=e.message).__dict__
