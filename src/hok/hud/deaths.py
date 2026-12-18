"""Who is dead: the portraits the game draws beside the minimap.

The game answers this itself. Beside the minimap is a row of the four teammates'
portraits in blue rings; one who is dead is drawn grey with the seconds to his respawn
on it. Under that row a dead enemy's portrait appears, grey in a red ring with the
seconds in red, and goes when he is back. The dead enemies are packed from the left, the
one back soonest first, so a portrait moves a place left when the one before it goes.

Nothing here is a fixed pixel. The places are found in each video: the teammates' row is
where blue rings of one size sit through the game, the enemies' row where red rings of
one size turn up again and again, both in the strip beside the minimap.

Each frame, twice a second, is then read at those places:

- is a red ring there (a dead enemy), and what number is on it
- which of the five enemies the grey portrait looks most like (`hok.minimap.identify`,
  made for coloured portraits: on a grey one it is a weak hint, which is why all five
  shares are kept and the choice is left to the fusion, which also knows who is on the map)
- what number is on each teammate's portrait, and whether the portrait has lost its colour

A panel over the screen hides the portraits with the minimap; the minimap reader says when
(`ok` in `minimap.json`), and the fusion leaves those frames out.

    uv run python -m hok.hud.deaths <video_id>

Writes `deaths.json` beside the video. It is a reading, frame by frame; which deaths these
frames add up to is worked out in `hok.state`, a second at a time.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .. import library
from ..frames import read_frames
from .timers import game_axis, number

STORE = "deaths.json"
FPS = 2.0
SLOTS = 5  # the enemies' row has a place for each of them
RING = 0.25  # the share of a place's ring that must be red for a portrait to be there (measured: 0.34-0.44 with one, 0.00-0.01 without)
SAME = 0.6  # a teammate's place this alike to its usual picture still shows his portrait (measured: 0.8 and up alive, 0.7 and up dead, under 0.5 when something covers it)
DIM = 0.85  # under an open panel the screen is this much darker than usual, or more (measured: 0.60 to 0.67 of the usual; 1.0 to 1.05 without one)
GREY = 0.5  # a teammate's portrait this much less coloured than it usually is has gone grey
PITCH = 2.27  # the step between two dead enemies in ring radii, used when a video never shows two at once
NUMBER_AT = ((0.62, 0.95), (0.8, 1.0), (0.8, 1.25), (1.0, 0.95))  # where the number on a dead enemy may sit: radii under the centre, radii tall. Players scale their portraits; the number keeps its size


@dataclass
class Rows:
    """Where the portraits sit, in frame pixels."""

    enemy: list[tuple[float, float]]  # centres of the places of the enemies' row, left to right
    r_enemy: float
    ally: list[tuple[float, float]]  # centres of the teammates' portraits, left to right; empty when not found
    r_ally: float
    number: tuple[float, float]  # where the number on a dead enemy sits: one of `NUMBER_AT`, the one read most often in this video
    found: dict  # how many rings each place was found from, and how often each `NUMBER_AT` was read


def masks(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where a picture is the red of an enemy's ring and where the blue of a teammate's."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((h < 8) | (h > 172)) & (s > 110) & (v > 90), (h > 95) & (h < 116) & (s > 120) & (v > 120)


def ring_share(mask: np.ndarray, cx: float, cy: float, r: float) -> tuple[float, float]:
    """The share of the ring of radius `r` at a place that is in `mask`, and the share of what the ring holds."""
    x0, y0 = int(cx - 1.25 * r), int(cy - 1.25 * r)
    x1, y1 = int(cx + 1.25 * r) + 1, int(cy + 1.25 * r) + 1
    if x0 < 0 or y0 < 0 or x1 > mask.shape[1] or y1 > mask.shape[0]:
        return 0.0, 1.0
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xx - cx, yy - cy)
    part = mask[y0:y1, x0:x1]
    return float(part[(d > 0.82 * r) & (d < 1.12 * r)].mean()), float(part[d < 0.55 * r].mean())


def _rings(mask: np.ndarray, side: float) -> list[tuple[float, float, float]]:
    """Rings in a mask: circles whose edge is in it and whose middle is not."""
    img = cv2.GaussianBlur(mask.astype(np.uint8) * 255, (5, 5), 0)
    found = cv2.HoughCircles(img, cv2.HOUGH_GRADIENT, dp=1, minDist=0.12 * side, param1=80, param2=13, minRadius=int(0.055 * side), maxRadius=int(0.115 * side))
    out = []
    for x, y, r in found[0] if found is not None else []:
        edge, middle = ring_share(mask, x, y, r)
        if edge >= 0.3 and middle <= 0.4:
            out.append((float(x), float(y), float(r)))
    return out


def _places(rings: list[tuple[float, float, float]]) -> list[tuple[float, float, float, int]]:
    """Group rings by where they are: (x, y, radius, how many) for each place, the most used first."""
    groups: list[list[tuple[float, float, float]]] = []
    for x, y, r in rings:
        for g in groups:
            gx, gy = np.mean([a[0] for a in g]), np.mean([a[1] for a in g])
            if np.hypot(x - gx, y - gy) < 0.35 * r:
                g.append((x, y, r))
                break
        else:
            groups.append([(x, y, r)])
    out = [(float(np.median([a[0] for a in g])), float(np.median([a[1] for a in g])), float(np.median([a[2] for a in g])), len(g)) for g in groups]
    return sorted(out, key=lambda p: -p[3])


def find_rows(video_id: str, every_s: float = 3.0) -> Rows | None:
    """The two rows of portraits beside the minimap, from frames spread over the video. None when no enemy's portrait is ever found."""
    from ..minimap import locate

    box = locate.box_for(video_id)
    if box is None:
        return None
    bx, by, side, _ = box
    red: list[tuple[float, float, float]] = []
    blue: list[tuple[float, float, float]] = []
    when: list[tuple[float, float, float]] = []  # (video time, x, y) of each red ring
    x0, y1 = int(bx + side), int(by + 0.5 * side)
    for t, frame in read_frames(library.source_path(video_id), 1.0 / every_s):
        strip = frame[int(by) : y1, x0 : x0 + int(1.2 * side)]
        m_red, m_blue = masks(strip)
        rings = [(x + x0, y + by, r) for x, y, r in _rings(m_red, side)]
        red += rings
        when += [(t, x, y) for x, y, _ in rings]
        blue += [(x + x0, y + by, r) for x, y, r in _rings(m_blue, side)]
    places = _places(red)
    if not places or places[0][3] < 3:
        return None
    top = places[0]
    row = sorted(p for p in places if abs(p[1] - top[1]) < 0.3 * top[2] and abs(p[2] - top[2]) < 0.15 * top[2] and p[3] >= max(3, 0.02 * top[3]))
    r = float(np.median([p[2] for p in row]))
    steps = [b[0] - a[0] for a, b in zip(row, row[1:]) if 1.9 * r < b[0] - a[0] < 2.7 * r]
    step = float(np.median(steps)) if steps else PITCH * r
    y = float(np.median([p[1] for p in row]))
    enemy = [(round(row[0][0] + k * step, 1), round(y, 1)) for k in range(SLOTS)]
    mates = _places(blue)
    ally: list[tuple[float, float]] = []
    r_ally = 0.0
    if len(mates) >= 4:
        best = mates[0]
        line = sorted(p for p in mates if abs(p[1] - best[1]) < 0.3 * best[2] and p[1] < y and p[3] >= 0.3 * best[3])[:4]
        if len(line) == 4:
            ally, r_ally = [(round(p[0], 1), round(p[1], 1)) for p in line], float(np.median([p[2] for p in line]))
    # where the number sits: tried on frames that show a dead enemy in the first place
    from ..frames import frame_at
    from .digits import DigitReader

    first = [t for t, x, y in when if np.hypot(x - enemy[0][0], y - enemy[0][1]) < 0.35 * r]
    shots = [frame_at(library.source_path(video_id), t) for t in first[:: max(1, len(first) // 40)][:40]]
    fields = DigitReader().read(shots, [_digit_box(*enemy[0], r, down, tall) for down, tall in NUMBER_AT])
    read_share = [round(float(np.mean([number(f[i]) is not None for f in fields])), 2) for i in range(len(NUMBER_AT))]
    return Rows(enemy, round(r, 1), ally, round(r_ally, 1), NUMBER_AT[int(np.argmax(read_share))], {"enemy": [p[3] for p in row], "ally": [p[3] for p in sorted(mates[:4])], "frames": "one every %g s" % every_s, "number_read": read_share})


def _classes(ident, name: str) -> list[int]:
    """The identifier's classes for a hero: his own, or one for each form of a hero that has several (元流之子)."""
    if name in ident.by_name:
        return [ident.by_name[name]]
    return [i for n, i in ident.by_name.items() if n.startswith(name + "(")]


def _shares(ident, faces: list[np.ndarray], names: list[str]) -> list[list[float]]:
    """For each portrait, how much it looks like each of `names` to the identifier, the shares adding up to one.

    A hero the identifier does not know gets no share.
    """
    import torch

    from ..minimap.identify import _to_tensor

    classes = [_classes(ident, n) for n in names]
    flat = [i for c in classes for i in c]
    if not flat:
        return [[0.0] * len(names) for _ in faces]
    with torch.no_grad():
        p = ident.model(_to_tensor(np.stack(faces), ident.device))[:, flat].softmax(1).tolist()
    out = []
    for row in p:
        at, shares = 0, []
        for c in classes:
            shares.append(sum(row[at : at + len(c)]))
            at += len(c)
        out.append(shares)
    return out


def _face(frame: np.ndarray, x: float, y: float, r: float) -> np.ndarray:
    from ..minimap.identify import CROP
    from ..minimap.synth import crop_avatar

    return crop_avatar(frame, x / frame.shape[1], y / frame.shape[0], 2 * r / frame.shape[1], 2 * r / frame.shape[0], size=CROP)


def _top(frame: np.ndarray, x: float, y: float, r: float) -> np.ndarray:
    """The upper part of a portrait, small and without colour: the part a respawn number never covers."""
    r *= 0.7
    grey = cv2.cvtColor(frame[int(y - r) : int(y + 0.1 * r), int(x - r) : int(x + r)], cv2.COLOR_BGR2GRAY)
    return cv2.resize(grey, (24, 14), interpolation=cv2.INTER_AREA).astype(np.float32)


def _alike(a: np.ndarray, b: np.ndarray) -> float:
    """How alike two pictures are, from -1 to 1, whatever their brightness and contrast."""
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt(float((a * a).sum()) * float((b * b).sum())) + 1e-6))


def _digit_box(cx: float, cy: float, r: float, down: float, tall: float) -> tuple[int, int, int, int]:
    """The field of the number printed on a portrait: `down` radii under its centre, `tall` radii high."""
    h = 1.25 * tall * r
    w = 2.6 * h
    return int(cx - w / 2), int(cy + down * r - h / 2), int(w), int(h)


def read(video_id: str, rows: Rows, fps: float = FPS) -> list[dict]:
    """Every frame of the matches at `fps`: the dead enemies' places from the left, and the teammates' portraits."""
    from ..minimap.identify import Identifier
    from .digits import DigitReader

    vdir = library.video_dir(video_id)
    at = game_axis(json.loads((vdir / "timeline.json").read_text(encoding="utf-8")))
    roster = library.load(video_id).stages["roster"].outputs
    enemies = list(roster["enemy"])
    ident, digits = Identifier(), DigitReader()
    known = [n for n in enemies if _classes(ident, n)]
    e_boxes = [_digit_box(x, y, rows.r_enemy, *rows.number) for x, y in rows.enemy]
    a_boxes = [_digit_box(x, y, rows.r_ally, 0.8, 1.25) for x, y in rows.ally]  # wide enough for where the number sat in each layout seen
    from ..minimap import locate

    mx, my, mside, _ = locate.box_for(video_id)
    out: list[dict] = []
    tops: list[list[np.ndarray]] = []  # for each frame, the upper part of each teammate's portrait
    lit: list[float] = []  # for each frame, how bright the minimap is
    batch: list[tuple[float, float, np.ndarray]] = []

    def flush() -> None:
        frames = [f for _, _, f in batch]
        boxes = e_boxes + a_boxes
        values: list[list[float | None]] = [[] for _ in frames]
        for i in range(0, len(boxes), 4):
            for k, fields in enumerate(digits.read(frames, boxes[i : i + 4])):
                values[k] += [number(ds) for ds in fields]
        faces, whose = [], []
        rec = []
        for k, (t, g, frame) in enumerate(batch):
            red, _ = masks(frame[: int(max(y for _, y in rows.enemy) + 2 * rows.r_enemy)])
            there = [ring_share(red, x, y, rows.r_enemy)[0] >= RING for x, y in rows.enemy]
            n = next((i for i, on in enumerate(there) if not on), SLOTS)  # packed from the left: a ring after a gap is something else that is red
            f: dict = {"t": round(t, 2), "g": round(g, 2), "enemy": [{"s": values[k][i]} for i in range(n)]}
            for i in range(n):
                faces.append(_face(frame, *rows.enemy[i], rows.r_enemy))
                whose.append(f["enemy"][i])
            if rows.ally:
                f["ally"] = []
                for j, (x, y) in enumerate(rows.ally):
                    r = 0.6 * rows.r_ally
                    face = frame[int(y - r) : int(y + r), int(x - r) : int(x + r)].astype(np.int16)
                    f["ally"].append({"s": values[k][SLOTS + j], "colour": round(float((face.max(2) - face.min(2)).mean()), 1)})
                tops.append([_top(frame, x, y, rows.r_ally) for x, y in rows.ally])
                lit.append(float(frame[my : my + mside : 4, mx : mx + mside : 4].max(2).mean()))
            rec.append(f)
        if faces and known:
            for e, p in zip(whose, _shares(ident, faces, known)):
                e["who"] = {n: round(v, 3) for n, v in zip(known, p)}
        out.extend(rec)
        batch.clear()

    for t, frame in read_frames(library.source_path(video_id), fps):
        t = round(t * fps) / fps
        g = at(t)
        if g is None:
            continue
        batch.append((t, g, frame))
        if len(batch) == 32:
            flush()
    if batch:
        flush()
    if rows.ally and out:
        # Panels cover the portraits for seconds at a time, and what is under one is not a
        # reading. Two kinds were met. The big map and a teleport's picture sit on the
        # portraits themselves: a teammate's portrait is the same picture all game, dead or
        # alive, so the row is on screen when most of its places still show theirs. The
        # scoreboard and the shop slide in under the teammates' row, over the dead enemies,
        # and dim the rest of the screen: then every teammate's portrait is darker than usual
        # and so is the minimap (four dead teammates are dark too, but the minimap is not).
        faces = [np.median([t[j] for t in tops], axis=0) for j in range(len(rows.ally))]
        bright = [float(np.median([t[j].mean() for t in tops])) or 1.0 for j in range(len(rows.ally))]
        usual = [float(np.median([f["ally"][j]["colour"] for f in out])) for j in range(len(rows.ally))]
        map_lit = float(np.median(lit)) or 1.0
        for f, top, m in zip(out, tops, lit):
            same = [_alike(top[j], faces[j]) >= SAME for j in range(len(rows.ally))]
            dimmed = max(top[j].mean() / bright[j] for j in range(len(rows.ally))) < DIM and m / map_lit < DIM
            f["on"] = bool(sum(same) >= len(same) - 1 and not dimmed)
            for j, a in enumerate(f["ally"]):  # grey: his own picture, with most of the colour it has through the game gone
                a["grey"] = bool(f["on"] and same[j] and usual[j] > 0 and a.pop("colour") < GREY * usual[j])
                a.pop("colour", None)
    return out


def ally_order(video_id: str, rows: Rows, frames: list[dict], n: int = 40) -> tuple[list[str], dict]:
    """Whose portrait each place of the teammates' row holds.

    The row is not in the order of the loading screen in every video. The identifier looks at
    each place in `n` frames of play in which no teammate is dead, and the four teammates are
    dealt to the four places the way that fits all of them best (one the identifier does not
    know takes the place left over). When that fits badly, or hardly better than another
    way, or the row was not found, the answer is the order of the loading screen, marked as
    the guess it is: `from` says which.
    """
    from ..frames import frame_at
    from ..minimap.identify import Identifier

    roster = library.load(video_id).stages["roster"].outputs
    mates = [h for h in roster["ally"] if h != roster.get("me")]
    guess = {"from": "the loading screen"}
    if not rows.ally or len(mates) != len(rows.ally):
        return mates, guess
    ident = Identifier()
    known = [bool(_classes(ident, m)) for m in mates]
    plain = [f for f in frames if f.get("on") and not any(a["grey"] for a in f["ally"])]
    if sum(known) < len(mates) - 1 or len(plain) < n:
        return mates, guess
    source = library.source_path(video_id)
    looks = []
    for f in plain[:: len(plain) // n][:n]:
        frame = frame_at(source, f["t"])
        looks.append(_shares(ident, [_face(frame, x, y, rows.r_ally) for x, y in rows.ally], mates))
    return deal(looks, mates, known)


def deal(looks: list[list[list[float]]], mates: list[str], known: list[bool]) -> tuple[list[str], dict]:
    """The teammates dealt to the places of their row, from what the identifier made of each place in each look (look x place x teammate)."""
    from itertools import permutations

    guess = {"from": "the loading screen"}
    mean = np.mean(looks, axis=0)  # place x teammate
    ways = sorted(permutations(range(len(mates))), key=lambda order: -sum(mean[j][h] for j, h in enumerate(order)))
    best = ways[0]
    fit = [round(float(mean[j][h]), 2) for j, h in enumerate(best)]
    lead = float(sum(mean[j][h] for j, h in enumerate(best)) - sum(mean[j][h] for j, h in enumerate(ways[1])))
    how = {"fit": fit, "lead": round(lead, 2), "frames": len(looks)}
    if min(v for v, h in zip(fit, best) if known[h]) < 0.3 or lead < 0.3:
        return mates, guess | how
    return [mates[h] for h in best], {"from": "the portraits"} | how


def run(video_id: str) -> dict | None:
    rows = find_rows(video_id)
    if rows is None:
        print(f"{video_id}: no portrait of a dead enemy found beside the minimap")
        return None
    frames = read(video_id, rows)
    allies, how = ally_order(video_id, rows, frames)
    roster = library.load(video_id).stages["roster"].outputs
    out = {"video_id": video_id, "fps": FPS, "rows": asdict(rows), "allies": allies, "allies_from": how, "enemies": list(roster["enemy"]), "frames": frames}
    (library.video_dir(video_id) / STORE).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    dead = [len(f["enemy"]) for f in frames]
    library.mark_stage(library.load(video_id), "deaths", {"fps": FPS}, {"file": STORE, "frames": len(frames), "frames_with_dead_enemies": sum(n > 0 for n in dead), "most_at_once": max(dead, default=0), "allies": allies})
    return out


def main() -> None:
    for vid in sys.argv[1:]:
        out = run(vid)
        if out:
            n = [len(f["enemy"]) for f in out["frames"]]
            print(f"{vid}: {len(n)} frames; dead enemies at once: " + ", ".join(f"{k}: {n.count(k)}" for k in range(SLOTS + 1) if n.count(k)) + f"; rows {out['rows']['enemy'][0]} r {out['rows']['r_enemy']}, teammates {out['allies']} ({out['allies_from']['from']})")


if __name__ == "__main__":
    main()
