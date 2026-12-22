"""Training pictures for the main-view hero detector, labelled by the game's own rule.

    uv run python -m hok.mainview.dataset mine      # pictures with hero bars, from every video and clip
    uv run python -m hok.mainview.dataset measure   # each bar's stripe, for pictures mined before it was kept
    uv run python -m hok.mainview.dataset boxes     # the body under each bar, and so each hero's box
    uv run python -m hok.mainview.dataset export    # a YOLO dataset: images, labels, data.yaml
    uv run python -m hok.mainview.dataset more --weights models/<name>/weights/best.pt   # what a trained detector finds
    uv run python -m hok.mainview.dataset export --more 0.5                               # ... added where the rule has nothing

A hero's label is one box from the top of his health bar to his feet, and one of two classes: `enemy` (a red
bar) or `friendly` (the player's green bar or a teammate's blue one). The bar gives the box's top and sides
exactly (`hok.mainview.bars`); its foot is the lower edge of the thing a segmenter finds under the bar
(`boxes`), or the source's usual drop below the bar when it finds nothing or only a part of him (`labels`).
The foot is therefore the soft edge of a box and the bar the hard one. The bar's colour and the body's own
box are kept beside each label (`found.jsonl`), so the player could be told from his teammates, or a
body-only box exported, without labelling anything again.

A bar the rule finds on one exact place of the glass at separate moments is a drawing of the HUD (the target
panel's red bar) and gets no label (`fixtures`).

A tower's bar and a monster's pass for a hero's where the place of the level badge happens to be dark (a
roof, a rock, a recorder's button). Their stripe is a tenth wider than a hero's, a quarter thinner and has no
ticks: such a bar gets no label (`tower`). Hurt, only the last two are left, and a hero's bar in a blurred
picture looks the same: that cannot be settled (`doubtful`).

A picture is left out when it holds a stripe that may be a hero's bar and could not be settled: an unlabelled
hero teaches the detector that heroes are background.

Sources are the library's videos and the clips `tools/mainview_fetch.py` brought. Whole sources are held out
for validation (`HOLDOUT`), never single pictures: neighbouring pictures of one game are nearly the same picture.
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from .. import frames as F
from ..paths import DATA, VIDEOS
from . import bars as B
from .detector import HEAD, HeroDetector, _iou, _top

OUT = DATA / "datasets" / "mainview_heroes"
CLIPS = OUT / "clips"
FRAMES = OUT / "frames"
FOUND = OUT / "found.jsonl"
CLASSES = ["enemy", "friendly"]
DROP = 0.75  # with no body found: how far below the bar a hero's feet usually are, in bar widths
SHORT = 0.8  # a body that ends above this share of the source's usual drop is a part of the hero, not all of him
FIX_TOL, FIX_GAP = 0.02, 8.0  # one place of the glass: within this share of a bar width; separate moments: seconds apart
FIELD = (0.20, 0.18, 0.80, 0.75)  # the middle of the picture, where the field is and the HUD is not: x0, y0, x1, y1
# A bar that is not a hero's: its stripe is wider than WIDE bar widths, thinner than THIN of the source's own
# stripe, and plain. One that cannot be settled: hurt, plain, thinner than SLIM.
WIDE, THIN, SLIM = 1.045, 0.90, 0.86
THICK = 1.7  # a stripe thicker than this many of the source's own is a panel's, not a hero's
# Held out whole. The player's own tablet game is the device this is for, and the only one of its kind, so its
# last quarter is held out by time instead (`OWN`, `OWN_FROM`).
HOLDOUT = {"pov_d10eb0bf", "teach_cb52dfb6", "pov_d7cb0af0", "clip_Arthur_en", "clip_Nezha_zh", "clip_Diaochan_en", "clip_Marco_Polo_zh", "clip_Ying_en", "clip_Zhuangzi_zh"}
OWN, OWN_FROM = "mine_e9cd63ae", 0.75


def sources() -> list[tuple[str, Path]]:
    out = [(d.name, d / "source.mp4") for d in sorted(VIDEOS.iterdir()) if (d / "source.mp4").exists()]
    out += [(f"clip_{p.parent.name}_{p.stem}", p) for p in sorted(CLIPS.glob("*/*.mp4"))]
    return out


# -- mine ------------------------------------------------------------------


def mine_one(args: tuple[str, str, float, int, int]) -> dict:
    """Go through one video: keep the pictures that show heroes, with their bars."""
    sid, path, fps, cap, seed = args
    src = Path(path)
    rng = random.Random(f"{seed}:{sid}")
    try:
        from .. import library

        dur = library.probe(src).duration_s
    except Exception as e:  # noqa: BLE001  a file that cannot be read is reported, not fatal to the rest
        return {"source": sid, "error": str(e)[:200]}
    probe = [f for _, f in F.read_frames(src, 40.0 / max(dur, 40.0), 0, dur)]
    W = B.calibrate(probe)
    if W is None:
        return {"source": sid, "error": "no bar width: the player's bar was not found"}
    kept: list[tuple[float, np.ndarray, B.Found, int]] = []
    seen = unsure = 0
    for t, f in F.read_frames(src, fps, 0, dur):
        seen += 1
        r = B.find(f, W)
        if r.unsure:
            unsure += 1
            continue
        if not r.bars:
            continue
        enemies = sum(b.team == "enemy" for b in r.bars)
        others = sum(b.team != "self" for b in r.bars)
        if others == 0 and rng.random() > 0.1:
            continue  # the player alone: one in ten is plenty
        kept.append((t, f, r, 2 * enemies + others))
    if len(kept) > cap:  # the fullest pictures first, then by chance
        order = sorted(range(len(kept)), key=lambda i: (-min(kept[i][3], 4), rng.random()))
        kept = [kept[i] for i in sorted(order[:cap])]
    folder = FRAMES / sid
    folder.mkdir(parents=True, exist_ok=True)
    recs = []
    for t, f, r, _ in kept:
        name = f"{sid}_{int(round(t * 1000)):08d}"
        cv2.imwrite(str(folder / f"{name}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 92])
        recs.append({"id": name, "source": sid, "t": round(t, 3), "t_rel": round(t / dur, 4), "W": W, "size": [f.shape[1], f.shape[0]], "bars": [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in asdict(b).items()} for b in r.bars]})
    (folder / "found.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    return {"source": sid, "W": W, "seen": seen, "unsure": unsure, "kept": len(recs), "enemy": sum(b["team"] == "enemy" for r in recs for b in r["bars"]), "ally": sum(b["team"] == "ally" for r in recs for b in r["bars"]), "self": sum(b["team"] == "self" for r in recs for b in r["bars"])}


def mine(fps: float, cap: int, jobs: int, only: list[str] | None, seed: int) -> None:
    todo = [(sid, str(p), fps, cap, seed) for sid, p in sources() if (not only or sid in only) and not (FRAMES / sid / "found.jsonl").exists()]
    print(f"{len(todo)} sources to go through", flush=True)
    with ProcessPoolExecutor(jobs) as pool:
        for res in pool.map(mine_one, todo):
            print(json.dumps(res, ensure_ascii=False), flush=True)
    gather()


def gather() -> list[dict]:
    recs = [json.loads(ln) for f in sorted(FRAMES.glob("*/found.jsonl")) for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
    old = {}
    if FOUND.exists():  # keep the bodies already found
        old = {r["id"]: r for r in (json.loads(ln) for ln in FOUND.read_text(encoding="utf-8").splitlines() if ln.strip())}
    for r in recs:
        if r["id"] in old and "bodies" in old[r["id"]] and len(old[r["id"]]["bodies"]) == len(r["bars"]):
            r["bodies"] = old[r["id"]]["bodies"]
    FOUND.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    print(f"{len(recs)} pictures from {len({r['source'] for r in recs})} sources -> {FOUND}")
    return recs


# -- measure ---------------------------------------------------------------


def _measure_one(r: dict) -> tuple[str, list]:
    hsv = cv2.cvtColor(cv2.imread(str(FRAMES / r["source"] / f"{r['id']}.jpg")), cv2.COLOR_BGR2HSV)
    return r["id"], [B.measure(hsv, b["team"], b["x"], b["y"] + 0.012 * r["W"], r["W"]) for b in r["bars"]]


def measure(jobs: int) -> None:
    """Each bar's stripe (`wide`, `thick`, `ticks`), for the pictures mined before the rule kept them."""
    recs = [json.loads(ln) for ln in FOUND.read_text(encoding="utf-8").splitlines() if ln.strip()]
    todo = [r for r in recs if any("ticks" not in b for b in r["bars"])]
    lost = 0
    with ProcessPoolExecutor(jobs) as pool:
        got = dict(pool.map(_measure_one, todo, chunksize=64))
    for r in todo:
        for b, m in zip(r["bars"], got[r["id"]]):
            lost += m is None
            # a stripe that is not found again (the picture was saved as a JPEG since) is taken as a hero's
            b["wide"], b["thick"], b["ticks"] = (round(m[0], 3), round(m[1], 3), m[2]) if m else (1.0, 1.0, -1)
    FOUND.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in recs), encoding="utf-8")
    print(f"{sum(len(r['bars']) for r in todo)} bars measured on {len(todo)} pictures, {lost} not found again")


def usual_thick(rs: list[dict]) -> float:
    """How thick a hero's stripe is in one source, over the rule's usual: from the player's own bars, which are
    never anything but a hero's."""
    own = [b["thick"] for r in rs for b in r["bars"] if b["team"] == "self" and b.get("ticks", -1) >= 0]
    return float(np.median(own)) if len(own) >= 10 else 1.0


def tower(b: dict, usual: float = 1.0) -> bool:
    """A tower's bar or a monster's that passed for a hero's: wider, thinner, plain."""
    return b["team"] != "self" and b.get("ticks", -1) == 0 and b["wide"] > WIDE and b["thick"] < THIN * usual


def doubtful(b: dict, usual: float = 1.0) -> bool:
    """A hurt bar, thin and plain: a tower's or a monster's, or a hero's in a blurred picture."""
    return b["team"] != "self" and 0 <= b.get("ticks", -1) <= 1 and b["thick"] < SLIM * usual and 0.3 <= b["fill"] < 0.999 and not tower(b, usual)


# -- boxes -----------------------------------------------------------------


def body_under(bar: dict, props: np.ndarray, W: float) -> list[float] | None:
    """The segment that is this bar's hero: of a hero's size, right under the bar's middle and closest below it.

    Closeness decides, not size: a patch of ground a little lower is bigger than a small hero and was taken for
    him. A segmenter also cuts a big hero into parts, so when the closest segment lies inside another that
    fits as well, the outer one is the hero.
    """
    cx, yb = bar["x"] + W / 2, bar["y"] + bar["h"]
    fits: list[tuple[float, list[float]]] = []
    for x0, y0, x1, y1 in props:
        w, h = x1 - x0, y1 - y0
        if not (0.12 * W <= w <= 1.15 * W and 0.15 * W <= h <= 1.25 * W):
            continue
        dx = abs((x0 + x1) / 2 - cx)
        if dx > 0.35 * W or y0 < yb - 0.10 * W or y0 > yb + 0.75 * W or y1 < yb + 0.30 * W or y1 > yb + 1.5 * W:
            continue
        cost = dx / W + 0.8 * max(0.0, y0 - yb) / W
        fits.append((cost, [float(x0), float(y0), float(x1), float(y1)]))
    if not fits:
        return None
    cost, best = min(fits, key=lambda t: t[0])
    area = (best[2] - best[0]) * (best[3] - best[1])
    for c, box in sorted(fits, key=lambda t: -(t[1][2] - t[1][0]) * (t[1][3] - t[1][1])):
        if box is best or c > cost + 0.15:
            continue
        ix = max(0.0, min(box[2], best[2]) - max(box[0], best[0]))
        iy = max(0.0, min(box[3], best[3]) - max(box[1], best[1]))
        if ix * iy >= 0.85 * area:
            return box  # the biggest fitting segment that holds the closest one
    return best


def unit_box(bar: dict, body: list[float] | None, W: float, size: list[int], drop: float = DROP) -> list[float]:
    """A hero's box: his bar (without the badge) and his body, down to his feet. With no body, his feet are
    taken `drop` bar widths under the bar."""
    x0, x1, y0 = bar["x"], bar["x"] + W, bar["y"]
    y1 = bar["y"] + bar["h"] + drop * W
    if body is not None:
        x0, x1, y1 = min(x0, body[0]), max(x1, body[2]), body[3]
    return [max(0.0, x0), max(0.0, y0), min(float(size[0]), x1), min(float(size[1]), y1)]


def boxes(device: str, redo: bool, per_library: int, per_clip: int, seed: int) -> None:
    """Find the body under every bar of the chosen pictures (kept raw, as `bodies`, one for each bar or null)."""
    from ultralytics import FastSAM

    recs = gather()
    keep = chosen(recs, per_library, per_clip, seed)
    todo = [r for r in recs if r["id"] in keep and (redo or "bodies" not in r)]
    print(f"{len(todo)} pictures need bodies", flush=True)
    model = FastSAM("FastSAM-x.pt")
    for i, r in enumerate(todo):
        img = cv2.imread(str(FRAMES / r["source"] / f"{r['id']}.jpg"))
        res = model(img, device=device, imgsz=1280, conf=0.2, iou=0.7, verbose=False)[0]
        props = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
        r["bodies"] = [([round(v, 1) for v in body] if (body := body_under(b, props, r["W"])) else None) for b in r["bars"]]
        if (i + 1) % 500 == 0:
            print(f"  {i + 1} / {len(todo)}", flush=True)
            FOUND.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in recs), encoding="utf-8")
    FOUND.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in recs), encoding="utf-8")
    done = [r for r in recs if "bodies" in r]
    n = sum(len(r["bodies"]) for r in done)
    with_body = sum(1 for r in done for b in r["bodies"] if b)
    print(f"{n} heroes in {len(done)} pictures; a body was found under {with_body} ({with_body / max(n, 1):.0%})")


def _still(points: list[tuple[float, tuple[str, int], float, float, str]], W: float, size: list[int], pictures: int, tol: float) -> set[tuple[str, int]]:
    """Of `points` (time, key, x, y, colour: the left end of a bar's top), the keys of those that are on one
    exact place of the glass (within `tol` bar widths) at three separate moments or more, nearly always in one
    colour, and outside the middle of the picture."""
    w, h = size
    cell: dict[tuple[int, int], list[tuple[float, tuple[str, int], float, float, str]]] = {}
    for q in points:
        cell.setdefault((round(q[2] / (tol * W)), round(q[3] / (tol * W))), []).append(q)
    seen: set[tuple[int, int]] = set()
    out: set[tuple[str, int]] = set()
    for k in sorted(cell, key=lambda k: -len(cell[k])):
        if k in seen:
            continue
        place = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                n = (k[0] + dx, k[1] + dy)
                if n in cell and n not in seen:
                    seen.add(n)
                    place += cell[n]
        cx, cy = (cell[k][0][2] + W / 2) / w, cell[k][0][3] / h
        if FIELD[0] <= cx <= FIELD[2] and FIELD[1] <= cy <= FIELD[3]:
            continue
        ts = sorted(q[0] for q in place)
        moments = 1 + sum(t1 - t0 > FIX_GAP for t0, t1 in zip(ts, ts[1:]))
        teams = [q[4] for q in place]
        if len(place) >= max(4, 0.015 * pictures) and moments >= 3 and max(teams.count(t) for t in set(teams)) >= 0.9 * len(place):
            out |= {q[1] for q in place}
    return out


def fixtures(rs: list[dict]) -> set[tuple[str, int]]:
    """The bars of one source that are drawings of the HUD and not heroes, as (picture id, bar number).

    A hero is not on one exact place of the glass at separate moments of a game. A drawing of the HUD is, and
    always in one colour: the red bar of the target panel at the top, a green battery. The middle of the
    picture is left alone, because the camera follows the player's hero and his bar does stand still there.
    """
    points = [(r["t"], (r["id"], i), b["x"], b["y"], b["team"]) for r in rs for i, b in enumerate(r["bars"])]
    return _still(points, rs[0]["W"], rs[0]["size"], len(rs), FIX_TOL)


def fixtures_more(rs: list[dict]) -> set[tuple[str, int]]:
    """The same for what a detector found (`more`), as (picture id, number in `more`). A detector's box is not
    placed to the pixel as the rule's bar is, so the place is taken three times as wide."""
    points = [(r["t"], (r["id"], j), m["box"][0], m["box"][1], m["side"]) for r in rs for j, m in enumerate(r.get("more", []))]
    return _still(points, rs[0]["W"], rs[0]["size"], len(rs), 3 * FIX_TOL)


def _drop(bar: dict, body: list[float], W: float) -> float:
    return (body[3] - (bar["y"] + bar["h"])) / W


def labels(recs: list[dict], hud: set[tuple[str, int]] | frozenset = frozenset()) -> None:
    """Give every picture its heroes' boxes (`boxes`), from the bars and the bodies found. Bars in `hud` get none,
    nor does a tower's bar (`towers`); `doubt` counts the bars of a picture that could not be settled.

    What the segmenter finds under a bar is often only a part of the hero (his head, his name, a number flying
    up), so a single foot is not to be trusted, but a source's many are: how far the feet are under the bar
    depends on the device and its settings (about one bar width on a phone, under half on the player's tablet)
    and is steady within a source. A body that ends well above the source's usual drop is a part, and the usual
    drop is taken instead. The player's own hero is one hero for a whole source: his drop is the upper quarter
    of what was found for him (parts pull the middle down), used wherever the segmenter found something else.
    """
    by_source: dict[str, list[dict]] = {}
    for r in recs:
        if "bodies" in r:
            by_source.setdefault(r["source"], []).append(r)
    for rs in by_source.values():
        thick = usual_thick(rs)
        drops: dict[bool, list[float]] = {True: [], False: []}
        for r in rs:
            for i, (b, body) in enumerate(zip(r["bars"], r["bodies"])):
                if body and (r["id"], i) not in hud and not tower(b, thick):
                    drops[b["team"] == "self"].append(_drop(b, body, r["W"]))
        usual = float(np.median(drops[False])) if len(drops[False]) >= 20 else DROP
        own = max(float(np.percentile(drops[True], 75)), SHORT * usual) if len(drops[True]) >= 10 else None
        for r in rs:
            out = []
            r["thick"] = thick
            r["towers"] = sum(tower(b, thick) for b in r["bars"])
            r["doubt"] = sum(doubtful(b, thick) for b in r["bars"])
            for i, (b, body) in enumerate(zip(r["bars"], r["bodies"])):
                if (r["id"], i) in hud or tower(b, thick):
                    continue
                drop = usual
                if b["team"] == "self" and own is not None:
                    drop = own
                    if body and abs(_drop(b, body, r["W"]) - own) > 0.3:
                        body = None  # not the player's hero: he is never that much taller or shorter
                elif body and _drop(b, body, r["W"]) < SHORT * usual:
                    body = None  # a part of the hero
                out.append({"side": "enemy" if b["team"] == "enemy" else "friendly", "team": b["team"], "box": [round(v, 1) for v in unit_box(b, body, r["W"], r["size"], drop)], "body": body})
            r["boxes"] = out


def take_more(r: dict, floor: float, hud: set[tuple[str, int]] | frozenset = frozenset(), still: set[tuple[str, int]] | frozenset = frozenset()) -> int:
    """Add to a picture's `boxes` the heroes a detector found (`more`) that the rule has no box for: sure ones
    (`floor`), not on a bar the rule has (a labelled one, or one that is a drawing of the HUD), not on a place
    of the HUD themselves (`still`), not under a stripe that is a tower's or a monster's or cannot be told from
    one (thin and plain, or wide and plain) or is a panel's (far too thick). Returns how many. The rule misses a
    hero whose bar is partly covered or oddly lit, and a hero left without a label teaches the detector that he
    is background."""
    W, thick = r["W"], r.get("thick", 1.0)
    taken = [b["box"] for b in r["boxes"]] + [[b["x"], b["y"], b["x"] + W, b["y"] + W] for i, b in enumerate(r["bars"]) if (r["id"], i) in hud]
    n = 0
    for j, m in enumerate(r.get("more", [])):
        box = m["box"]
        depth = HEAD * (box[2] - box[0])
        if m["conf"] < floor or (r["id"], j) in still:
            continue
        st = m.get("stripe")
        if st and ((st[2] <= 1 and st[1] < THIN * thick) or (st[2] == 0 and st[0] > WIDE) or st[1] > THICK * thick):
            continue
        if any(_iou(box, t) >= 0.2 or _iou(_top(box, depth), _top(t, depth)) >= 0.3 for t in taken):
            continue
        r["boxes"].append({"side": m["side"], "team": "found", "box": box, "body": None})
        taken.append(box)
        n += 1
    return n


def stripe_under(hsv: np.ndarray, m: dict, W: float) -> list | None:
    """The health stripe a detector's box starts with, as [wide, thick, ticks]; None when none is to be seen
    there (a covered bar)."""
    x, y = m["box"][0], m["box"][1] + 0.012 * W
    seen = [g for team in (["enemy"] if m["side"] == "enemy" else ["self", "ally"]) if (g := B.measure(hsv, team, x, y, W, reach=0.1 * W))]
    if not seen:
        return None
    wide, thick, ticks, _, _ = min(seen, key=lambda g: abs(g[3] - x) + abs(g[4] - y))
    return [round(wide, 3), round(thick, 3), ticks]


def more(weights: Path, device: str, per_library: int, per_clip: int, seed: int) -> None:
    """Run a detector trained on the rule's labels over the chosen training pictures and keep all it finds
    beside each (`more`), with the stripe each box starts with: `export --more` then adds the heroes the rule
    missed."""
    recs = [json.loads(ln) for ln in FOUND.read_text(encoding="utf-8").splitlines() if ln.strip()]
    keep = chosen(recs, per_library, per_clip, seed)
    todo = [r for r in recs if r["id"] in keep and split_of(r) == "train"]
    det = HeroDetector(weights, device, conf=0.25)
    for i, r in enumerate(todo):
        img = cv2.imread(str(FRAMES / r["source"] / f"{r['id']}.jpg"))
        r["more"] = [{"side": h.side, "box": [round(v, 1) for v in (h.x0, h.y0, h.x1, h.y1)], "conf": round(h.conf, 3)} for h in det.find(img)]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for m in r["more"]:
            m["stripe"] = stripe_under(hsv, m, r["W"])
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1} / {len(todo)}", flush=True)
    FOUND.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in recs), encoding="utf-8")
    print(f"{sum(len(r['more']) for r in todo)} boxes on {len(todo)} pictures, from {weights}")


# -- export ----------------------------------------------------------------


def split_of(r: dict) -> str:
    if r["source"] in HOLDOUT or (r["source"] == OWN and r["t_rel"] >= OWN_FROM):
        return "val"
    if r["source"] == OWN and r["t_rel"] >= OWN_FROM - 0.01:
        return "skip"  # the seconds beside the held-out part
    return "train"


def chosen(recs: list[dict], per_library: int, per_clip: int, seed: int) -> set[str]:
    """The pictures that go into the dataset: the same number from each source (many games, not many pictures
    of one), those with enemies first. The player's own tablet game is the device this is for: all of it."""
    rng = random.Random(seed)
    keep: set[str] = set()
    for sid in sorted({r["source"] for r in recs}):
        mine_ = [r for r in recs if r["source"] == sid]
        cap = len(mine_) if sid == OWN else per_clip if sid.startswith("clip_") else per_library
        order = sorted(mine_, key=lambda r: (-min(sum(b["team"] == "enemy" for b in r["bars"]), 2), rng.random()))
        keep |= {r["id"] for r in order[:cap]}
    return keep


def export(golden: Path | None, per_library: int, per_clip: int, seed: int, floor: float | None = None) -> None:
    recs = [json.loads(ln) for ln in FOUND.read_text(encoding="utf-8").splitlines() if ln.strip()]
    hud: set[tuple[str, int]] = set()
    for sid in sorted({r["source"] for r in recs}):  # from all of a source's pictures, not only the chosen
        hud |= fixtures([r for r in recs if r["source"] == sid])
    keep = chosen(recs, per_library, per_clip, seed)
    recs = [r for r in recs if r["id"] in keep]
    missing = sum("bodies" not in r for r in recs)
    if missing:
        raise SystemExit(f"{missing} chosen pictures have no bodies yet: run `boxes` with the same --per-library, --per-clip and --seed")
    if any("ticks" not in b for r in recs for b in r["bars"]):
        raise SystemExit("some bars have no stripe measured: run `measure`")
    labels(recs, hud)
    print(f"{len(hud)} bars are drawings of the HUD and get no label")
    print(f"{sum(r['towers'] for r in recs)} bars are a tower's or a monster's and get no label; {sum(r['doubt'] > 0 for r in recs)} pictures hold a bar that cannot be settled and are left out")
    if floor is not None:  # the heroes the rule missed and a detector found (`more`)
        still: set[tuple[str, int]] = set()
        for sid in sorted({r["source"] for r in recs}):
            still |= fixtures_more([r for r in recs if r["source"] == sid])
        added = sum(take_more(r, floor, hud, still) for r in recs if "boxes" in r and not r["doubt"] and split_of(r) == "train")
        print(f"{added} heroes the rule missed are added from a detector's answer ({len(still)} of its boxes are on the HUD)")
    near: dict[str, list[float]] = {}
    if golden and golden.exists():  # pictures checked by hand are for scoring only, and their neighbours too
        for g in json.loads(golden.read_text(encoding="utf-8")):
            near.setdefault(g["source"], []).append(g["t"])
    count = {"train": 0, "val": 0}
    heroes = {"train": [0, 0], "val": [0, 0]}
    for part in ("train", "val"):
        for kind in ("images", "labels"):
            d = OUT / kind / part
            d.mkdir(parents=True, exist_ok=True)
            for old in d.iterdir():
                old.unlink()
    for r in recs:
        part = split_of(r)
        if part == "skip" or "boxes" not in r or r["doubt"]:
            continue
        if part == "train" and any(abs(r["t"] - t) <= 1.0 for t in near.get(r["source"], [])):
            continue
        w, h = r["size"]
        lines = []
        for b in r["boxes"]:
            x0, y0, x1, y1 = b["box"]
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            c = CLASSES.index(b["side"])
            heroes[part][c] += 1
            lines.append(f"{c} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
        link = OUT / "images" / part / f"{r['id']}.jpg"
        link.symlink_to(FRAMES / r["source"] / f"{r['id']}.jpg")
        (OUT / "labels" / part / f"{r['id']}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        count[part] += 1
    (OUT / "data.yaml").write_text(f"path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)), encoding="utf-8")
    print(f"train: {count['train']} pictures, {heroes['train'][0]} enemy, {heroes['train'][1]} friendly | val: {count['val']} pictures, {heroes['val'][0]} enemy, {heroes['val'][1]} friendly")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mine")
    m.add_argument("--fps", type=float, default=1.0)
    m.add_argument("--cap", type=int, default=450, help="the most pictures kept from one source")
    m.add_argument("--jobs", type=int, default=6)
    m.add_argument("--only", nargs="*")
    m.add_argument("--seed", type=int, default=0)
    sub.add_parser("measure").add_argument("--jobs", type=int, default=8)
    b = sub.add_parser("boxes")
    b.add_argument("--device", default="mps")
    b.add_argument("--redo", action="store_true")
    e = sub.add_parser("export")
    e.add_argument("--golden", type=Path, default=DATA / "golden" / "mainview" / "frames.json")
    e.add_argument("--more", type=float, default=None, metavar="CONF", help="add the heroes a detector found (`more`) that are at least this sure")
    x = sub.add_parser("more")
    x.add_argument("--weights", type=Path, required=True)
    x.add_argument("--device", default="mps")
    for q in (b, e, x):
        q.add_argument("--per-library", type=int, default=160, help="the most pictures taken from one library video")
        q.add_argument("--per-clip", type=int, default=60, help="the most pictures taken from one fetched clip")
        q.add_argument("--seed", type=int, default=0)
    sub.add_parser("gather")
    a = ap.parse_args()
    if a.cmd == "mine":
        mine(a.fps, a.cap, a.jobs, a.only, a.seed)
    elif a.cmd == "measure":
        measure(a.jobs)
    elif a.cmd == "boxes":
        boxes(a.device, a.redo, a.per_library, a.per_clip, a.seed)
    elif a.cmd == "export":
        export(a.golden, a.per_library, a.per_clip, a.seed, a.more)
    elif a.cmd == "more":
        more(a.weights, a.device, a.per_library, a.per_clip, a.seed)
    else:
        gather()


if __name__ == "__main__":
    main()
