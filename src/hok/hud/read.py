"""Read the always-on HUD numbers of a whole video and fit its timeline.

    uv run python -m hok.hud.read <video_id> [--fps 2]

Writes two files into the video's folder:

- `hud.json`: one record per sampled frame with the clock, score, K/D/A and gold as read
  (each with the reader's confidence, or null when the field was not readable), and the
  same values after cleaning.
- `timeline.json`: how video time maps to game time. The clock shows whole seconds, so
  within one stretch of play `video time - clock` stays inside one second; a jump means a
  cut, a pause or a new match. Everything else in the pipeline is keyed to game time
  through this file.

Cleaning uses only what the game guarantees: the clock advances with the video, and
kills, deaths and assists never go down. Gold moves both ways, so there only a reading
that stands apart from both its neighbours is dropped.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import library
from ..frames import Box, read_frames
from .digits import WEIGHTS, Digit, DigitReader
from .layout import Layout, layout_for

FIELDS = ("clock", "score", "kda", "gold")
# The gold counter is read only while it is on screen and the reader is sure of every digit. The shop lies over it
# as a see-through panel: the counter shows through dimmed, and while the shop turns a page a stale picture of the
# screen shows through instead (a game of 2026-12-17: 50, 850, 50, 300, 0, 300, 5, 25, 825 in six seconds while the
# counter stood at 25, which the income sum took for 2 170 earned before the first minion).
GOLD_SURE = 0.8  # a gold reading with a digit less sure than this is no reading: in that game 10 of the 12 such were under the shop; in eleven other games 0 to 1.7 % of the readings are
BAG_LIT = 0.05  # the counter is on screen when its money bag is: this share of the bag's box is gold-coloured (four games: 0.27 to 0.50 with the counter in the open, 0.00 under a panel; one game had 80 readings between, 0.02 to 0.15, all of them right)


@dataclass
class Reading:
    v: object | None  # clock: seconds; score: [ally, enemy]; kda: [k, d, a]; gold: int
    conf: float


def _number(ds: list[Digit]) -> int:
    return int("".join(str(d.d) for d in ds))


def _groups(ds: list[Digit], gap_k: float) -> list[list[Digit]]:
    """Split digits into numbers: a new number starts where the space between two boxes exceeds gap_k digit heights."""
    out: list[list[Digit]] = []
    for d in ds:
        if out and (d.x - d.w / 2) - (out[-1][-1].x + out[-1][-1].w / 2) <= gap_k * max(d.h, out[-1][-1].h):
            out[-1].append(d)
        else:
            out.append([d])
    return out


def parse_clock(ds: list[Digit]) -> Reading:
    if len(ds) != 4:
        return Reading(None, 0.0)
    mm, ss = ds[0].d * 10 + ds[1].d, ds[2].d * 10 + ds[3].d
    if ss > 59:
        return Reading(None, 0.0)
    return Reading(mm * 60 + ss, min(d.conf for d in ds))


def parse_score(ds: list[Digit], box: Box) -> Reading:
    """Own kills left of the "vs", enemy kills right of it; the field is centred on the "vs"."""
    mid = box[0] + box[2] / 2
    left, right = [d for d in ds if d.x < mid], [d for d in ds if d.x >= mid]
    if not left or not right or len(left) > 2 or len(right) > 2:
        return Reading(None, 0.0)
    return Reading([_number(left), _number(right)], min(d.conf for d in ds))


def parse_kda(ds: list[Digit]) -> Reading:
    groups = _groups(ds, gap_k=0.45)  # an icon sits between the numbers, so the spaces between them are wide
    if len(groups) != 3 or any(len(g) > 2 for g in groups):
        return Reading(None, 0.0)
    return Reading([_number(g) for g in groups], min(d.conf for d in ds))


def parse_gold(ds: list[Digit]) -> Reading:
    if not ds or len(ds) > 5 or len(_groups(ds, gap_k=0.6)) != 1:
        return Reading(None, 0.0)
    return Reading(_number(ds), min(d.conf for d in ds))


def gold_shown(frame: np.ndarray, box: Box) -> bool:
    """Whether the gold counter is on screen and not under a panel: the money bag printed over the number is gold."""
    x, y, w, h = box
    cx = x + w / 2
    bag = frame[max(int(y - 1.15 * h), 0) : max(int(y - 0.05 * h), 1), max(int(cx - 0.55 * h), 0) : int(cx + 0.55 * h)].astype(int)
    if not bag.size:
        return False
    b, g, r = bag[..., 0], bag[..., 1], bag[..., 2]
    return float(((np.minimum(r, g) - b > 50) & (r > 150)).mean()) >= BAG_LIT


def parse(fields: dict[str, list[Digit]], layout: Layout, frame: np.ndarray | None = None) -> dict[str, Reading]:
    """What the digits of one picture say. With the picture itself, gold read under a panel is not a reading."""
    out = {"clock": parse_clock(fields["clock"]), "score": parse_score(fields["score"], layout.score), "kda": parse_kda(fields["kda"])}
    gold = parse_gold(fields["gold"]) if "gold" in fields else Reading(None, 0.0)
    if gold.v is not None and (gold.conf < GOLD_SURE or (frame is not None and not gold_shown(frame, layout.gold))):
        gold = Reading(None, 0.0)
    out["gold"] = gold
    return out


def read_video(video_id: str, fps: float = 2.0, reader: DigitReader | None = None, batch: int = 32) -> list[dict]:
    """One record per sampled frame: {"t": video seconds, field: {"v": value, "conf": c}}."""
    layout = layout_for(video_id)
    reader = reader or DigitReader()
    names = list(layout.boxes())
    boxes = [layout.boxes()[n] for n in names]
    records: list[dict] = []
    pending: list[tuple[float, np.ndarray]] = []

    def flush() -> None:
        for (t, frame), per_field in zip(pending, reader.read([f for _, f in pending], boxes)):
            got = parse(dict(zip(names, per_field)), layout, frame)
            records.append({"t": round(t, 3)} | {k: {"v": r.v, "conf": round(r.conf, 3)} for k, r in got.items()})
        pending.clear()

    for t, frame in read_frames(library.source_path(video_id), fps):
        pending.append((t, frame))
        if len(pending) == batch:
            flush()
    if pending:
        flush()
    return records


# ---- timeline ----


MAX_RATE = 4.0  # a clock that runs more than four times faster than the video has been cut, not sped up
FROZEN_S = 3.0  # one clock value on screen this long is a picture standing still, at any playback speed down to a third


def _steady(a: tuple[float, int], b: tuple[float, int]) -> bool:
    """Can reading `b` follow reading `a` with no cut between them? The clock never goes back and never leaps."""
    return 0 <= b[1] - a[1] <= MAX_RATE * (b[0] - a[0]) + 1


def _running(piece: list[tuple[float, int]], fps: float) -> dict:
    """One uncut stretch as a segment: real time if every reading fits one start, else the clock's own steps."""
    seg = {"video_start": piece[0][0], "video_end": piece[-1][0], "clock_start": piece[0][1], "clock_end": piece[-1][1], "samples": len(piece)}
    # The clock shows floor(t - start), so a true t - clock lies in [start, start + 1): the start is
    # between the largest one minus 1 and the smallest one. Misreads sit outside that band, so
    # only values that many samples share are used.
    vals, counts = np.unique(np.round([t - c for t, c in piece], 3), return_counts=True)
    common = vals[counts >= max(2, 0.05 * len(piece))]
    common = common if len(common) else vals
    lo, hi = float(common.max() - 1), float(common.min())
    start = (lo + hi) / 2
    agree = float(np.mean([int(np.floor(t - start + 1e-6)) == c or int(np.floor(t - start - 1e-6)) == c for t, c in piece]))
    if agree >= 0.95 and hi - lo >= -1.0 / fps:
        return seg | {"offset_s": round(start, 3), "offset_err_s": round(abs(hi - lo) / 2, 3), "agree": round(agree, 4)}
    # Played faster or slower than real time (teaching videos are often sped up, and not evenly).
    # No rate is assumed: each time the clock steps to a new second the game time is that second,
    # and between two steps it is read off the straight line through them.
    knots = [(piece[0][0], piece[0][1] + 0.5)]
    for (t0, c0), (t1, c1) in zip(piece, piece[1:]):
        if c1 == c0 + 1:
            knots.append(((t0 + t1) / 2, float(c1)))
        elif c1 > c0 + 1:  # more than one second went by between two readings: only the reading itself is known
            knots.append((t1, c1 + 0.5))
    knots.append((piece[-1][0] + 1e-3, max(piece[-1][1] + 0.5, knots[-1][1])))
    knots = [k for i, k in enumerate(knots) if i == 0 or (k[0] > knots[i - 1][0] and k[1] >= knots[i - 1][1])]
    rate = (piece[-1][1] - piece[0][1]) / max(piece[-1][0] - piece[0][0], 1e-6)
    near = float(np.mean([abs(float(np.interp(t, [k[0] for k in knots], [k[1] for k in knots])) - (c + 0.5)) <= 1.0 for t, c in piece]))
    return seg | {"knots": [[round(t, 3), round(g, 3)] for t, g in knots], "rate": round(rate, 3), "agree": round(near, 4)}


def fit_timeline(records: list[dict], fps: float) -> dict:
    """Stretches of video in which the clock runs on without a cut, grouped into matches.

    A stretch is one of three kinds: real time (one `offset_s`: game time is video time minus
    it), a picture standing still (`frozen`, one clock value), or played at another speed
    (`knots`: pairs of video time and game time to read between).
    """
    pts = [(r["t"], r["clock"]["v"]) for r in records if r["clock"]["v"] is not None]
    runs: list[list[tuple[float, int]]] = []
    cur: list[tuple[float, int]] = []
    strays: list[tuple[float, int]] = []
    for p in pts:
        if not cur:
            cur.append(p)
        elif _steady(cur[-1], p):
            cur.append(p)
            strays.clear()
        elif len(cur) >= 2 and not strays and p[1] < cur[-1][1] and _steady(cur[-2], p):
            cur[-1] = p  # the reading before this one ran ahead of the clock: a misread that happened to look possible
        else:
            strays.append(p)  # a misread, unless the next samples agree with it
            last = strays[-3:]  # only the latest: a misread just before a cut must not hold up the stretch after it
            if len(last) == 3 and _steady(last[0], last[1]) and _steady(last[1], last[2]):
                runs.append(cur)
                cur = list(last)
                strays.clear()
    runs.append(cur)

    segments: list[dict] = []
    for run in runs:
        # A paused or frozen picture (a coach stopping to explain) shows one clock value while the
        # video runs on. It is a stretch of its own, with every sample that shows that value.
        i, piece = 0, []
        while i < len(run):
            j = i
            while j + 1 < len(run) and run[j + 1][1] == run[i][1]:
                j += 1
            if run[j][0] - run[i][0] >= FROZEN_S:
                if len(piece) >= 3:
                    segments.append(_running(piece, fps))
                piece = []
                segments.append({"frozen": True, "video_start": run[i][0], "video_end": run[j][0], "clock_start": run[i][1], "clock_end": run[i][1], "clock_s": run[i][1], "samples": j - i + 1})
            else:
                piece.extend(run[i : j + 1])
            i = j + 1
        if len(piece) >= 3:
            segments.append(_running(piece, fps))

    matches: list[dict] = []
    for seg in segments:
        new_match = not matches or seg["clock_start"] < matches[-1]["segments"][-1]["clock_end"] - 5
        if new_match:
            matches.append({"match": len(matches) + 1, "segments": []})
        matches[-1]["segments"].append(seg)
    for m in matches:
        running = [g for g in m["segments"] if not g.get("frozen")]
        first = running[0] if running else None
        # where the clock would read 0:00: the offset of a real-time stretch, or the line of a sped-up one carried back
        m["game_start_video_s"] = None if first is None else first["offset_s"] if "offset_s" in first else round(first["video_start"] - first["clock_start"] / max(first["rate"], 0.25), 2)
        m["last_clock_s"] = m["segments"][-1]["clock_end"]
        m["frozen_s"] = round(sum(g["video_end"] - g["video_start"] for g in m["segments"] if g.get("frozen")), 1)
    used = sum(s["samples"] for s in segments)
    return {"sample_fps": fps, "frames": len(records), "clock_read": len(pts), "clock_on_timeline": used, "matches": matches}


def game_time(timeline: dict, t: float) -> tuple[int, float] | None:
    """(match number, game seconds) at video time `t`, or None outside every fitted stretch."""
    for slack in (0.0, 1.0):  # inside a stretch first, then just beside one
        for m in timeline["matches"]:
            for s in m["segments"]:
                if s["video_start"] - slack <= t <= s["video_end"] + slack:
                    if s.get("frozen"):
                        return m["match"], float(s["clock_s"])
                    if "knots" in s:
                        return m["match"], float(np.interp(t, [k[0] for k in s["knots"]], [k[1] for k in s["knots"]]))
                    return m["match"], t - s["offset_s"]
    return None


# ---- cleaning ----


def _never_down(values: list[tuple[int, ...] | None]) -> list[tuple[int, ...] | None]:
    """Clean a count that can only grow (kills, K/D/A).

    Runs of equal readings are kept or dropped so that what is kept never goes down in any
    part and as many frames as possible are kept. A misread, however long it lasts, is
    out of order with the frames after it and loses to them; the value then holds until
    the next kept run.
    """
    runs: list[list] = []  # [value, weight, first index]
    for i, v in enumerate(values):
        if v is None:
            continue
        if runs and runs[-1][0] == v:
            runs[-1][1] += 1
        else:
            runs.append([v, 1, i])
    if not runs:
        return [None] * len(values)
    best = [r[1] for r in runs]
    prev = [-1] * len(runs)
    for i, (v, w, _) in enumerate(runs):
        for j in range(i):
            if best[j] + w > best[i] and all(a <= b for a, b in zip(runs[j][0], v)):
                best[i], prev[i] = best[j] + w, j
    keep = []
    i = max(range(len(runs)), key=best.__getitem__)
    while i >= 0:
        keep.append(runs[i])
        i = prev[i]
    out: list[tuple[int, ...] | None] = [None] * len(values)
    for (v, _, first), nxt in zip(keep[::-1], keep[::-1][1:] + [[None, 0, len(values)]]):
        out[first : nxt[2]] = [v] * (nxt[2] - first)
    return out


def _one_digit_off(read: int, true: int) -> bool:
    """Is `read` what `true` looks like with one digit lost or one digit misread?"""
    a, b = str(read), str(true)
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    return len(a) + 1 == len(b) and any(b[:i] + b[i + 1 :] == a for i in range(len(b)))


def _no_spikes(values: list[int | None], jump: int = 40) -> list[int | None]:
    """Drop gold readings that are a digit slip.

    Gold really does jump and fall back within a second (a kill, then a purchase), so
    standing apart from the neighbours is not enough. A reading is dropped when the
    readings before and after it agree with each other and it is one of the values
    between them with a digit lost or misread: 346, 34, 352 or 632, 535, 638. The most
    common case is the video itself: when the tens digit turns over (59 to 62) the encoder
    can leave the old digit on screen for a second, and the frame really shows 52.
    """
    out = list(values)
    for _ in range(4):  # dropping one slip can expose the next one beside it
        idx = [i for i, v in enumerate(out) if v is not None]
        dropped = False
        for width in (1, 2, 3):
            for k in range(1, len(idx) - width):
                before, after = out[idx[k - 1]], out[idx[k + width]]
                inside = [out[idx[k + m]] for m in range(width)]
                if before is None or after is None or None in inside:
                    continue  # already dropped in this pass
                if abs(after - before) > jump or any(min(before, after) <= v <= max(before, after) for v in inside):
                    continue
                around = range(max(min(before, after) - 3, 0), max(before, after) + 4)
                if all(any(_one_digit_off(v, x) for x in around) for v in inside):
                    for m in range(width):
                        out[idx[k + m]] = None
                    dropped = True
        if not dropped:
            break
    # A panel over the right end of the number hides its last digit for as long as it is open
    # (the scoreboard, where gold sits at the left edge beside it): 233 reads 23 until it closes.
    # Gold earns every second, so it cannot stand at a tenth of itself and then be whole again.
    idx = [i for i, v in enumerate(out) if v is not None]
    k = 1
    while k < len(idx) - 1:
        before, end = out[idx[k - 1]], k
        while end < len(idx) - 1 and end - k < 60 and before >= 100 and out[idx[end]] * 5 < before:
            end += 1
        after = out[idx[end]]
        if end > k and before - 3 <= after <= before + jump + 3 * (end - k) and any(all((before - 3) // div <= out[idx[m]] <= (after + 3) // div for m in range(k, end)) for div in (10, 100)):
            for m in range(k, end):
                out[idx[m]] = None
            k = end
        k += 1
    return out


def clean(records: list[dict], timeline: dict) -> list[dict]:
    """Add to each record, under "clean": the match, the game time, and score, K/D/A and gold with misreads removed."""
    where = [game_time(timeline, r["t"]) for r in records]
    cleaned: dict[str, list] = {k: [None] * len(records) for k in ("score", "kda", "gold")}
    for m in timeline["matches"]:
        idx = [i for i, w in enumerate(where) if w and w[0] == m["match"]]
        for k in ("score", "kda"):
            for i, v in zip(idx, _never_down([tuple(records[i][k]["v"]) if records[i][k]["v"] is not None else None for i in idx])):
                cleaned[k][i] = list(v) if v is not None else None
        for i, v in zip(idx, _no_spikes([records[i]["gold"]["v"] for i in idx])):
            cleaned["gold"][i] = v
    out = []
    for i, r in enumerate(records):
        c = {"match": where[i][0] if where[i] else None, "game_s": round(where[i][1], 2) if where[i] else None}
        out.append(r | {"clean": c | {k: cleaned[k][i] for k in cleaned}})
    return out


def changes(records: list[dict]) -> list[dict]:
    """Every step of the cleaned score and K/D/A: the kills, deaths and assists of the match, with their times."""
    out = []
    last: dict[tuple, object] = {}
    for r in records:
        c = r["clean"]
        if c["match"] is None:
            continue
        for k in ("score", "kda"):
            key = (c["match"], k)
            if c[k] is not None and key in last and c[k] != last[key]:
                out.append({"match": c["match"], "t": r["t"], "game_s": c["game_s"], "field": k, "from": last[key], "to": c[k]})
            if c[k] is not None:
                last[key] = c[k]
    return out


def run(video_id: str, fps: float = 2.0, weights: Path = WEIGHTS, refit: bool = False) -> dict:
    """Read a video, or with `refit` take the stored raw readings, then fit the timeline and clean."""
    stored = library.video_dir(video_id) / "hud.json"
    if refit and stored.exists():
        old = json.loads(stored.read_text(encoding="utf-8"))
        fps = old["fps"]
        records = [{k: v for k, v in r.items() if k != "clean"} for r in old["frames"]]
    else:
        records = read_video(video_id, fps, DigitReader(weights))
    timeline = fit_timeline(records, fps)
    records = clean(records, timeline)
    vdir = library.video_dir(video_id)
    steps = changes(records)
    (vdir / "hud.json").write_text(json.dumps({"video_id": video_id, "fps": fps, "changes": steps, "frames": records}, ensure_ascii=False), encoding="utf-8")
    (vdir / "timeline.json").write_text(json.dumps({"video_id": video_id} | timeline, ensure_ascii=False, indent=1), encoding="utf-8")
    meta = library.load(video_id)
    rate = {k: round(float(np.mean([r[k]["v"] is not None for r in records if r["clean"]["match"]] or [0])), 3) for k in FIELDS}
    params = meta.stages["hud_read"].params if refit and "hud_read" in meta.stages else {"fps": fps, "weights": weights.parent.parent.name}
    library.mark_stage(meta, "hud_read", params, {"hud": "hud.json", "timeline": "timeline.json", "matches": len(timeline["matches"]), "read_rate_in_game": rate})
    return {"timeline": timeline, "read_rate_in_game": rate, "records": records, "changes": steps}


def _clock(s: float) -> str:
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_id")
    ap.add_argument("--fps", type=float, default=2.0, help="frames read per second of video")
    ap.add_argument("--weights", type=Path, default=WEIGHTS, help="digit model")
    ap.add_argument("--refit", action="store_true", help="keep the stored readings; only fit the timeline and clean again")
    args = ap.parse_args()
    res = run(args.video_id, args.fps, args.weights, args.refit)
    tl = res["timeline"]
    print(f"{args.video_id}: {tl['frames']} frames, clock read in {tl['clock_read']}, {tl['clock_on_timeline']} of those on the timeline")
    for m in tl["matches"]:
        began = "only a frozen picture of it is shown" if m["game_start_video_s"] is None else f"starts at video {m['game_start_video_s']:.1f} s"
        print(f"  match {m['match']}: {began}, clock reaches {_clock(m['last_clock_s'])}" + (f", picture frozen for {m['frozen_s']:.0f} s in all" if m["frozen_s"] else ""))
        for s in m["segments"]:
            if s.get("frozen"):
                print(f"    video {s['video_start']:.1f}-{s['video_end']:.1f} s = game {_clock(s['clock_s'])}, frozen picture")
                continue
            how = f"offset {s['offset_s']:.2f} ± {s['offset_err_s']:.2f} s" if "offset_s" in s else f"played at about {s['rate']:.2f} times real speed"
            print(f"    video {s['video_start']:.1f}-{s['video_end']:.1f} s = game {_clock(s['clock_start'])}-{_clock(s['clock_end'])}  ({how}, {s['samples']} clock readings, {s['agree']:.1%} of them on the line)")
    print("  read rate while in a match:", res["read_rate_in_game"])
    for m in tl["matches"]:
        last = [r["clean"] for r in res["records"] if r["clean"]["match"] == m["match"]]
        score = next((c["score"] for c in last[::-1] if c["score"]), None)
        kda = next((c["kda"] for c in last[::-1] if c["kda"]), None)
        steps = [s for s in res["changes"] if s["match"] == m["match"]]
        print(f"  match {m['match']} ends at score {score}, K/D/A {kda}; {sum(s['field'] == 'score' for s in steps)} score steps, {sum(s['field'] == 'kda' for s in steps)} K/D/A steps")


if __name__ == "__main__":
    main()
