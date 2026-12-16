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


def parse(fields: dict[str, list[Digit]], layout: Layout) -> dict[str, Reading]:
    out = {"clock": parse_clock(fields["clock"]), "score": parse_score(fields["score"], layout.score), "kda": parse_kda(fields["kda"])}
    out["gold"] = parse_gold(fields["gold"]) if "gold" in fields else Reading(None, 0.0)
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
        for (t, _), per_field in zip(pending, reader.read([f for _, f in pending], boxes)):
            got = parse(dict(zip(names, per_field)), layout)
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


def fit_timeline(records: list[dict], fps: float) -> dict:
    """Stretches of video where `video time - clock` holds still, grouped into matches."""
    pts = [(r["t"], r["clock"]["v"]) for r in records if r["clock"]["v"] is not None]
    segments: list[dict] = []
    cur: list[tuple[float, int]] = []

    def close() -> None:
        if len(cur) >= 3:
            # The clock shows floor(t - start), so a true t - clock lies in [start, start + 1): the start is
            # between the largest one minus 1 and the smallest one. Misreads sit outside that band, so
            # only values that many samples share are used.
            vals, counts = np.unique(np.round([t - c for t, c in cur], 3), return_counts=True)
            common = vals[counts >= max(2, 0.05 * len(cur))]
            common = common if len(common) else vals
            lo, hi = float(common.max() - 1), float(common.min())
            start = (lo + hi) / 2
            agree = float(np.mean([int(np.floor(t - start + 1e-6)) == c or int(np.floor(t - start - 1e-6)) == c for t, c in cur]))
            segments.append({"video_start": cur[0][0], "video_end": cur[-1][0], "clock_start": cur[0][1], "clock_end": cur[-1][1], "offset_s": round(start, 3), "offset_err_s": round(abs(hi - lo) / 2, 3), "samples": len(cur), "agree": round(agree, 4)})
        cur.clear()

    strays: list[tuple[float, int]] = []
    for t, c in pts:
        if not cur:
            cur.append((t, c))
            continue
        off = float(np.median([a - b for a, b in cur[-9:]]))
        if abs((t - c) - off) <= 1.0 + 1.0 / fps:
            cur.append((t, c))
            strays.clear()
        else:
            strays.append((t, c))  # a misread, unless the next samples agree with it
            if len(strays) >= 3 and max(a - b for a, b in strays) - min(a - b for a, b in strays) <= 1.0 + 1.0 / fps:
                close()
                cur.extend(strays)
                strays.clear()
    close()

    # A paused or frozen picture (a coach stopping to explain) shows one clock value while the
    # video runs on; the loop above cuts it into short pieces that each hold a single value.
    merged: list[dict] = []
    for seg in segments:
        still = seg["clock_start"] == seg["clock_end"] and seg["video_end"] - seg["video_start"] >= 1.5
        if still and merged and merged[-1].get("frozen") and merged[-1]["clock_s"] == seg["clock_start"] and seg["video_start"] - merged[-1]["video_end"] <= 2.0:
            merged[-1]["video_end"] = seg["video_end"]
            merged[-1]["samples"] += seg["samples"]
        elif still:
            merged.append({"frozen": True, "video_start": seg["video_start"], "video_end": seg["video_end"], "clock_start": seg["clock_start"], "clock_end": seg["clock_end"], "clock_s": seg["clock_start"], "samples": seg["samples"]})
        else:
            merged.append(seg)
    segments = merged
    # The pieces start a few samples late and end a few early (the running stretch on either side
    # tolerates them), so a frozen stretch is widened to every neighbouring sample showing its value.
    for i, seg in enumerate(segments):
        if not seg.get("frozen"):
            continue
        same = [t for t, c in pts if c == seg["clock_s"]]
        while (before := [t for t in same if seg["video_start"] - 2.0 <= t < seg["video_start"]]):
            seg["video_start"] = min(before)
        while (after := [t for t in same if seg["video_end"] < t <= seg["video_end"] + 2.0]):
            seg["video_end"] = max(after)
        if i > 0 and not segments[i - 1].get("frozen"):
            segments[i - 1]["video_end"] = min(segments[i - 1]["video_end"], seg["video_start"] - 1.0 / fps)
        if i + 1 < len(segments) and not segments[i + 1].get("frozen"):
            segments[i + 1]["video_start"] = max(segments[i + 1]["video_start"], seg["video_end"] + 1.0 / fps)

    matches: list[dict] = []
    for seg in segments:
        new_match = not matches or seg["clock_start"] < matches[-1]["segments"][-1]["clock_end"] - 5
        if new_match:
            matches.append({"match": len(matches) + 1, "segments": []})
        matches[-1]["segments"].append(seg)
    for m in matches:
        running = [g for g in m["segments"] if not g.get("frozen")]
        m["game_start_video_s"] = running[0]["offset_s"] if running else None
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
                    return m["match"], float(s["clock_s"]) if s.get("frozen") else t - s["offset_s"]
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
        print(f"  match {m['match']}: starts at video {m['game_start_video_s']:.1f} s, clock reaches {_clock(m['last_clock_s'])}" + (f", picture frozen for {m['frozen_s']:.0f} s in all" if m["frozen_s"] else ""))
        for s in m["segments"]:
            if s.get("frozen"):
                print(f"    video {s['video_start']:.1f}-{s['video_end']:.1f} s = game {_clock(s['clock_s'])}, frozen picture")
                continue
            print(f"    video {s['video_start']:.1f}-{s['video_end']:.1f} s = game {_clock(s['clock_start'])}-{_clock(s['clock_end'])}  (offset {s['offset_s']:.2f} ± {s['offset_err_s']:.2f} s, {s['samples']} clock readings, {s['agree']:.1%} of them on the line)")
    print("  read rate while in a match:", res["read_rate_in_game"])
    for m in tl["matches"]:
        last = [r["clean"] for r in res["records"] if r["clean"]["match"] == m["match"]]
        score = next((c["score"] for c in last[::-1] if c["score"]), None)
        kda = next((c["kda"] for c in last[::-1] if c["kda"]), None)
        steps = [s for s in res["changes"] if s["match"] == m["match"]]
        print(f"  match {m['match']} ends at score {score}, K/D/A {kda}; {sum(s['field'] == 'score' for s in steps)} score steps, {sum(s['field'] == 'kda' for s in steps)} K/D/A steps")


if __name__ == "__main__":
    main()
