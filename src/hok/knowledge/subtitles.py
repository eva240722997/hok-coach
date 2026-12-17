"""What a coach says, read from the subtitles burned into a teaching video.

Chinese teaching videos carry their words as a line of text low on the picture. Read
with on-device text recognition, that line gives the exact characters for hero names
and jargon, which speech recognition tends to get wrong. Where the line sits differs
from video to video, so it is found first:

1. Frames spread over the video are read whole. Lines of Chinese text in the lower half
   whose middle is the middle of the picture, and whose words keep changing, are
   subtitle lines; the heights at which most of them sit are the bands. A label that
   never changes (a watermark, a channel name) is not a subtitle, and neither is a row
   of much smaller writing (hero names on a pick screen): subtitles are the largest
   running text.
2. The bands are then read several times a second. Readings that follow one another
   and say the same thing are one cue; its text is the reading seen most often. Small
   writing inside the band (button labels) is left out.

The result is `transcript.json` beside the video: cues with start and end in video
time, and the game clock at the start where the video's timeline has one. A cue's
start is known to half a reading step (an eighth of a second at four readings a
second). What was recognised in every frame is kept in `subtitle_ocr.json`, so the
rules that build cues can change without recognising the video again.

    uv run python -m hok.knowledge.subtitles <video_id> [--fps 4] [--redo]
    uv run python -m hok.knowledge.subtitles <video_id> --sheet 24   # check sheet for scoring
"""

from __future__ import annotations

import argparse
import difflib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .. import library, ocr
from ..frames import frame_at, read_crops

STORE = "transcript.json"
RAW = "subtitle_ocr.json"
SMALL = 0.6  # writing under this share of the subtitle's height is not part of it
LANG = ("zh-Hans", "en-US")
CJK = re.compile(r"[一-鿿]")
NOISE = re.compile(r"[\s,.!?;:，。！？；：、…·\-—~\"'“”‘’()（）《》<>\[\]【】|]+")
MIN_CJK = 2  # a subtitle line has at least this many Chinese characters
SAME = 0.6  # two readings this alike are the same line


def plain(s: str) -> str:
    """A reading without punctuation and spaces, for comparing."""
    return NOISE.sub("", s)


def alike(a: str, b: str) -> bool:
    """Are two readings the same subtitle line? One may be the other cut short or with a character misread."""
    a, b = plain(a), plain(b)
    if not a or not b:
        return False
    if a == b:
        return True
    short, long = sorted((a, b), key=len)
    if len(short) >= 3 and short in long and len(short) >= 0.5 * len(long):
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= SAME


def find_bands(samples: list[tuple[float, list[ocr.Text]]], width: int, height: int) -> list[tuple[int, int, float]]:
    """Where subtitle lines sit: (top, bottom, height of the writing) in pixels, the band with most lines first.

    `samples` are whole-frame readings spread over the video.
    """
    lines = []
    for _, texts in samples:
        for x in texts:
            if len(CJK.findall(x.s)) < max(MIN_CJK, 3) or x.cy < 0.5 * height:
                continue
            if abs(x.cx - width / 2) > 0.08 * width:  # a subtitle is centred
                continue
            lines.append(x)
    if len(lines) < 5:
        return []
    h = float(np.median([x.h for x in lines]))
    bands: list[tuple[int, int, float]] = []
    left = lines
    while len(left) >= max(5, 0.12 * len(lines)):
        # the height with most lines around it
        cys = np.array([x.cy for x in left])
        best = max(cys, key=lambda c: int((np.abs(cys - c) <= 0.6 * h).sum()))
        group = [x for x in left if abs(x.cy - best) <= 0.6 * h]
        if len(group) < max(5, 0.12 * len(lines)):
            break
        said = Counter(plain(x.s) for x in group)
        if said.most_common(1)[0][1] <= 0.3 * len(group):  # words that keep changing
            top = int(min(x.y for x in group) - 0.35 * h)
            bottom = int(max(x.y + x.h for x in group) + 0.35 * h)
            bands.append((max(0, top), min(height, bottom), float(np.median([x.h for x in group]))))
        left = [x for x in left if abs(x.cy - best) > 0.6 * h]
    # subtitles are the largest running text: a row of much smaller writing is something else
    return [b for b in bands if b[2] >= 0.7 * bands[0][2]]


def fixed_labels(frames: list[list[ocr.Text]]) -> set[str]:
    """Words that stand in the band all the time: button labels, a watermark. A subtitle never stays that long."""
    seen: Counter = Counter()
    for texts in frames:
        for s in {plain(x.s) for x in texts}:
            seen[s] += 1
    return {s for s, n in seen.items() if n >= max(12, 0.1 * len(frames))}


def _line(texts: list[ocr.Text], width: int, labels: set[str] = frozenset(), letter_h: float = 0) -> tuple[str, float] | None:
    """The subtitle in one reading of a band: its Chinese pieces from left to right."""
    parts = [x for x in texts if len(CJK.findall(x.s)) >= 1 and plain(x.s) not in labels and x.h >= SMALL * letter_h]
    parts = [x for x in parts if x.x < 0.62 * width and x.x + x.w > 0.38 * width or len(CJK.findall(x.s)) >= 4]
    if not parts or sum(len(CJK.findall(x.s)) for x in parts) < MIN_CJK:
        return None
    parts.sort(key=lambda x: x.x)
    left, right = parts[0].x, parts[-1].x + parts[-1].w
    if abs((left + right) / 2 - width / 2) > 0.12 * width:  # not centred: something else in the band
        return None
    return " ".join(x.s.strip() for x in parts), float(min(x.conf for x in parts))


def settle(seen: list[str], conf: list[float]) -> str:
    """The text of a cue from its readings: the most seen one, less a character at an end that the readings disagree on.

    An icon or a button beside the line is read into it as one more character, a
    different one from frame to frame, while the line itself is read the same each time.
    """
    votes: Counter = Counter()
    for t, c in zip(seen, conf):
        votes[t] += c
    # the most seen reading; among equals the longer one (a line that is still being typed out)
    best = max(votes, key=lambda t: (round(votes[t], 2), len(t)))
    key = plain(best)
    if sum(plain(t) == key for t in seen) * 2 >= len(seen):
        return best
    for tail in (True, False):  # one character only: two that vary are more often the line's own words, hard to read
        stems = Counter((plain(t)[:-1] if tail else plain(t)[1:]) for t in seen if len(plain(t)) > MIN_CJK)
        if not stems:
            continue
        stem, n = stems.most_common(1)[0]
        if n * 10 < len(seen) * 7:
            continue
        for t in seen:  # the same words as a reading wrote them, spaces and all
            for k in range(len(t) + 1):
                part = t[:k] if tail else t[k:]
                if plain(part) == stem:
                    return part.strip()
        return stem
    return best


def cues_from(readings: list[tuple[float, str, float]], step: float) -> list[dict]:
    """Join readings (time, text, confidence) that follow one another and say the same thing."""
    cues: list[dict] = []
    open_: dict | None = None
    for t, s, conf in readings:
        if open_ and t - open_["last"] <= 2.5 * step and any(alike(s, v) for v in open_["seen"][-3:]):
            open_["seen"].append(s)
            open_["conf"].append(conf)
            open_["last"] = t
            continue
        if open_:
            cues.append(open_)
        open_ = {"first": t, "last": t, "seen": [s], "conf": [conf]}
    if open_:
        cues.append(open_)
    out = []
    for c in cues:
        text = settle(c["seen"], c["conf"])
        n = len(c["seen"])
        if n == 1 and c["conf"][0] < 0.5:  # one unsure glimpse: text that flashed by, or not text
            continue
        # the line came on screen somewhere in the step before its first reading, and left in the step after its last
        out.append({"t0": round(max(0.0, c["first"] - step / 2), 3), "t1": round(c["last"] + step / 2, 3), "text": text, "conf": round(float(np.mean(c["conf"])), 2), "n": n})
    # a line read again after a short gap (covered for a moment) is still one cue
    joined: list[dict] = []
    for c in out:
        if joined and c["t0"] - joined[-1]["t1"] <= 1.0 + step and alike(c["text"], joined[-1]["text"]):
            a = joined[-1]
            if c["n"] > a["n"]:
                a["text"] = c["text"]
            a["t1"], a["n"] = c["t1"], a["n"] + c["n"]
            continue
        joined.append(c)
    return joined


def recognise(video_id: str, fps: float, sample_every: float = 2.0) -> dict:
    """Find the bands and read them `fps` times a second; kept in `subtitle_ocr.json`."""
    path = library.video_dir(video_id) / RAW
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("fps") == fps:
            return old
    meta = library.load(video_id)
    src = library.source_path(video_id)
    w, h = meta.probe.width, meta.probe.height
    half = (0, h // 2, w, h - h // 2)  # subtitles sit in the lower half; reading only it is twice as fast
    samples = []
    for t, im in read_crops(src, half, 1 / sample_every):
        samples.append((t, [ocr.Text(x.s, x.conf, x.x, x.y + h // 2, x.w, x.h) for x in ocr.read(im, LANG)]))
    bands = []
    for top, bottom, letter_h in find_bands(samples, w, h):
        frames = [[round(t, 3), [[x.s, round(x.conf, 2), x.x, x.y, x.w, x.h] for x in ocr.read(im, LANG)]] for t, im in read_crops(src, (0, top, w, bottom - top), fps)]
        bands.append({"top": top, "bottom": bottom, "letter_h": round(letter_h, 1), "frames": frames})
    out = {"video_id": video_id, "fps": fps, "size": [w, h], "bands": bands}
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def run(video_id: str, fps: float = 4.0, redo: bool = False) -> dict:
    path = library.video_dir(video_id) / STORE
    if redo:
        (library.video_dir(video_id) / RAW).unlink(missing_ok=True)
    raw = recognise(video_id, fps)
    w = raw["size"][0]
    cues: list[dict] = []
    for band in raw["bands"]:
        frames = [(t, [ocr.Text(*x) for x in texts]) for t, texts in band["frames"]]
        labels = fixed_labels([texts for _, texts in frames])
        readings = []
        for t, texts in frames:
            got = _line(texts, w, labels, band["letter_h"])
            if got:
                readings.append((t, got[0], got[1]))
        for c in cues_from(readings, 1 / fps):
            c["band"] = [band["top"], band["bottom"]]
            cues.append(c)
    cues.sort(key=lambda c: c["t0"])
    tl_path = library.video_dir(video_id) / "timeline.json"
    if tl_path.exists():
        from ..hud.read import game_time

        tl = json.loads(tl_path.read_text(encoding="utf-8"))
        for c in cues:
            g = game_time(tl, c["t0"])
            if g:
                c["match"], c["game_s"] = g[0], round(g[1], 1)
    out = {
        "video_id": video_id,
        "source": "subtitles",
        "fps": fps,
        "bands": [[b["top"], b["bottom"]] for b in raw["bands"]],
        "cues": cues,
        "characters": sum(len(plain(c["text"])) for c in cues),
    }
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    library.mark_stage(library.load(video_id), "transcript", {"fps": fps}, {"file": STORE, "source": "subtitles", "bands": out["bands"], "cues": len(cues), "characters": out["characters"]})
    return out


def text_of(transcript: dict, t0: float = 0, t1: float = float("inf")) -> str:
    """The words between two video times, one cue a line, each with its start time."""
    return "\n".join(f"[{c['t0']:.1f}] {c['text']}" for c in transcript["cues"] if c["t1"] > t0 and c["t0"] < t1)


def sheet(video_ids: list[str], n: int, seed: int, out: Path) -> list[dict]:
    """A check sheet: at `n` random moments, the picture of the band and what the transcript says there."""
    import cv2

    rng = random.Random(seed)
    rows, items = [], []
    per = max(1, n // len(video_ids))
    for vid in video_ids:
        tr = json.loads((library.video_dir(vid) / STORE).read_text(encoding="utf-8"))
        if not tr["bands"]:
            continue
        meta = library.load(vid)
        dur = meta.probe.duration_s
        top = min(b[0] for b in tr["bands"])
        bottom = max(b[1] for b in tr["bands"])
        for _ in range(per):
            t = round(rng.uniform(5, dur - 5), 2)
            im = frame_at(library.source_path(vid), t)[max(0, top - 20) : bottom + 20]
            im = cv2.resize(im, (1200, max(1, round(im.shape[0] * 1200 / im.shape[1]))))
            said = next((c["text"] for c in tr["cues"] if c["t0"] <= t < c["t1"]), None)
            items.append({"i": len(items) + 1, "video_id": vid, "t": t, "pred": said})
            tag = np.zeros((26, 1200, 3), np.uint8)
            cv2.putText(tag, f"#{len(items)}  {vid}  t={t}", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            rows += [tag, im]
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_ids", nargs="+")
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--sheet", type=int, metavar="N", help="draw a check sheet of N moments over these videos instead of reading")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("transcript_sheet.jpg"))
    args = ap.parse_args()
    if args.sheet:
        for it in sheet(args.video_ids, args.sheet, args.seed, args.out):
            print(f"#{it['i']:>2} {it['video_id']} {it['t']:>7}  {it['pred']}")
        print("sheet:", args.out)
        return
    for vid in args.video_ids:
        d = run(vid, args.fps, args.redo)
        span = sum(c["t1"] - c["t0"] for c in d["cues"])
        print(f"{vid}: {len(d['bands'])} band(s) {d['bands']}, {len(d['cues'])} cues, {d['characters']} characters, subtitles on screen for {span:.0f} s")


if __name__ == "__main__":
    main()
