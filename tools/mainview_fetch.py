"""Short gameplay clips of heroes the library's own games do not show, for the main-view hero detector.

    uv run python tools/mainview_fetch.py --heroes heroes.json [--jobs 4]

`heroes.json` is {english name: chinese name}. For each hero two searches are made on YouTube (one in English,
one in Chinese), the best match of each is taken (the hero's name in the title, 4 to 40 minutes long), and
two minutes of it are downloaded at up to 720p (YouTube serves a cut at about playing speed, so small and many at once), without sound, into
`data/datasets/mainview_heroes/clips/<english name>/`. A manifest beside the clips says where each came from.

These clips are training material for a detector only. They are not registered in the library (the coach's
page lists what is there) and, like every video here, they stay on this machine.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "datasets" / "mainview_heroes" / "clips"
START_S, END_S = 150, 270  # past the loading screen and the first quiet minute, into the laning fights
MIN_S, MAX_S = 240, 2400


def search(query: str, n: int = 12) -> list[dict]:
    r = subprocess.run(["yt-dlp", f"ytsearch{n}:{query}", "--flat-playlist", "-J", "--no-warnings"], capture_output=True, text=True, timeout=120)
    if r.returncode:
        return []
    try:
        return json.loads(r.stdout).get("entries") or []
    except ValueError:
        return []


def named(title: str, en: str, cn: str) -> bool:
    """Whether a title names the hero: the English name as whole words, or the Chinese name anywhere."""
    if cn and cn in title:
        return True
    words = re.sub(r"[^a-z0-9]+", " ", en.lower()).split()
    flat = " " + re.sub(r"[^a-z0-9]+", " ", title.lower()) + " "
    return bool(words) and (" " + " ".join(words) + " ") in flat


def pick(entries: list[dict], en: str, cn: str, taken: set[str]) -> dict | None:
    good = []
    for e in entries:
        title, dur = e.get("title") or "", e.get("duration") or 0
        if e.get("id") in taken or not (MIN_S <= dur <= MAX_S) or not named(title, en, cn):
            continue
        low = title.lower()
        if any(w in low for w in ("skin", "皮肤", "trailer", "cinematic", "cg", "reaction", "tier list", "shorts")):
            continue  # a skin showcase or a film, not a game
        score = (2 if any(w in low for w in ("gameplay", "巅峰赛", "对局", "rank", "排位", "国服")) else 0) + (1 if dur >= END_S + 60 else 0)
        good.append((score, e))
    good.sort(key=lambda t: -t[0])
    return good[0][1] if good else None


def download(video_id: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "yt-dlp", f"https://www.youtube.com/watch?v={video_id}", "--no-warnings", "--no-playlist", "-q",
        "-f", "bv*[height<=720][vcodec^=avc1]/bv*[height<=720]",
        # cut at the stream's own keyframes: forcing exact cuts re-encodes the clip, six minutes a clip
        "--download-sections", f"*{START_S}-{END_S}",
        "--remux-video", "mp4", "-o", str(dest),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    return r.returncode == 0 and dest.exists() and dest.stat().st_size > 500_000


def one(en: str, cn: str) -> dict:
    folder = OUT / re.sub(r"[^A-Za-z0-9]+", "_", en).strip("_")
    got: list[dict] = []
    taken: set[str] = set()
    queries = [("en", f"Honor of Kings {en} gameplay")] + ([("zh", f"王者荣耀 {cn} 巅峰赛")] if cn else [])
    for tag, q in queries:
        dest = folder / f"{tag}.mp4"
        note = folder / f"{tag}.json"
        if dest.exists() and note.exists():
            got.append(json.loads(note.read_text(encoding="utf-8")))
            continue
        e = pick(search(q), en, cn, taken)
        if e is None:
            continue
        taken.add(e["id"])
        if download(e["id"], dest):
            rec = {"hero": en, "cname": cn, "query": q, "id": e["id"], "title": e.get("title"), "channel": e.get("channel"), "duration": e.get("duration"), "section": [START_S, END_S], "file": str(dest.relative_to(ROOT))}
            note.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
            got.append(rec)
    print(f"{en} / {cn}: {len(got)} clip(s)" + "".join(f"\n    {g['id']}  {g['title'][:90]}" for g in got), flush=True)
    return {"hero": en, "cname": cn, "clips": got}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heroes", required=True, help="a JSON file: {english name: chinese name}")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    heroes = json.loads(Path(a.heroes).read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.jobs) as pool:
        done = list(pool.map(lambda kv: one(*kv), heroes.items()))
    (OUT / "manifest.json").write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
    none = [d["hero"] for d in done if not d["clips"]]
    print(f"\n{sum(len(d['clips']) for d in done)} clips for {len(done) - len(none)} of {len(done)} heroes; none found for: {none}")


if __name__ == "__main__":
    main()
