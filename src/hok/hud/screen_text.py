"""Everything written on the screen, once a second, kept beside the video.

Text recognition over a whole frame costs about 0.13 s, so a sixteen-minute video takes a
little over two minutes. The result is the raw material of several readers (timers now;
announcements, kill banners and chat lines later), so it is made once and stored.

    uv run python -m hok.hud.screen_text <video_id> [--lang zh-Hans en-US] [--redo]

Recognition runs on this Mac (`hok.ocr`); nothing leaves the machine.
"""

from __future__ import annotations

import argparse
import json

from .. import library, ocr
from ..frames import read_frames

STORE = "screen_text.json"


def sweep(video_id: str, fps: float = 1.0, languages: tuple[str, ...] = ("en-US",), redo: bool = False) -> dict:
    """{"fps", "languages", "size": [w, h], "frames": [{"t", "texts": [[string, confidence, x, y, w, h], ...]}]}"""
    path = library.video_dir(video_id) / STORE
    if path.exists() and not redo:
        old = json.loads(path.read_text(encoding="utf-8"))
        if old["fps"] == fps and old["languages"] == list(languages):
            return old
    frames = []
    size = [0, 0]
    for t, im in read_frames(library.source_path(video_id), fps):
        size = [im.shape[1], im.shape[0]]
        frames.append({"t": round(t, 2), "texts": [[x.s, round(x.conf, 2), x.x, x.y, x.w, x.h] for x in ocr.read(im, languages)]})
    out = {"video_id": video_id, "fps": fps, "languages": list(languages), "size": size, "frames": frames}
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    library.mark_stage(library.load(video_id), "screen_text", {"fps": fps, "languages": list(languages)}, {"file": STORE, "frames": len(frames), "texts": sum(len(f["texts"]) for f in frames)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_id")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--lang", nargs="+", default=["en-US"], help="recognition languages, e.g. zh-Hans en-US for the mainland client")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    d = sweep(args.video_id, args.fps, tuple(args.lang), args.redo)
    print(f"{args.video_id}: {len(d['frames'])} frames, {sum(len(f['texts']) for f in d['frames'])} pieces of text")


if __name__ == "__main__":
    main()
