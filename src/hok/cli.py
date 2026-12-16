from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import assets, fetch, library, prep
from .schema.video import VideoKind

KINDS = [k.value for k in VideoKind]


def _fmt_duration(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def _resolve(ids: list[str], all_: bool) -> list:
    if all_:
        return library.all_videos()
    return [library.load(i) for i in ids]


def cmd_inbox(args) -> int:
    rows = library.scan_inbox()
    if not rows:
        print("inbox is empty: put videos (or a urls.txt) in data/inbox/<kind>/")
        return 0
    failed = 0
    for item, meta, status in rows:
        print(f"{meta.id if meta else '-':16} {status:20} {item}")
        failed += meta is None
        if meta and not args.no_prep and "prep" not in meta.stages:
            out = prep.prep(meta)
            print(f"{'':16} prepared: {out}")
    return 1 if failed else 0


def cmd_get(args) -> int:
    """Download each link, register it, tag it, prepare it."""
    try:
        start, end = fetch.parse_time(args.start), fetch.parse_time(args.end)
        urls = fetch.expand(args.urls, playlist=args.playlist, cookies_from_browser=args.cookies_from_browser)
    except (fetch.FetchError, ValueError) as e:
        print(f"failed: {e}")
        return 1
    failed = 0
    for url in urls:
        try:
            meta, created = fetch.fetch(
                url,
                VideoKind(args.kind),
                title=args.title if len(urls) == 1 else None,
                max_height=args.max_height,
                start=start,
                end=end,
                subs=args.subs,
                cookies_from_browser=args.cookies_from_browser,
                say=lambda text: print(f"downloading: {text}", flush=True),
            )
        except fetch.FetchError as e:
            print(f"failed: {url}\n  {e}")
            failed += 1
            continue
        if created and (args.role or args.hero):
            meta.role = args.role or meta.role
            meta.heroes = sorted(set(meta.heroes) | set(args.hero or []))
            library.save(meta)
        p = meta.probe
        print(
            f"{meta.id}  {'added' if created else 'already in library'}  {meta.kind.value}  "
            f"{_fmt_duration(p.duration_s)} {p.width}x{p.height}@{p.fps:g} {p.vcodec}"
            f"{'' if p.acodec else ' (no sound)'}  {meta.title}"
        )
        if not args.no_prep and "prep" not in meta.stages:
            print(f"{'':16} prepared: {prep.prep(meta)}")
    return 1 if failed else 0


def cmd_add(args) -> int:
    target = args.target
    if target.startswith(("http://", "https://")):
        try:
            meta, created = fetch.fetch(target, VideoKind(args.kind), title=args.title)
        except fetch.FetchError as e:
            print(f"failed: {e}")
            return 1
    else:
        meta, created = library.add_file(Path(target), VideoKind(args.kind), title=args.title, move=args.move)
    print(f"{meta.id}  {'added' if created else 'already in library'}  {meta.title}")
    if not args.no_prep and "prep" not in meta.stages:
        print(f"prepared: {prep.prep(meta)}")
    return 0


def cmd_prep(args) -> int:
    for meta in _resolve(args.ids, args.all):
        if "prep" in meta.stages and not args.force:
            print(f"{meta.id}  already prepared (use --force to redo)")
            continue
        print(f"{meta.id}  {prep.prep(meta)}")
    return 0


def cmd_tag(args) -> int:
    meta = library.load(args.id)
    if args.role:
        meta.role = args.role
    if args.hero:
        meta.heroes = sorted(set(meta.heroes) | set(args.hero))
    if args.patch:
        meta.patch = args.patch
    if args.title:
        meta.title = args.title
    if args.notes:
        meta.notes = args.notes
    library.save(meta)
    print(meta.model_dump_json(indent=2, exclude={"probe", "stages"}))
    return 0


def cmd_list(args) -> int:
    metas = library.all_videos()
    if not metas:
        print("library is empty")
        return 0
    for m in metas:
        p = m.probe
        stages = ",".join(m.stages) or "-"
        print(
            f"{m.id:16} {m.kind.value:10} {_fmt_duration(p.duration_s):>7} "
            f"{p.width}x{p.height}@{p.fps:g} [{stages}] {m.title}"
        )
    return 0


def cmd_assets(args) -> int:
    for name, n in assets.sync().items():
        print(f"{name}: {n}")
    print("avatars:", assets.sync_avatars())
    print("global icons:", assets.sync_global_icons())
    print("two-face avatars split:", assets.split_two_face_avatars())
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hok", description="Honor of Kings coach: video library and pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("inbox", help="register and prepare everything in data/inbox")
    p.add_argument("--no-prep", action="store_true")
    p.set_defaults(fn=cmd_inbox)

    p = sub.add_parser(
        "get",
        help="download videos from links (YouTube, Bilibili, ...) into the library",
        description="Download each link at up to 1080p60 with sound, register it and prepare it. "
        "A link already in the library is not downloaded again.",
    )
    p.add_argument("urls", nargs="+", metavar="link")
    p.add_argument("--kind", choices=KINDS, default="pro_pov", help="what the video is (default: pro_pov, a strong player's own screen)")
    p.add_argument("--role", choices=["clash", "jungle", "mid", "farm", "roam"])
    p.add_argument("--hero", action="append", help="hero played or taught; repeat for several")
    p.add_argument("--title", help="title to store instead of the site's (one link only)")
    p.add_argument("--max-height", type=int, default=1080, help="largest picture height to take (default 1080)")
    p.add_argument("--from", dest="start", metavar="TIME", help="take the video from here: 90, 1:30 or 1:02:03")
    p.add_argument("--to", dest="end", metavar="TIME", help="take the video up to here")
    p.add_argument("--subs", action=argparse.BooleanOptionalAction, help="save subtitles too (default: only for teaching videos)")
    p.add_argument("--playlist", action="store_true", help="a playlist link means every video in it")
    p.add_argument("--cookies-from-browser", metavar="BROWSER", help="use this browser's sign-in, for videos that need one")
    p.add_argument("--no-prep", action="store_true")
    p.set_defaults(fn=cmd_get)

    p = sub.add_parser("add", help="register one video from a file path or a URL")
    p.add_argument("target")
    p.add_argument("--kind", choices=KINDS, required=True)
    p.add_argument("--title")
    p.add_argument("--move", action="store_true", help="move the file into the library instead of linking it")
    p.add_argument("--no-prep", action="store_true")
    p.set_defaults(fn=cmd_add)

    p = sub.add_parser("prep", help="extract audio, preview sheets and keyframes")
    p.add_argument("ids", nargs="*")
    p.add_argument("--all", action="store_true")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_prep)

    p = sub.add_parser("tag", help="record what a video is about")
    p.add_argument("id")
    p.add_argument("--role", choices=["clash", "jungle", "mid", "farm", "roam"])
    p.add_argument("--hero", action="append")
    p.add_argument("--patch")
    p.add_argument("--title")
    p.add_argument("--notes")
    p.set_defaults(fn=cmd_tag)

    p = sub.add_parser("list", help="show the library")
    p.set_defaults(fn=cmd_list)

    p = sub.add_parser("assets", help="download the official hero, item and spell lists and the hero avatars")
    p.set_defaults(fn=cmd_assets)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
