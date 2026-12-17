"""Download a video from a link into the library.

    uv run hok get https://www.youtube.com/watch?v=EeYQtAfxW8k
    uv run hok get <link> --kind teaching --role mid --hero 张良
    uv run hok get <link> --from 2:10 --to 18:30        # only that part of a long video
    uv run hok get <link> <link> <link>

Works for YouTube and Bilibili, and for whatever else yt-dlp reads. A Bilibili
link may be the page address in any language of the site
(`bilibili.com/zh-Hans/video/BV...`); of a video in several parts it takes the
first, the part named by `?p=N`, or with `--playlist` all of them. What it does,
in order:

1. Asks the site what the link is, without downloading: title, uploader, length,
   chapters, the qualities on offer.
2. Stops if this video is already in the library. A link is never downloaded twice.
3. Downloads the sharpest picture up to `max_height` (1080 by default) at the
   highest frame rate, H.264 when the site has it (it decodes fastest), with sound.
4. Registers the file like any other video and writes `source_info.json` next to
   it: what the uploader said about the video, its chapters, the quality taken.

No browser cookies are used unless asked for with `cookies_from_browser`, so the
site sees an anonymous visitor. Videos stay on this machine.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import uuid
from datetime import date, datetime
from pathlib import Path

import yt_dlp
from yt_dlp.utils import DownloadError, download_range_func

from . import library
from .paths import VIDEOS
from .schema.video import Source, VideoKind, VideoMeta

# What is kept of the site's description of a video. The full answer lists every
# quality with signed links that expire, which is of no use later.
INFO_KEYS = (
    "id", "title", "uploader", "channel", "upload_date", "duration", "language", "description",
    "chapters", "tags", "categories", "webpage_url", "extractor_key",
    "format", "format_id", "width", "height", "fps", "vcodec", "acodec", "tbr",
)  # fmt: skip


class FetchError(RuntimeError):
    """A link could not be read or downloaded; the message says why and what to try."""


_BILIBILI = re.compile(r"^https?://(?:www\.|m\.)?bilibili\.com/(?:[^?#]*/)?video/((?:BV|bv|av|AV)[0-9A-Za-z]+)/?(?:\?([^#]*))?", re.ASCII)


def tidy(url: str) -> str:
    """The address the downloader knows a link by.

    Bilibili serves the same video under a language prefix (`/zh-Hans/video/BV...`) and
    on its mobile site; the downloader only recognises the plain page address, and reads
    anything else as an ordinary web page. Only the part number of the query is kept.
    """
    url = url.strip()
    m = _BILIBILI.match(url)
    if not m:
        return url
    part = re.search(r"(?:^|&)p=(\d+)", m.group(2) or "")
    return f"https://www.bilibili.com/video/{m.group(1)}/" + (f"?p={part.group(1)}" if part else "")


def parse_time(text: str | None) -> float | None:
    """'90', '1:30' or '1:02:03' as seconds."""
    if text is None:
        return None
    parts = text.split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"not a time: {text!r} (use 90, 1:30 or 1:02:03)")
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + float(part)
    return seconds


class _Silent:
    """yt-dlp prints its errors itself unless given a logger; they reach the user through FetchError."""

    def debug(self, message: str) -> None: ...
    def warning(self, message: str) -> None: ...
    def error(self, message: str) -> None: ...


def _options(cookies_from_browser: str | None, **extra) -> dict:
    opts = {
        "quiet": True,
        "no_warnings": True,
        "logger": _Silent(),
        "noplaylist": True,
        "noprogress": not sys.stderr.isatty(),
        "retries": 5,
        "fragment_retries": 5,
    }
    if cookies_from_browser:
        opts["cookiesfrombrowser"] = (cookies_from_browser,)
    opts.update(extra)
    return opts


def _explain(error: Exception) -> str:
    text = str(error).replace("ERROR: ", "").strip()
    low = text.lower()
    if (
        "sign in" in low
        or "cookies" in low
        or "members-only" in low
        or "private video" in low
    ):
        return (
            text
            + "\n  The site wants a signed-in viewer. If your browser is signed in, add --cookies-from-browser chrome (or safari, firefox)."
        )
    if (
        "unavailable" in low
        or "removed" in low
        or "not available in your country" in low
    ):
        return text
    return (
        text
        + "\n  If the link opens in a browser, the downloader may be out of date: uv lock --upgrade-package yt-dlp && uv sync"
    )


def look(
    url: str, *, playlist: bool = False, cookies_from_browser: str | None = None
) -> dict:
    """What a link points at, without downloading anything.

    With `playlist`, a playlist link answers with its entries (each has a `url`);
    without it, a link to one video inside a playlist answers with that video.
    """
    opts = _options(
        cookies_from_browser, noplaylist=not playlist, extract_flat="in_playlist"
    )
    url = tidy(url)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.sanitize_info(ydl.extract_info(url, download=False))
    except DownloadError as e:
        raise FetchError(_explain(e)) from e
    if info.get("extractor_key") == "Generic" and not info.get("direct") and not info.get("duration"):
        # read as an ordinary web page: the "video" is whatever the page embeds, and its
        # id is the same for every page of the site, so a second link would look like a repeat
        raise FetchError(f"{url} was not recognised as a video page; give the address of the video itself")
    return info


def ref_of(info: dict, start: float | None = None, end: float | None = None) -> str:
    """The name a downloaded video is remembered by: site, id on that site, and the part taken."""
    ref = f"{(info.get('extractor_key') or 'site').lower()}:{info['id']}"
    if start is not None or end is not None:
        ref += f"#{int(start or 0)}-{int(end) if end is not None else 'end'}"
    return ref


def find(ref: str) -> VideoMeta | None:
    return next((m for m in library.all_videos() if m.source.ref == ref), None)


def _published(info: dict) -> date | None:
    try:
        return datetime.strptime(info.get("upload_date") or "", "%Y%m%d").date()
    except ValueError:
        return None


def _subtitles(
    url: str, info: dict, dest: Path, cookies_from_browser: str | None
) -> list[str]:
    """Save the uploader's subtitles, or the site's automatic ones, in the video's own language."""
    lang = (info.get("language") or "").split("-")[0]
    langs = [f"{lang}-orig", lang] if lang else ["zh-Hans", "zh", "en"]
    opts = _options(
        cookies_from_browser,
        skip_download=True,
        writesubtitles=True,
        writeautomaticsub=True,
        subtitleslangs=langs,
        subtitlesformat="vtt",
        outtmpl=str(dest / "subs.%(ext)s"),
    )
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    return sorted(p.name for p in dest.glob("subs.*.vtt"))


def captions(meta: VideoMeta, cookies_from_browser: str | None = None) -> list[str]:
    """Save the caption files of a video that is in the library already. Returns their names."""
    if meta.source.type != "url":
        return []
    try:
        info = look(meta.source.uri, cookies_from_browser=cookies_from_browser)
        return _subtitles(info.get("webpage_url") or meta.source.uri, info, library.video_dir(meta.id), cookies_from_browser)
    except DownloadError as e:
        raise FetchError(_explain(e)) from e


def fetch(
    url: str,
    kind: VideoKind,
    *,
    title: str | None = None,
    max_height: int = 1080,
    start: float | None = None,
    end: float | None = None,
    subs: bool | None = None,
    cookies_from_browser: str | None = None,
    say=lambda text: None,
) -> tuple[VideoMeta, bool]:
    """Download one video and register it. Returns (meta, created); created is False if it was already there.

    `start` and `end` (seconds) take only that part. `subs` also saves subtitles;
    by default only for teaching videos, where the words are the content.
    """
    info = look(url, cookies_from_browser=cookies_from_browser)
    if info.get("_type") == "playlist":
        raise FetchError(
            f"{url} is a playlist of {len(info.get('entries') or [])} videos; pass --playlist to take them all"
        )
    if info.get("is_live"):
        raise FetchError(
            f"{info.get('title')!r} is live now; download it after it has ended"
        )
    ref = ref_of(info, start, end)
    have = find(ref)
    if have:
        return have, False
    page = info.get("webpage_url") or url
    say(
        f"{info.get('title')} | {info.get('uploader') or info.get('channel') or '?'} | {int(info.get('duration') or 0) // 60} min"
    )

    tmp = VIDEOS / f"_download_{uuid.uuid4().hex[:8]}"
    tmp.mkdir(parents=True)
    opts = _options(
        cookies_from_browser,
        format="bv*+ba/b",
        format_sort=[f"res:{max_height}", "fps", "vcodec:h264", "acodec:aac"],
        merge_output_format="mp4",
        outtmpl=str(tmp / "dl.%(ext)s"),
        concurrent_fragment_downloads=4,
    )
    if start is not None or end is not None:
        opts["download_ranges"] = download_range_func(
            None, [(start or 0.0, end if end is not None else float("inf"))]
        )
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            got = ydl.sanitize_info(ydl.extract_info(page, download=True))
        files = [p for p in tmp.iterdir() if p.suffix.lower() in library.VIDEO_EXT]
        if not files:
            raise FetchError(f"the download of {page} left no video file")
        meta, created = library.add_file(
            max(files, key=lambda p: p.stat().st_size),
            kind,
            title=title or got.get("title"),
            move=True,
            source=Source(type="url", uri=page, ref=ref),
            author=got.get("uploader") or got.get("channel"),
            published=_published(got),
        )
    except DownloadError as e:
        raise FetchError(_explain(e)) from e
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if (
        not created
    ):  # the same file was added before, by hand; remember where it came from
        if meta.source.ref is None:
            meta.source.ref = ref
            library.save(meta)
        return meta, False

    vdir = library.video_dir(meta.id)
    kept = {k: got.get(k) for k in INFO_KEYS if got.get(k) is not None}
    (vdir / "source_info.json").write_text(
        json.dumps(kept, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    outputs: dict = {
        "info": "source_info.json",
        "quality": f"{got.get('height')}p{round(got.get('fps') or 0)} {got.get('vcodec')}",
    }
    if subs if subs is not None else kind is VideoKind.TEACHING:
        try:
            outputs["subs"] = _subtitles(page, got, vdir, cookies_from_browser)
        except DownloadError as e:  # a video without subtitles is still a video
            outputs["subs_error"] = str(e).replace("ERROR: ", "")[:200]
    library.mark_stage(
        meta, "fetch", {"max_height": max_height, "start": start, "end": end}, outputs
    )
    return meta, True


def expand(
    urls: list[str], *, playlist: bool = False, cookies_from_browser: str | None = None
) -> list[str]:
    """The links to download: each link as given, or with `playlist` every video of a playlist link."""
    if not playlist:
        return urls
    out: list[str] = []
    for url in urls:
        info = look(url, playlist=True, cookies_from_browser=cookies_from_browser)
        if info.get("_type") == "playlist":
            out += [
                e.get("url") or e.get("webpage_url")
                for e in info.get("entries") or []
                if e
            ]
        else:
            out.append(url)
    return [u for u in out if u]
