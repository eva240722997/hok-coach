"""Sources of knowledge that are words already: an article, pasted text, a video's caption file.

The burned-in subtitles of a teaching video are read by `subtitles.py`. This module covers
the rest, and writes the same `transcript.json`, so that cards are written and checked the
same way whatever the source.

An article is registered in the library like a video, as `art_<hash>`, with its text in
`source.txt`. Its transcript has one cue a sentence, and the position of a cue is the
number of the sentence, not a time:

    {"unit": "line", "from": "article", "cues": [{"t0": 1, "t1": 2, "text": "...", "para": 0}, ...]}

    uv run hok text <file or link> --title ... --author ... --role mid
    uv run hok subs <video_id> --captions        # a video with no burned-in subtitles
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import urllib.request
from datetime import date, datetime
from html.parser import HTMLParser
from pathlib import Path

from .. import library
from ..schema.video import ID_PREFIX, Source, VideoKind, VideoMeta
from .subtitles import STORE, plain

BIGGEST = 5 << 20  # bytes of a page that are read
AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
_CJK = re.compile(r"[^。！？；]*[。！？；]+[”’」』）)]*|[^。！？；]+$")  # a sentence with its end mark and closing quote
_LATIN = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“])")
_SKIP = {"script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form", "button", "select", "template", "iframe"}
_BLOCK = {"p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "table", "section", "article", "blockquote", "pre", "figure", "figcaption"}
_VOID = {"br", "img", "hr", "input", "meta", "link", "source", "wbr", "area", "base", "col", "embed", "track"}
_TIME = re.compile(r"(?:(\d+):)?(\d\d):(\d\d)[.,](\d{3})\s*-->\s*(?:(\d+):)?(\d\d):(\d\d)[.,](\d{3})")


def sentences(text: str) -> list[dict]:
    """A text as cues, one a sentence, numbered from 1. `para` counts the paragraphs."""
    cues: list[dict] = []
    for para, line in enumerate(x.strip() for x in text.replace("\r", "\n").split("\n") if x.strip()):
        for s in (q.strip() for p in _CJK.findall(line) for q in _LATIN.split(p)):
            if not s:
                continue
            if cues and cues[-1]["para"] == para and len(plain(s)) < 2:  # a stray mark is not a sentence
                cues[-1]["text"] += s
                continue
            n = len(cues) + 1
            cues.append({"t0": n, "t1": n + 1, "text": s, "para": para})
    return cues


def article_id(text: str) -> str:
    return f"{ID_PREFIX[VideoKind.ARTICLE]}_{hashlib.sha1(plain(text).encode()).hexdigest()[:8]}"


def add(
    text: str,
    *,
    title: str,
    author: str | None = None,
    url: str | None = None,
    origin: str | None = None,
    published: date | None = None,
    role: str | None = None,
    heroes: list[str] | None = None,
) -> tuple[VideoMeta, bool]:
    """Register a text as a source. Returns (meta, created); created is False if the same words are there already."""
    cues = sentences(text)
    if not cues:
        raise ValueError("no text to register")
    vid = article_id(text)
    folder = library.video_dir(vid)
    if (folder / "meta.json").exists():
        return library.load(vid), False
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "source.txt").write_text(text, encoding="utf-8")
    (folder / STORE).write_text(json.dumps({"video": vid, "unit": "line", "from": "article", "cues": cues}, ensure_ascii=False, indent=1), encoding="utf-8")
    meta = VideoMeta(
        id=vid,
        kind=VideoKind.ARTICLE,
        title=title,
        source=Source(type="url", uri=url) if url else Source(type="file", uri=origin or "pasted", original_name=Path(origin).name if origin else None),
        added_at=datetime.now(),
        author=author,
        published=published,
        role=role,
        heroes=heroes or [],
    )
    library.save(meta)
    library.mark_stage(meta, "text", {}, {"sentences": len(cues), "characters": sum(len(plain(c["text"])) for c in cues)})
    return meta, True


class _Page(HTMLParser):
    """The words of a web page, a line a block. Inside <article> only, when the page has one."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.parts: list[tuple[bool, str]] = []  # (inside <article>, text or "\n")
        self.skip = 0
        self.in_article = 0
        self.in_title = False

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in _VOID:
            if tag == "br":
                self.parts.append((self.in_article > 0, "\n"))
            return
        if tag in _SKIP:
            self.skip += 1
        elif tag == "article":
            self.in_article += 1
        elif tag == "title":
            self.in_title = True
        if tag in _BLOCK:
            self.parts.append((self.in_article > 0, "\n"))

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag == "article":
            self.parts.append((True, "\n"))
            self.in_article = max(0, self.in_article - 1)
        elif tag == "title":
            self.in_title = False
        if tag in _BLOCK:
            self.parts.append((self.in_article > 0, "\n"))

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.title += data
        elif not self.skip:
            self.parts.append((self.in_article > 0, data))


def words_of(markup: str) -> tuple[str, str]:
    """(title, text) of an HTML page."""
    p = _Page()
    p.feed(markup)
    inside = [t for a, t in p.parts if a]
    body = "".join(inside if len(plain("".join(inside))) >= 200 else [t for _, t in p.parts])
    lines = [re.sub(r"[ \t 　]+", " ", x).strip() for x in body.split("\n")]
    return p.title.strip(), "\n".join(x for x in lines if x)


def page(url: str) -> tuple[str, str]:
    """Download a web page and return (title, text). No sign-in, no cookies."""
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"not a web link: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": AGENT, "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8"})
    with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 - the scheme is checked above
        raw = r.read(BIGGEST)
        charset = r.headers.get_content_charset()
    if not charset:
        m = re.search(rb"charset=[\"']?([\w-]+)", raw[:4096])
        charset = m.group(1).decode("ascii", "replace") if m else "utf-8"
    if charset.lower() in ("gbk", "gb2312"):
        charset = "gb18030"
    try:
        markup = raw.decode(charset, errors="replace")
    except LookupError:
        markup = raw.decode("utf-8", errors="replace")
    return words_of(markup)


def _seconds(h: str | None, m: str, s: str, ms: str) -> float:
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def vtt(text: str) -> list[dict]:
    """Cues of a WebVTT caption file. Automatic captions repeat the line before in every cue; a line is kept once."""
    cues: list[dict] = []
    before: list[str] = []
    for block in re.split(r"\n{2,}", text.replace("\r\n", "\n")):  # an empty line ends a cue; a line holding a space is part of one
        rows = block.strip().split("\n")
        at = next((i for i, row in enumerate(rows) if _TIME.search(row)), None)
        if at is None:
            continue
        m = _TIME.search(rows[at])
        t0, t1 = _seconds(*m.groups()[:4]), _seconds(*m.groups()[4:])
        lines = [x for x in (re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", row))).strip() for row in rows[at + 1 :]) if x]
        new = [x for x in lines if x not in before]
        if lines:
            before = lines
        if new:
            cues.append({"t0": round(t0, 2), "t1": round(t1, 2), "text": " ".join(new)})
    for a, b in zip(cues, cues[1:], strict=False):  # rolling captions overlap: a line ends where the next begins
        if a["t1"] > b["t0"] > a["t0"]:
            a["t1"] = b["t0"]
    return cues


def caption_files(video_id: str) -> dict[str, list[dict]]:
    """The caption files saved beside a video (`subs.<lang>.vtt`) that have words in them, by language."""
    out = {}
    for p in sorted(library.video_dir(video_id).glob("subs.*.vtt")):
        cues = vtt(p.read_text(encoding="utf-8", errors="replace"))
        if sum(len(plain(c["text"])) for c in cues) >= 20:
            out[p.name.split(".")[1]] = cues
    return out


def captions(video_id: str, lang: str | None = None, redo: bool = False) -> dict:
    """Make a video's transcript from its caption file. Returns what was written, or {"problem": why not}."""
    store = library.video_dir(video_id) / STORE
    if store.exists() and not redo:
        was = json.loads(store.read_text()).get("from", "burned-in subtitles")
        return {"problem": f"has a transcript already (from {was}), and cards may cite it; --redo replaces it"}
    found = caption_files(video_id)
    if lang and lang not in found:
        return {"problem": f"no caption file in {lang!r}; saved: {', '.join(found) or 'none'}"}
    if not found:
        return {"problem": "no caption file with words in it beside the video"}
    lang = lang or max(found, key=lambda k: sum(len(plain(c["text"])) for c in found[k]))
    cues = found[lang]
    out = {"video": video_id, "unit": "s", "from": f"captions:{lang}", "cues": cues, "characters": sum(len(plain(c["text"])) for c in cues)}
    store.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    library.mark_stage(library.load(video_id), "captions", {"lang": lang}, {"lines": len(cues), "characters": out["characters"]})
    return out
