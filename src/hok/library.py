"""The video library: register videos, read and write their meta.json."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from datetime import date, datetime
from pathlib import Path

from .paths import DATA, INBOX, VIDEOS
from .schema.video import ID_PREFIX, Probe, Source, StageRecord, VideoKind, VideoMeta

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".flv", ".webm", ".m4v", ".ts", ".avi"}
_CHUNK = 1 << 20


def probe(path: Path) -> Probe:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    info = json.loads(out)
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if video is None:
        raise ValueError(f"{path} has no video stream")
    audio = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    num, den = (video.get("avg_frame_rate") or video["r_frame_rate"]).split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    return Probe(
        duration_s=float(info["format"].get("duration") or video.get("duration") or 0),
        width=video["width"],
        height=video["height"],
        fps=round(fps, 3),
        vcodec=video["codec_name"],
        acodec=audio["codec_name"] if audio else None,
        size_bytes=path.stat().st_size,
    )


def content_hash(path: Path) -> str:
    """Stable id for a file: its size plus its first and last megabyte."""
    size = path.stat().st_size
    h = hashlib.sha1(str(size).encode())
    with path.open("rb") as f:
        h.update(f.read(_CHUNK))
        if size > 2 * _CHUNK:
            f.seek(size - _CHUNK)
            h.update(f.read(_CHUNK))
    return h.hexdigest()[:8]


def video_dir(video_id: str) -> Path:
    return VIDEOS / video_id


def source_path(video_id: str) -> Path:
    matches = sorted(p for p in video_dir(video_id).glob("source.*") if p.suffix.lower() in VIDEO_EXT)
    if not matches:
        raise FileNotFoundError(f"no source video in {video_dir(video_id)}")
    return matches[0]


def load(video_id: str) -> VideoMeta:
    return VideoMeta.model_validate_json((video_dir(video_id) / "meta.json").read_text(encoding="utf-8"))


def save(meta: VideoMeta) -> None:
    (video_dir(meta.id) / "meta.json").write_text(meta.model_dump_json(indent=2), encoding="utf-8")


def all_videos() -> list[VideoMeta]:
    if not VIDEOS.exists():
        return []
    metas = [load(p.parent.name) for p in VIDEOS.glob("*/meta.json")]
    return sorted(metas, key=lambda m: m.added_at)


def set_kind(meta: VideoMeta, kind: VideoKind) -> VideoMeta:
    """Change what a video is. Its id starts with its kind, so its folder and its checked frames move with it."""
    if kind is meta.kind:
        return meta
    old_id = meta.id
    new_id = f"{ID_PREFIX[kind]}_{old_id.split('_', 1)[1]}"
    if video_dir(new_id).exists():
        raise FileExistsError(f"{new_id} is already in the library")
    video_dir(old_id).rename(video_dir(new_id))
    moved = [video_dir(new_id)]
    for checked in (DATA / "golden").glob(f"*/{old_id}"):
        moved.append(checked.rename(checked.with_name(new_id)))
    meta.id, meta.kind = new_id, kind
    save(meta)
    rename_inside(moved, old_id, new_id)
    return meta


def rename_inside(folders: list[Path], old_id: str, new_id: str) -> None:
    """The stage outputs and check sheets of a video carry its id: write the new one into them."""
    for folder in folders:
        for f in folder.glob("*.json"):
            text = f.read_text(encoding="utf-8")
            if f'"{old_id}"' in text:
                f.write_text(text.replace(f'"{old_id}"', f'"{new_id}"'), encoding="utf-8")


def mark_stage(meta: VideoMeta, stage: str, params: dict, outputs: dict) -> None:
    meta.stages[stage] = StageRecord(done_at=datetime.now(), params=params, outputs=outputs)
    save(meta)


def add_file(
    path: Path,
    kind: VideoKind,
    *,
    title: str | None = None,
    move: bool = False,
    source: Source | None = None,
    author: str | None = None,
    published: date | None = None,
) -> tuple[VideoMeta, bool]:
    """Register a local video. Returns (meta, created); created is False if it was already there.

    `move=True` moves the file into the library (used for the inbox). Otherwise the
    library keeps a symlink, so large files elsewhere on disk are not duplicated.
    """
    path = path.expanduser().resolve()
    video_id = f"{ID_PREFIX[kind]}_{content_hash(path)}"
    dest_dir = video_dir(video_id)
    if (dest_dir / "meta.json").exists():
        return load(video_id), False
    info = probe(path)  # fail before touching the library if this is not a video
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"source{path.suffix.lower()}"
    if move:
        shutil.move(str(path), dest)
    else:
        dest.symlink_to(path)
    meta = VideoMeta(
        id=video_id,
        kind=kind,
        title=title or path.stem,
        source=source or Source(type="file", uri=str(path), original_name=path.name),
        added_at=datetime.now(),
        probe=info,
        author=author,
        published=published,
    )
    save(meta)
    return meta, True


def scan_inbox() -> list[tuple[str, VideoMeta | None, str]]:
    """Register everything in data/inbox. Returns (item, meta, status) rows.

    The folder a file sits in decides its kind. A `urls.txt` in a folder is read
    one link per line; finished lines are rewritten as comments.
    """
    from .fetch import FetchError, fetch  # here, because fetch itself builds on this module

    rows: list[tuple[str, VideoMeta | None, str]] = []
    folders = [(INBOX / k.value, k) for k in VideoKind if k not in (VideoKind.UNKNOWN, VideoKind.ARTICLE)]
    folders.append((INBOX, VideoKind.UNKNOWN))
    for folder, kind in folders:
        if not folder.is_dir():
            continue
        for f in sorted(folder.iterdir()):
            if f.is_file() and f.suffix.lower() in VIDEO_EXT:
                try:
                    meta, created = add_file(f, kind, move=True)
                except (subprocess.CalledProcessError, ValueError) as e:
                    rows.append((f.name, None, f"failed: {e}"))
                    continue
                if not created:
                    f.unlink()  # same content is already in the library
                rows.append((f.name, meta, "added" if created else "already in library"))
        urls = folder / "urls.txt"
        if urls.exists():
            lines = urls.read_text(encoding="utf-8").splitlines()
            for i, line in enumerate(lines):
                url = line.strip()
                if not url or url.startswith("#"):
                    continue
                try:
                    meta, created = fetch(url, kind)
                except (FetchError, subprocess.CalledProcessError, ValueError) as e:
                    rows.append((url, None, f"download failed: {e}"))
                    continue
                lines[i] = f"# done {meta.id} {url}"
                rows.append((url, meta, "added" if created else "already in library"))
            urls.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows
