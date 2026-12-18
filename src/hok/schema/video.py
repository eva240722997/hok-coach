"""One source in the library: a video, or an article. `data/videos/<id>/meta.json` is the source of truth."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class VideoKind(StrEnum):
    TEACHING = "teaching"  # a coach explaining; the knowledge is in speech and subtitles
    PRO_MATCH = "pro_match"  # tournament broadcast or spectator (OB) view
    PRO_POV = "pro_pov"  # a strong player's own screen, little or no explanation
    MY_GAME = "my_game"  # the user's own recordings, to be reviewed
    ARTICLE = "article"  # a written guide or pasted text: words only, no picture (`knowledge/text.py`)
    UNKNOWN = "unknown"


ID_PREFIX = {
    VideoKind.TEACHING: "teach",
    VideoKind.PRO_MATCH: "match",
    VideoKind.PRO_POV: "pov",
    VideoKind.MY_GAME: "mine",
    VideoKind.ARTICLE: "art",
    VideoKind.UNKNOWN: "vid",
}


class Probe(BaseModel):
    duration_s: float
    width: int
    height: int
    fps: float
    vcodec: str
    acodec: str | None = None
    size_bytes: int


class Source(BaseModel):
    type: Literal["file", "url", "screen"]  # screen: recorded off a device's screen (`hok.live`); the uri is "adb:<serial>"
    uri: str
    original_name: str | None = None
    ref: str | None = None  # for a downloaded video: "<site>:<id there>", plus "#<start>-<end>" for a part; never fetched twice


class StageRecord(BaseModel):
    done_at: datetime
    params: dict[str, Any] = Field(default_factory=dict)
    outputs: dict[str, Any] = Field(default_factory=dict)


class VideoMeta(BaseModel):
    id: str
    kind: VideoKind
    title: str
    source: Source
    added_at: datetime
    probe: Probe | None = None  # None for an article
    role: str | None = None  # jungle / mid / clash / farm / roam, when the video is about one
    heroes: list[str] = Field(default_factory=list)
    author: str | None = None
    published: date | None = None  # when the uploader published it; the game changes, so old advice may not hold
    patch: str | None = None
    notes: str = ""
    stages: dict[str, StageRecord] = Field(default_factory=dict)
