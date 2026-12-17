"""Knowledge card v0: one atomic, sourced piece of coaching advice.

Cards are stored as YAML under `kb/cards/` so they can be read, edited and
diffed by hand. Card text stays in the language of the source video.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

from .state import Role


class CardKind(StrEnum):
    PRINCIPLE = "principle"  # a general way of thinking
    RULE = "rule"  # when X, do Y
    TIMING = "timing"  # tied to the game clock
    MATCHUP = "matchup"  # hero against hero
    MECHANIC = "mechanic"  # how to execute something
    MISTAKE = "mistake"  # a common error and its fix


class Phase(StrEnum):
    OPENING = "opening"  # up to the first objective
    LANING = "laning"
    MID = "mid"
    LATE = "late"


class CardStatus(StrEnum):
    DRAFT = "draft"  # written by the distiller, not yet checked
    REVIEWED = "reviewed"
    RETIRED = "retired"  # contradicted, or made obsolete by a patch


class Evidence(BaseModel):
    """Where the source says it. For a video the span is in seconds. For an article
    (`art_...`) it is in sentence numbers, as `hok script` prints them."""

    video_id: str  # the source: a video, or an article
    t_start_s: float
    t_end_s: float
    quote: str  # the coach's own words, verbatim from the transcript
    game_time_s: float | None = None  # game clock on screen at that moment
    frames: list[str] = Field(default_factory=list)


class Card(BaseModel):
    id: str
    title: str
    kind: CardKind
    roles: list[Role] = Field(default_factory=list)  # empty = applies to all
    heroes: list[str] = Field(default_factory=list)
    vs_heroes: list[str] = Field(default_factory=list)
    phases: list[Phase] = Field(default_factory=list)
    situation: str  # when this applies, in plain words
    advice: str  # what to do
    rationale: str  # why it works
    exceptions: list[str] = Field(default_factory=list)
    macro_actions: list[str] = Field(default_factory=list)  # ids from kb/taxonomy.yaml
    trigger: str | None = None  # optional condition over GameState, for automatic alerts
    priority: int = Field(3, ge=1, le=5)
    confidence: float = Field(0.5, ge=0, le=1)  # rises when several sources agree
    patch: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    related: list[str] = Field(default_factory=list)
    status: CardStatus = CardStatus.DRAFT
