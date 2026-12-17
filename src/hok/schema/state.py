"""GameState v0: the contract between perception and everything downstream.

Perception produces one GameState per tick plus an Event log. The knowledge
pipeline and the coach read nothing else about the game.

Two rules shape it:
- Every value that perception can get wrong is an `Obs`: the value plus how
  much to trust it and whether it was seen, inferred, hidden or unknown.
- Positions are in the point-of-view frame: own base at (0, 0), enemy base at
  (1, 1), the way the player's minimap draws it. `Pov.side` records which side
  that was, because the lanes and the two dragon pits swap between sides.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field

SCHEMA_VERSION = "0.2"  # 0.2: lanes may be named as the minimap draws them (top, bot)

T = TypeVar("T")


class Vis(StrEnum):
    SEEN = "seen"  # read directly from this frame or a very recent one
    INFERRED = "inferred"  # derived from memory, timers or game rules
    OCCLUDED = "occluded"  # the screen region is covered (subtitle, crop, panel)
    UNKNOWN = "unknown"  # the screen does not show it


class Obs(BaseModel, Generic[T]):
    v: T | None = None
    conf: float = Field(0.0, ge=0, le=1)
    state: Vis = Vis.UNKNOWN
    age_s: float | None = None  # seconds since it was last seen directly
    src: str | None = None  # which reader produced it


class Team(StrEnum):
    ALLY = "ally"
    ENEMY = "enemy"


class Side(StrEnum):
    BLUE = "blue"
    RED = "red"


class Role(StrEnum):
    CLASH = "clash"  # 对抗路
    JUNGLE = "jungle"  # 打野
    MID = "mid"  # 中路
    FARM = "farm"  # 发育路
    ROAM = "roam"  # 游走


class Lane(StrEnum):
    CLASH = "clash"
    MID = "mid"
    FARM = "farm"
    # as the player's minimap draws them, while it is not known which of the two is the clash lane
    TOP = "top"
    BOT = "bot"


class Pos(BaseModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    zone: str | None = None  # named area, e.g. "enemy_blue_buff", "river_clash_side"


class HeroState(BaseModel):
    slot: int = Field(ge=0, le=9)  # 0-4 ally, 5-9 enemy
    team: Team
    hero: str | None = None
    role: Role | None = None
    player: str | None = None
    is_self: bool = False
    pos: Obs[Pos] = Field(default_factory=Obs[Pos])
    alive: Obs[bool] = Field(default_factory=Obs[bool])
    respawn_in_s: Obs[float] = Field(default_factory=Obs[float])
    hp_pct: Obs[float] = Field(default_factory=Obs[float])
    level: Obs[int] = Field(default_factory=Obs[int])
    gold: Obs[int] = Field(default_factory=Obs[int])
    kda: Obs[tuple[int, int, int]] = Field(default_factory=Obs[tuple[int, int, int]])
    items: Obs[list[str]] = Field(default_factory=Obs[list[str]])
    ult_ready: Obs[bool] = Field(default_factory=Obs[bool])
    summoner: str | None = None
    summoner_cd_s: Obs[float] = Field(default_factory=Obs[float])


class SkillState(BaseModel):
    slot: int  # 1-3 hero skills, 4 = extra skill when the hero has one
    name: str | None = None
    cd_s: Obs[float] = Field(default_factory=Obs[float])


class TargetPanel(BaseModel):
    """The locked-target readout at the top of the player HUD."""

    name: str | None = None
    hp: int | None = None
    hp_max: int | None = None


class SelfState(BaseModel):
    gold: Obs[int] = Field(default_factory=Obs[int])
    mana_pct: Obs[float] = Field(default_factory=Obs[float])
    skills: list[SkillState] = Field(default_factory=list)
    target: Obs[TargetPanel] = Field(default_factory=Obs[TargetPanel])


class Tower(BaseModel):
    team: Team
    lane: Lane | None  # None for the base crystal
    tier: int  # 1 outer, 2 inner, 3 high ground, 4 crystal
    alive: Obs[bool] = Field(default_factory=Obs[bool])
    hp_pct: Obs[float] = Field(default_factory=Obs[float])


class LaneState(BaseModel):
    lane: Lane
    front: Obs[float] = Field(default_factory=Obs[float])  # 0 = own base, 1 = enemy base
    ally_minions: Obs[int] = Field(default_factory=Obs[int])
    enemy_minions: Obs[int] = Field(default_factory=Obs[int])


class Camp(BaseModel):
    id: str  # e.g. "ally_blue_buff", "enemy_red_buff", "river_spirit_farm_side"
    alive: Obs[bool] = Field(default_factory=Obs[bool])
    respawn_in_s: Obs[float] = Field(default_factory=Obs[float])


class Objective(BaseModel):
    kind: str  # tyrant / overlord / storm_dragon and their later forms
    alive: Obs[bool] = Field(default_factory=Obs[bool])
    spawn_in_s: Obs[float] = Field(default_factory=Obs[float])
    last_taken_by: Team | None = None


class MapState(BaseModel):
    towers: list[Tower] = Field(default_factory=list)
    lanes: list[LaneState] = Field(default_factory=list)
    camps: list[Camp] = Field(default_factory=list)
    objectives: list[Objective] = Field(default_factory=list)


class EventType(StrEnum):
    KILL = "kill"
    ASSIST = "assist"
    TOWER_DESTROYED = "tower_destroyed"
    OBJECTIVE_TAKEN = "objective_taken"
    CAMP_TAKEN = "camp_taken"
    OBJECTIVE_SPAWNED = "objective_spawned"
    RECALL = "recall"
    RESPAWN = "respawn"
    FIGHT_START = "fight_start"
    FIGHT_END = "fight_end"
    ENEMY_MISSING = "enemy_missing"
    ENEMY_SPOTTED = "enemy_spotted"
    PING = "ping"
    ITEM_BOUGHT = "item_bought"


class Event(BaseModel):
    type: EventType
    game_time_s: float
    video_time_s: float
    team: Team | None = None
    actors: list[int] = Field(default_factory=list)  # hero slots
    victim: int | None = None
    pos: Pos | None = None
    detail: dict[str, Any] = Field(default_factory=dict)
    conf: float = Field(1.0, ge=0, le=1)
    sources: list[str] = Field(default_factory=list)  # readers that agreed on it


class Pov(BaseModel):
    layout: str  # layout profile: "player", "spectator", "broadcast"
    side: Side | None = None
    self_slot: int | None = None  # None for spectator and broadcast views


class Score(BaseModel):
    ally_kills: Obs[int] = Field(default_factory=Obs[int])
    enemy_kills: Obs[int] = Field(default_factory=Obs[int])


class GameState(BaseModel):
    schema_version: str = SCHEMA_VERSION
    video_id: str
    match_id: str  # one video can hold several matches
    video_time_s: float
    game_time_s: Obs[float]
    patch: str | None = None
    pov: Pov
    score: Score = Field(default_factory=Score)
    heroes: list[HeroState] = Field(default_factory=list)
    me: SelfState | None = None
    map: MapState = Field(default_factory=MapState)
    recent_events: list[Event] = Field(default_factory=list)
    derived: dict[str, Any] = Field(default_factory=dict)  # features computed by fusion
