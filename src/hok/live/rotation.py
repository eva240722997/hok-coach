"""What one press of the Kill button does next: 干将莫邪's skills, strung together so that all of them are out soonest.

The button is pressed again and again, and every press asks the same question: given who stands where, what is left on
the buttons, and when each thing was last pressed, what now? The user's rules (2026-12-21 and 22):

- "it should used up all CDs and then 普工 to fill gap": while a sword skill can be cast, it is; a basic attack only
  fills the time in which none can.
- the ult gives the swords two casts back and is not to waste them: it waits until they are spent.
- whoever stands where both swords land gets that skill first.
- the hero only ever moves the way the player pulls the stick: skill 1 throws the enemy back and the hero the other
  way, so it is pressed only while the player is getting away from an enemy on top of them, and last of all.

Measured in the training camp on 2026-12-22 with real cooldowns, from the numbers on the buttons:

- Skills 2 and 3 share one store of casts (three once the ult is learnt, two before), one comes back every 3.2 s.
- The two may be cast right after each other: skill 3 was taken 0.12 s after skill 2 was asked for, 18 pairs of 18
  from there to 0.6 s. The same skill twice may not: not up to 1.5 s (24 of 24 lost), from 1.6 s on it is. Nothing
  on the button tells of it.
- The ult is taken from 0.07 s after a sword skill (10 of 10). It lifts that bar, and the next sword skill is taken
  0.3 s after it (6 of 6), not sooner (5 of 5 lost at 0.14 to 0.24).
- So a full store goes out as 2, 3, ult, 2, 3 in under a second, and the button's look says "cooling" through half
  of it: after the ult both glow so brightly that they match no picture of a button that can be pressed. The number
  beside them stays readable all along, which is why it, and the clock kept here, decide.
- Skill 1's tomb reaches out to 0.45 and no further (0.45 pushed, 0.52 not), straight only (25 degrees off it missed),
  and sends the two 0.70 apart in 1.1 s; he is down and still after 1.5. Swords fired while the enemy slides miss,
  however they are turned (0 of 5).

Pure: no picture and no device in here (`hok.live.aim` reads the one and presses on the other).
"""

from __future__ import annotations

from dataclasses import dataclass, field

LONG_AGO = 1e9
SAME_S = 1.6  # after a sword skill's finger lifted: until the game takes the same skill again
AFTER_ULT_S = 0.30  # after the ult: until it takes a sword skill
ULT_AFTER_S = 0.08  # after a sword skill: until it takes the ult
BACK = 2  # sword casts the ult gives back
SLIDE_S = 1.5  # after skill 1: until the enemy has come to rest and can be aimed at (1.15 to 1.50 s in five throws: in the air his bar hangs higher and he looks 0.15 further off than he lands)
DASH_AGAIN_S = 4.0  # skill 1's own shortest cooldown
ULT_AGAIN_S = 5.0  # the ult is not asked for again sooner, whatever its button looks like
BLOW_S = 0.40  # after a basic attack was asked for: a skill before this calls the blow off
SWING_S = 0.90  # from one blow to the next
HOLD_S = 0.60  # a press that comes too early is held back this long at the most, then answered with "not yet"
WORTH_ULT_S = 0.5  # with one cast left the ult is pressed only if that one could not go out sooner than this


@dataclass(frozen=True)
class Situation:
    """What a press finds."""

    ways: tuple[tuple[str, str], ...]  # the sword skills that reach the enemy and what they do ("cross": both swords, "arc": one, "far": he is a little out of reach), the best first
    left: int | None  # sword casts left, the number on the buttons; None when it cannot be read
    ready: dict = field(default_factory=dict)  # which buttons look as if they could be pressed ("2", "3", "ult", "1")
    since: dict = field(default_factory=dict)  # seconds since each was last pressed ("2", "3", "ult", "1", "a"); none: long ago
    swing: bool = False  # a basic attack reaches him
    dash: bool = False  # skill 1 would reach him and take the hero where the player is going
    store: int = 3  # the most casts there can be


@dataclass(frozen=True)
class Move:
    """What to do: "cast" (a sword skill), "ult", "dash" (skill 1 at him), "attack", "wait" (`secs`, then look again), "none"."""

    what: str
    skill: str = ""
    secs: float = 0.0
    why: str = ""


def taken_in(skill: str, since: dict) -> float:
    """Seconds until the game takes a press of this sword skill (0: now), by when what was pressed last. How many casts
    are left is another matter."""
    own, ult = since.get(skill, LONG_AGO), since.get("ult", LONG_AGO)
    wait = max(0.0, AFTER_ULT_S - ult, SLIDE_S - since.get("1", LONG_AGO))
    if own < ult:  # pressed after the ult lifted the bar, or with no ult at all
        wait = max(wait, SAME_S - own)
    return wait


def castable(skill: str, left: int | None, ready: dict, since: dict) -> bool:
    """Whether a press of this sword skill now becomes a cast."""
    if taken_in(skill, since) > 0:
        return False
    return left >= 1 if left is not None else bool(ready.get(skill, True))


def due(skills, left: int | None, ready: dict, since: dict) -> float:
    """Seconds until one of these can be cast with what is in the store now (`LONG_AGO`: not before a cast comes back).

    With no number to read, a button that looks spent is taken for spent."""
    if left is not None and left < 1:
        return LONG_AGO
    return min((taken_in(k, since) for k in skills if left is not None or ready.get(k, True)), default=LONG_AGO)


def next_move(s: Situation) -> Move:
    """The best thing to press now."""
    since = {k: s.since.get(k, LONG_AGO) for k in ("2", "3", "ult", "1", "a")}
    blow = max(0.0, BLOW_S - since["a"]) if s.swing else 0.0  # a blow on its way: let it land
    now = [k for k, _ in s.ways if castable(k, s.left, s.ready, since)]
    if now:
        return Move("wait", secs=blow, why="普攻正在出手") if blow > 0 else Move("cast", now[0])

    soon = due([k for k, _ in s.ways], s.left, s.ready, since)
    sword = min(since["2"], since["3"])

    # The ult, once nothing is wasted by it: no cast left, or one that could not go out for a while yet.
    if s.ways and all(kind != "far" for _, kind in s.ways) and s.ready.get("ult") and since["ult"] >= ULT_AGAIN_S and since["1"] >= SLIDE_S:
        spent = s.left == 0 or (s.left is not None and s.left + BACK <= s.store and soon >= WORTH_ULT_S)
        if s.left is None:  # the number cannot be read: when neither button has looked ready for as long as one cast can dim them
            spent = sword >= SAME_S and not any(s.ready.get(k, True) for k in ("2", "3"))
        if spent:
            early = max(blow, ULT_AFTER_S - sword)
            return Move("wait", secs=early, why="马上开大") if early > 0 else Move("ult")

    if s.dash and s.ready.get("1", True) and since["1"] >= DASH_AGAIN_S and soon >= WORTH_ULT_S:
        return Move("wait", secs=blow, why="普攻正在出手") if blow > 0 else Move("dash", "1")

    if s.swing and soon >= BLOW_S and since["1"] >= SLIDE_S:  # there is time for a blow before the next cast (and he is not on his way off: the hero would run after him)
        return Move("attack")
    if soon <= HOLD_S:
        return Move("wait", secs=soon, why="同一个技能要隔一会儿才能再放")
    if soon < LONG_AGO:
        return Move("none", secs=soon, why=f"同一个技能要隔 {SAME_S:.1f} 秒才能再放，还差 {soon:.1f} 秒")
    return Move("none", why="两个剑技能都用完了，等充能（约 3 秒回一次）")
