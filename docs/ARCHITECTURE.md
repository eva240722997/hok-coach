# HoK Coach: architecture

Status: design v0.1, 2026-12-16. The video library and the data contracts exist
as code; everything under "Perception", "Knowledge" and "Coach" is design.

## 1. The idea in one page

The coach is three systems joined by one data contract.

```
  videos you give me                       your own games
  (teaching / pro POV / broadcast)               │
          │                                      │
          ▼                                      ▼
  ┌───────────────────────────────────────────────────────┐
  │ PERCEPTION   video ──► GameState timeline + Event log │   the hard part
  └──────────────┬─────────────────────────┬──────────────┘
                 │                         │
                 ▼                         │
  ┌─────────────────────────────┐          │
  │ KNOWLEDGE                   │          │
  │  teaching ► cards           │          │
  │  pro games ► cases, norms   │          │
  └──────────────┬──────────────┘          │
                 │ knowledge base          │ GameState (JSON)
                 ▼                         ▼
  ┌───────────────────────────────────────────────────────┐
  │ COACH   state + retrieved knowledge ──► advice        │
  │  playbook ─► post-game review ─► (later) live         │
  └───────────────────────────────────────────────────────┘
```

**The contract is `GameState`**: one JSON object describing the game at one
moment (clock, heroes, positions, health, towers, lanes, objectives, recent
events). It is the same idea as Tencent's Think-in-Games (TiG), where a language
model reads the game state as JSON, picks a macro action from a fixed menu and
explains why. The difference is where the JSON comes from: TiG reads it from the
game engine, we have to rebuild it from pixels and sound.

That difference is the whole project. In TiG's results, reasoning models with
no training on the game already pick the same macro action as the human player
75% (QwQ-32B) to 87% (DeepSeek-R1) of the time once they are given a good state;
smaller plain models score 53-67%. So the plan is:

- **Perception gets most of the engineering.** Its quality caps everything else.
- **No model training for the reasoning.** The coach is an API call: state plus
  retrieved knowledge in, advice out.
- **Knowledge comes from your videos**, with every piece of advice traceable to
  the second of video it came from.

Scope: macro play first (where to be, what to take, when to fight or leave),
the same scope TiG chose. Mechanics (combos, skill aim) come later, if at all.

Boundary: the system reads only what is on the screen and in the audio. No
memory reading, packet capture or input automation. It runs on recorded video
first; section 9 covers live use.

## 2. What the screen actually shows

I checked this against real 1080p frames from three public videos (a teaching
video, a first-person ranked game, and a pro player's view re-cut by a
commentator) and the spectator-view screenshots in the TiG article.

### 2.1 Player view

| Region | What it gives | How to read it |
|---|---|---|
| Minimap, top-left | Hero avatars with a coloured ring (red = enemy, blue = ally, green = self), tower icons, minion dots, jungle camp markers, dragon icons | Register to the map, then detect + classify moving things and probe fixed spots |
| Teammate strip, right of the minimap | Four ally avatars, each with a health bar | Fixed boxes: bar fill, grey = dead |
| Target panel, top centre | The locked target: exact HP and max HP ("1749/2800"), four stat numbers, avatar | Digit reader + avatar match |
| Clock and score, top-right | Game time "00:47", team kills "0 vs 0" | Digit reader |
| Own K/D/A, top-right | Three numbers | Digit reader |
| Gold, left edge | One number under the coin | Digit reader |
| Skill cluster, bottom-right | Cooldown seconds on each skill and the summoner spell | Digit reader + dimming |
| Bars over units | Level badge, health fill (green = self, blue = ally, red = enemy), mana, player name; monsters show HP as a number | Bar detector, then fill ratio, digits, name text |
| System feed, left middle | Text such as "空间之灵已刷新" | Text recognition |
| Kill banner, top centre | Killer and victim avatars, kill type | Detector + avatar match |
| Loading screen, before the game | All ten heroes, skins, player names, which five are blue and which red | Card detector + avatar / text match |

Not visible in the player view unless the player opens the scoreboard: other
players' gold, items and cooldowns. Enemies are on the minimap only while
someone on your team can see them.

### 2.2 Spectator, replay and broadcast views

The TiG screenshots show the in-game replay layout: a column of five heroes down
each side with health and status, a playback bar at the bottom, and a minimap
with full vision. Spectating and replays are drawn from the blue side's view by
default.

The KPL broadcast (three frames of the 2026 Summer Final, checked in the survey
of section 12) shows:

- Top bar: kills, tower and objective counts, team gold, clock. It is
  periodically replaced by stat cards, so the clock and gold disappear at times.
- Under it: countdowns for the two objective pits, or "存活" while one is alive.
- Per player: name, portrait, level, health and mana bars, summoner spell icon,
  a ready dot (probably the ultimate). No lasting per-player gold or items.
- Minimap: both teams at all times, the camera rectangle, pit countdowns. Five
  or more avatars stack on each other in fights.

This is the richest source for positions: all ten heroes, always.

### 2.3 What video editing does to the HUD

Each of the three sample videos broke a naive "fixed pixel positions" reader in
a different way:

- **Letterbox**: the game sits in a band with black bars above and below.
- **Crop and zoom**: the commentator's cut slices off the left edge of the
  minimap and the right edge of the settings column.
- **Burned-in subtitles**: a caption band covers the recall and skill buttons.
- **Creator captions**: text overlaid on a corner of the game.

So the HUD position must be found per video, and re-found after every cut. And
every reader must be able to answer "that part of the screen is covered" instead
of returning a wrong number.

One upside: burned-in subtitles are the creator's own corrected transcript. For
teaching videos they are often a better text source than speech recognition.

### 2.4 What each kind of video is good for

| | Teaching | Pro first-person | Broadcast / spectator | Your own game |
|---|---|---|---|---|
| Explained reasoning | Strong | Rare | Some (casters) | None |
| All ten positions | Only when visible | Only when visible | Always | Only when visible |
| Everyone's gold and items | When the scoreboard is opened | Same | Team gold in the top bar; per-player only in occasional panels | Same |
| Decisions of one role, in detail | Good | Best | Good, all roles at once | This is what gets reviewed |

## 3. Design rules for capture quality

1. **Register before reading.** First find where the HUD is in this video, then
   read. No hard-coded pixel positions anywhere.
2. **Use the cheapest reader that works.** Digits in a fixed game font need a
   tiny classifier, not a general text recogniser. Bars need a pixel ratio.
   Detection models are for things that move.
3. **Closed sets per match.** Once the ten heroes are known, "which hero is this
   avatar" is a choice among five, not among 140 heroes and their skins.
4. **Every value carries its own trust.** Value, confidence, source, and one of
   seen / inferred / occluded / unknown. "Unknown" is a valid, useful answer:
   "enemy jungler unseen for 14 s" is exactly what a coach needs.
5. **Fuse over time.** The clock goes up one second per second, kills never go
   down, a hero cannot cross the map in one second. Those rules fix most
   single-frame reading errors for free.
6. **Read the same fact two ways.** A kill shows up in the banner, the score,
   the K/D/A, the feed and the announcer's voice. Agreement gives confidence;
   disagreement is a free bug report.
7. **Remember what is no longer visible.** Last seen position plus elapsed time
   gives where a hidden enemy can be. Observed kill time plus the rules gives
   when a camp or dragon returns.
8. **Nothing is done until it has a number.** Each reader is scored against
   hand-checked frames (section 8).
9. **Big vision model as teacher, small models at runtime.** Claude labels and
   audits frames offline; small local models do the per-frame work.

## 4. Perception pipeline

```
 source video
     │
 ┌───▼──────────────────────────────────────────────────────────────────────┐
 │ P0 Ingest      probe, audio track, preview sheets            [built]     │
 └───┬──────────────────────────────────────────────────────────────────────┘
 ┌───▼──────────────────────────────────────────────────────────────────────┐
 │ P1 Segment     in-game / loading screen / scoreboard / death / talking   │
 │                head / replay-within-video; split on cuts                 │
 └───┬──────────────────────────────────────────────────────────────────────┘
 ┌───▼──────────────────────────────────────────────────────────────────────┐
 │ P2 Register    game rectangle, HUD anchors, minimap-to-map transform,    │
 │                covered regions  ──► LayoutProfile per segment            │
 └───┬───────────┬────────────────┬──────────────────┬──────────────┬───────┘
 ┌───▼────┐ ┌────▼──────┐ ┌───────▼───────┐ ┌────────▼───────┐ ┌────▼──────┐
 │ P3 HUD │ │ P3 Minimap│ │ P3 Main view  │ │ P3 Text        │ │ P3 Audio  │
 │ digits │ │ heroes,   │ │ unit bars,    │ │ feed, banner,  │ │ speech,   │
 │ bars   │ │ towers,   │ │ units, tracks │ │ names,         │ │ announcer │
 │ 2-5 Hz │ │ camps,    │ │ 10-15 Hz      │ │ subtitles      │ │ lines     │
 │        │ │ waves     │ │               │ │ on change      │ │           │
 │        │ │ 5-10 Hz   │ │               │ │                │ │           │
 └───┬────┘ └────┬──────┘ └───────┬───────┘ └────────┬───────┘ └────┬──────┘
     └───────────┴────────────────┼──────────────────┴──────────────┘
                     raw observations: typed, timestamped, with confidence
 ┌────────────────────────────────▼─────────────────────────────────────────┐
 │ P4 Fuse        timeline, hero tracks, voting, hidden-enemy belief,       │
 │                timers, lane state, events, derived features              │
 └────────────────────────────────┬─────────────────────────────────────────┘
        timeline.json   tracks.parquet   states.jsonl   events.jsonl
```

### P1 Segment

Label every second of video: in-game, loading screen, scoreboard open, dead
(grey screen), not the game at all (talking head, slides), or a replay inside
the video. A small image classifier on downscaled frames is enough. Cuts are
found from frame differences and from jumps in the game clock.

### P2 Register

Produces a `LayoutProfile` for each segment:

- **Game rectangle**: remove letterbox bars and static bands.
- **HUD anchors**: a small detector finds the minimap, clock block, gold badge,
  skill cluster, teammate strip and target panel. The HUD is anchored to screen
  corners, so a cropped video loses some anchors and keeps the rest; each corner
  group is fitted on its own.
- **Minimap fine alignment**: match the minimap's fixed terrain drawing against a
  reference image. This gives the exact square and the transform from minimap
  pixels to map coordinates, which position accuracy depends on.
- **Covered regions**: caption bands and cropped-off areas. Readers aimed there
  return "occluded".

### P3 Readers

What a player-view screen holds beyond the minimap avatars, zone by zone, how
each item is read and in what order the readers get built, is in
[CAPTURE_PLAN.md](CAPTURE_PLAN.md) (in Chinese; from one global-client game
watched second by second, 2026-12-16).

**Clock (built, `hok.hud`).** Four digits. Per-frame reading (twice a second),
then a fit of video time to game time in pieces. A piece is a stretch in which
the clock never goes back and never leaps (more than four clock seconds per
video second is a cut, not a fast-forward); a clock that starts over is a new
match. Each piece is one of three kinds. Real time: the clock shows whole
seconds, so every `video time - clock` lies in one one-second band; the match
start is the band's edge, known to a quarter of a second at two samples a
second. Frozen: one clock value on screen for three seconds or more, a coach
stopping the picture to explain. Another speed: commentary videos are often
played faster than the game, and not evenly (1.1 to 1.6 times in the library);
no rate is assumed, the moments at which the clock steps to a new second are
kept and game time is read between them, good to about a second. That fit is
`timeline.json`, and every other observation is keyed to game time through it
(`hok.hud.read.game_time`). A highlight montage comes out as one "match" per
clip; two clips of the same game are not yet joined.

**Finding the fields (built, `hok.hud.layout`).** Every video places the HUD
differently (letterboxed or not, default or customised layout), so the fields
are found per video: on-device text recognition on some thirty sampled frames
finds the clock as the `MM:SS` text that recurs at one place near the top; the
score is the line with "vs" under it; the K/D/A row sits beside the score at
fixed ratios of the clock's width; the gold is the bare number that recurs at
one place, grows slowly and drops a few times a game.

**The digit reader (built, `hok.hud.digits`).** Text recognition reads the clock
and the gold but fails on the score and the K/D/A, which sit between icons
(right in about four and two of eleven trial frames). So the numbers are read
by a detector of the ten digits, given one enlarged strip of the frame per
field; icons, "vs", colons and separators are background to it. It is trained
in two steps. Step one is synthetic rows in some seventy typefaces on real
game backgrounds. That alone is not enough: such a model reads real frames only
just above its threshold, and which training epoch is kept changes the result
on real frames while the synthetic validation score stays flat (section 8).
Step two adds real rows from the library's videos that no person labels: a row
is kept only when the reading agrees with a value the game's rules give. The
clock must equal video time minus match start; kills, deaths and assists never
go down, so over a match the longest never-decreasing series of readings is the
truth and everything out of order is a misread; gold must lie between its
neighbours in a stretch of steady income. Everything that cannot be vouched for
is blurred out of the training picture.

**Cleaning (built, `hok.hud.read`).** The same rules clean the per-frame
readings: score and K/D/A are forced to never go down (which also yields the
list of kills, deaths and assists with their times), and a gold reading is
dropped when it is one digit off from the values around it. Gold really does
jump and fall within a second (a kill, then a purchase), so nothing else is
smoothed.

**Countdowns (built for the player's own respawn and cooldown buttons,
`hok.hud.timers`).** Cooldown buttons and respawn
seconds sit where the player's layout puts them, so they are found by what they
do instead of where they are: a countdown is a number at a fixed place whose
readings all share one `game time + value`, the moment it reaches zero. Game
time, not video time: a countdown runs on the game's clock through a cut and
through a frozen picture. A
once-a-second text sweep of the whole frame (`hok.hud.screen_text`, kept beside
the video for the pop-up text readers to come) is searched for such places, and
each is named by what its countdowns line up with. The player's own respawn
starts when the K/D/A's deaths go up and at no other time. A teammate's respawn
starts when the enemy's kill count goes up, several times more often than
chance (skills are used in fights too, so a cooldown follows kills at about the
chance rate). A cooldown starts again and again from about the same value; the
word printed under the button names it where the layout prints one, and Smite
is the button with its damage printed under it. Text recognition only finds
the places; each place is then read again, twice a second, by the digit reader,
which sees the numbers under a button's slash and the short cooldowns that text
recognition misses. Three rules keep chance out: one place shows one number at
a time (when the two readers disagree and one continues a countdown, the other
is a misread, not the start of another); a countdown must be most of what was
read at its place while it ran (gold or a network delay lines up by chance now
and then, a few readings among many); places less than a text height apart are
one place. The player's own respawn is the place under the client's
death-replay label (查看死亡回放, Death Recap, Rekap Death), which is on
screen exactly while the player is dead. Following deaths is not enough to
name it: the row of teammates to watch appears at the same moment and carries
dead teammates' respawn seconds, and one video's single death was pinned on
that row before the label rule. Without a label (another language) the place
must follow two deaths or more. In a cut video a respawn first seen after a cut
still belongs to the death before the cut, and a death that fell inside a cut
gives its respawn time as a range (`death_in_cut`, `seconds` to
`seconds_at_most`). Not found this way: the red respawn seconds of dead
enemies, and buttons are named only where the layout prints a word under them
(the mainland layouts seen so far print none).

**Other HUD numbers and bars (not built).** Target HP, teammate bars, levels.

**Roster (built, `hok.hud.roster`).** Two sources. The scoreboard of the
mainland client prints a hero name on every row, and the text sweep already
holds every frame's text: a frame with eight or more hero names in two columns
is a scoreboard, and the scoreboard frames of one match vote on its ten heroes.
The player's own row is the one whose player name is printed in gold (teammates
are in the team's colour, the enemy in the other); its column is the player's
team, the left one in every video so far, whichever side the team is on. A
video with several matches gets one roster for each. A hero with several kits
is printed by its family name and stands for all of them. The other source: the
loading screen shows two rows of five hero cards and each card names its hero
in text, so the ten heroes are read with text recognition from an enlarged crop
of each card and matched to the names in `kb/heroes.csv`, English or Chinese:
the global client prints either, by the language it is set to, and the
recogniser reads a card well only with the card's own language first, so both
orders are tried. A card prints the skin's name, the hero's and the player's
one under the other, and the hero's is told by its place (0.31 to 0.33 of a
card's width above the loading percentage on three screens; the skin's 0.40 to
0.43, the player's 0.16 to 0.18), not by which line matches a hero: a skin can
be named after another hero and a player after one too. Every frame of the
screen is read and each seat goes to the hero most of them gave it. The cards
are found from their loading percentages, the player's own card by its gold
name plate, and that card's row is the player's team. Read correctly on the
three global-client recordings that have one; the mainland loading screen is laid out
differently and is not read, which the scoreboard makes up for. With neither (a
montage in which the scoreboard is never opened, or a client in a language the
sweep was not run in), the plan is to
collect avatars from the minimap, teammate strip and kill banners over the first
minutes and match them against the official avatar set. The minimap draws the
hero's default avatar whatever skin is worn (seen for two skinned heroes in the
sample game), so its gallery is one picture per hero; loading cards and the
teammate strip show skin art.

**Minimap.** The global picture, and the most important reader after the clock.

- Fixed spots: for each tower, camp and objective, check whether its icon is
  present at its known map position. No detection model needed.
- Heroes: crop the minimap and enlarge it before detection (the avatars are
  about 40 px across at 1080p, and the whole minimap about 290 px). Ring colour gives the team; the avatar is
  matched against the five heroes of that team. Tracking carries identity
  through fights where avatars stack on top of each other.
- Minions: coloured dots along each lane give the wave position and which way it
  is moving.
- Countdowns: the broadcast minimap draws objective pit timers. Wherever a timer
  is on screen it is read, in preference to computing it from rules.
- Avatar size is not constant: since season S42 minimap avatars play a zoom
  animation, so the detector has to accept a range of sizes.
- Training data: synthetic only. `hok.minimap.synth` pastes hero avatars in
  team-coloured rings onto clean map backgrounds (per-pixel median of real
  minimap crops over three minutes, which removes everything that moves) and
  adds what real videos add: other map colouring, the two pits swapped, the
  map drawn larger than its frame, avatars cut by the edge, stacks, ping
  markers that cover a face, countdown numbers, range circles, corner buttons,
  scoreboard portraits, watermarks, popups, cropping, blur and compression,
  enemy rings that are purple or pink instead of red, and avatars shown as
  the mirror image of the official picture.
  Real frames are for scoring only (`data/golden/minimap/`), so the score is
  honest. Every item on that list was added after a false alarm or a miss on a
  real frame; that loop (score, look at the mistakes, teach the generator) is
  how the reader improves.
- Ring colours, as the user gave them (2026-12-16) and as their screenshots
  show: red is an enemy; blue or pale blue is a teammate; the one green ring
  is the player; a purple or pink ring (two of about thirty enemy rings in the
  screenshots) counts as red, so enemy. What makes a ring purple is not known.
- Two models: a detector with three classes (ally, enemy, self, told apart by
  ring colour, so hue is never augmented) and an identity model over all heroes
  that can be limited to the ten heroes of the match, or to the heroes of the
  avatar's own team once the loading screen has been read.
- Hero classes come from `kb/heroes.csv`: the official mainland list, each
  hero's English name on the global version, and whether the global icon is
  the same picture. Where it differs, both pictures train the same class. The
  global version also has heroes of its own. Some carry a mainland hero's
  skills under another name and face (Ata for 猪八戒, Garuda for 嬴政,
  Lapulapu for 牛魔, Fatih for 曹操, Devara for 司空震): each is a row and a
  class of its own, with the mainland hero in the `kit_of` column, so the
  roster can name either and the coach still knows the skills. Others come
  from Arena of Valor; those without a picture yet (Florentino, Annette,
  Lorion) are listed but are not classes. `uv run python -m hok.minimap.names`
  draws the whole table for checking by eye. So
  does any extra picture in `data/assets/minimap/variants/`: 元流之子 is played
  as a boy or a girl, the official avatar shows both, the minimap shows only
  the one in play, so each half is a picture of its own.
- The minimap is found per video by matching the clean background at several
  sizes (`hok.minimap.locate`) and stored in `meta.json`. Broadcast layouts
  draw a different map and are not found yet.

*Layers under the avatars (built: `hok.minimap.layers`, `uv run hok map <id>`,
output `minimap.json`).* Towers, camps, buffs, the two river monsters and
minion dots are read twice a second at fixed places on a 300 by 300 minimap
with the player's base bottom left. No model: colour rules, the video's own
clean map as the reference, and rules over time.

- A place under an avatar is "covered", not "empty". A frame whose map differs
  from the clean map everywhere (a panel, a big portrait, the scoreboard) is
  not a minimap frame. A tint over the whole map (the screen going red at low
  health) is taken off before colours are read.
- **A tower's icon shows its health.** It is filled with the team colour from
  the foot up, and the part above the remaining health is emptied: a dark red
  outline for an enemy tower, a dark shape for an ally. A tower can stand at
  its last sliver for minutes; only plain map means it fell. So a tower reads
  `up`, `low` (drained icon) or `down`, and the fall is placed between the
  last standing and the first `down` reading that stays. Counting team colour
  alone reported drained towers as fallen.
- Camp and buff markers are orange on the global client and yellow on the
  mainland one. The countdown before a buff or a river monster comes back is
  read by the HUD digit reader and fitted to the moment of zero.
- **The first tower of each side lane stands at one of two places.** The
  player's own first recording (2026-12-17) was the first game seen from the
  side that has 发育路 below, and a test the reader failed: of the four first
  towers of the side lanes, two were never once read standing in 874 frames
  and one was called fallen two minutes before it fell. Their icons are 11
  to 16 px (of 300) from where the table has them. The two side lanes are
  not alike: the first towers of 对抗路 stand further out along their lane
  than those of 发育路 (0.24 to 0.27 of the map from the lane's corner
  against 0.20 to 0.22, in both kinds of game), and the map is drawn turned
  for one of the two sides. Everything else is where the table has it: the
  other fourteen towers and the bases within 0.009, the camps and buffs
  within 0.005. `layers.TURNED` is the table with those four at the places
  measured in that game, and `layers.sites_on` picks the table at whose four
  places the clean map has more of an icon's colour (five games, on the map
  of each one's first three minutes: 886 pixels against 359 for the turned
  one, 392 to 756 against 111 to 309 for the four others). Read again, every fall but one lies where the screen's own
  announcement or the icons, looked at by eye, put it (对抗路's enemy first
  tower low from 10:10 and down by 10:43, announced at 10:43; our 发育路 first
  tower down 9:34 to 9:40, by eye between 9:36 and 9:40). The one: our
  对抗路 first tower stood emptied for half a minute under minions and
  portraits and is given as falling between 6:56 and 8:10, when it fell at
  7:31 to 7:34. Left as found in that game: a tower with a third of its
  health showing was read as up, not low, for two minutes; an enemy was
  named once at the map's edge where part of the main view shows (0.47
  sure); and the places `state` names zones by are still the first table's.
  One game of this side is not a score.
- **Which river monster is which is read; which buff is which is not drawn.**
  The pit with the gold icon holds the Tyrant (暴君, 小龙 to a player), the
  one with the purple icon the Overlord (主宰, 大龙). The fusion takes what
  most readings of a pit have said so far, and from the Tyrant's side names
  the side lanes: the marksmen's lane (发育路) is beside it, and the other
  (对抗路) beside the Overlord, as the player has it ("发育路是金色小龙那一边
  对抗路是紫色大龙那一边"). Which side of the map that is, is read in each game
  and never taken as the upper or the lower; in five games the nine
  marksmen of both teams were seen during laning on the Tyrant's side lane
  only. Four have the Tyrant on the upper side. The fifth, the player's own
  first recording, has it on the lower: its minimap was looked at by eye at
  1:40 and 4:10 (the purple icon upper left, the gold one lower right, both
  marksmen on the lower lane), and the states name the lower lane 发育路 from
  0:06 to the end. The four buff
  markers are drawn alike, so red and blue go by the place: a player sees his
  own red buff on the bottom side of his jungle and the enemy's on the top
  side of theirs. That was settled by looking at each buff in the main view
  (the monster, and the icon of the target bar), not from memory of the game:
  the memory said "the red buff is beside the marksmen's lane", which holds
  for one side only.
- **Some of a monster's colour at its pit is not the monster.** In the minute
  before it comes, its countdown is printed over the pale icon in the
  monster's own bright colour, and those digits were read as the monster being
  there: the coach called the 小龙 at 3:35 of a game in which it came at
  4:00. Measured at the 300 px map: the digits are up to 130 px of gold or 95
  of magenta, a live beast 230 and more of gold, and under the dragon's digits
  the pale icon still shows whole. The pale icon with digits over it now reads
  as away, which also hands those frames to the digit reader.
- Minion dots count only on a lane, outside avatars and tower icons, and where
  the surroundings are the map. The first dots near the own base give the wave
  starts.
- Events come out with game time from `timeline.json`: tower falls with the
  window they happened in, `low_from`, camp and buff cleared and back, river
  monsters taken, wave starts per lane.

*Who is dead (built: `hok.hud.deaths`, `uv run hok dead <id>`, output
`deaths.json`).* An enemy who is not on the minimap is out of sight or dead,
and the coach's call is the opposite in the two cases (the first version told
the player not to start the river monster while three enemies were dead). The
game draws which, beside the minimap: a row of the four teammates' portraits
in blue rings, a dead one grey with a white number, and under it the dead
enemies as grey portraits in red rings with red numbers, the seconds until
each is back.

- Both rows are found per video: players scale and move them (radius 22 to 25
  px in the three games, the number under the centre by 0.6 to 1.0 radii).
  The enemies' row is where red rings turn up most often right of the minimap;
  the teammates' is the four blue rings above it.
- The enemies' row is packed from the left in the order of return, so a
  portrait has no fixed place. **The number of rings is the reading to trust**;
  the number printed on a portrait is misread often enough (a first digit
  dropped, the same wrong digit for seconds on end in a low-resolution video)
  that it only settles which portrait came or went when it is clear, and a
  video in which fewer than 0.7 of the portraits gave a number at all has its
  countdowns ignored.
- Which enemy a portrait is: the avatar identifier is unsure of a grey face
  alone (0.26 to 0.41 for its first choice among five). So every frame of a
  portrait is added up, set against what the identifier makes of any grey
  portrait, and the dead are named together, no hero twice, with the minimap
  as a second witness: who left the map as the portrait came up, and who has
  been seen on it since. A name below 0.9 confidence goes to the coach marked
  as not sure.
- A teammate's place is fixed, but whose it is is not the loading screen's
  order in every video: the four are dealt to the four places by the identifier
  on forty frames of play.
- **Panels are the hard part.** The big map and a teleport's picture sit on the
  portraits; the scoreboard and the shop slide in under the teammates' row,
  over the enemies', and dim the screen. Under each, portraits "vanished" and
  teammates "died". A teammate's portrait is the same picture all game, dead or
  alive, so the row counts as on screen only while most places still show
  theirs (the upper part, where no number sits) and the screen is not dimmed;
  otherwise the frame is no reading and the fusion holds what it knew.
- The player's own death is not read here: it comes from the respawn timer
  (`timers.json`).

**Main view.** Health bars over units are rigid, regular shapes, far easier to
detect than 140 heroes times their skins. Detect bars first, read level, health
and mana from each, then attach the unit beneath. Hero identity comes from
linking the on-screen unit to the minimap: the camera angle is fixed, so screen
position maps to map position once the camera centre is known. Full unit
detection and tracking (minions, monsters, skill effects) comes after that and
matters more for mechanics than for macro play.

**Text.** System feed, kill banner text, player names, and burned-in subtitles.
Run only when the region changes.

**Audio.** Speech recognition for coaches and casters (section 6). Later, the
announcer's fixed voice lines as a second source for events.

### P4 Fuse

- **Hero tracks**: one track per hero, smoothed, with a speed limit. Assignment
  of detections to heroes uses appearance and motion together.
- **Hidden enemies**: from the last sighting, grow the area the hero could have
  reached. The coach sees `last_seen: {zone, seconds ago}` and
  `can reach me in N s`.
- **Timers**: camp and objective respawns from observed kill time plus season
  rules; death timers; summoner spells seen being used.
- **Lane state**: wave front position, push direction, which waves are due.
- **Events**: kills, towers, objectives, fights, recalls, enemy missing or
  spotted. Each event lists the sources that agreed on it.
- **Derived features**: numbers advantage by area, who is missing, tower and
  objective difference, game phase.
- **Season rules** live in one versioned file (`rules/<season>.yaml`): spawn
  times, respawn periods, protection windows. These change between seasons, so
  each video is tagged with its season.

Built of the above for the coach (2026-12-17, in `state.py`, with the constants
measured in the three sample games and not yet in a season file):

- when a camp of the player's side is due back: the game time it was read as
  taken, plus 70 s for a small camp and 90 s for a buff, once it has stayed
  away 6 s, and dropped when it is 6 s overdue and still away. A countdown
  the map shows is believed first. Before 0:30 every camp is due at 0:30.
  Not for the enemy's camps (section 8);
- the minion clock: a wave leaves each base at 0:15 and every 33 s and is at
  the middle of its lane 18 s later;
- who is beside the player: heroes seen in the last 5 s within 0.15 of the
  map of him;
- the sources of gold he could be at soonest: every camp that is up or has a
  return time, and every wave whose place is known, with the walk to it in a
  straight line at 0.04 of the map a second, the wait for it, and the heroes
  within 0.12 of it; ordered by the longer of the walk and the wait, the
  first six. A dead player's walk starts at his base;
- how long the towers are still protected: until 4:00, on the player's word;
- which enemy is the mid laner and which the jungler (`_roles`,
  `derived["enemy_roles"]`). The screen names nobody's role. From 0:33, when
  the first waves meet, to 4:00 each whole second an enemy is seen on a lane
  or at one of its towers is counted for him and that lane. A side holds its
  lanes one way: one hero in the middle, one alone on a side lane, two on the
  other, and the fifth, who holds none, in the jungle. Every such fit of the
  five is tried, and a fit explains the seconds its four laners were seen on
  their own lanes. A role is named once the best fit explains 10 s more than
  the best that gives the role to someone else, and keeps being worked out
  until 4:00. The plain rule, that the jungler is the enemy least seen on a
  lane, was too close in one game of three: an enemy shows only where the
  player's side can see, and there a jungler who ganked twice had been seen
  on lanes for 15 s and the holder of a quiet lane for 19.

  | Game | Mid laner named at | Jungler named at | Right |
  |---|---|---|---|
  | 澜 | 0:52 | 1:42 | both |
  | 莱西奥 | 1:38 | 2:13 | both |
  | 李白 | 0:45 | 0:49 | both |
  | 影 (read after the rule was fixed) | 1:15 | 1:15 | both |

  No wrong hero was named for a second in any of them, at any lead tried from
  6 to 20 s. Who is right was read by eye off a second-by-second chart of
  where each enemy was seen, not off anything the game says. The fourth game
  was run through the readers for this and none of its check sheets was
  looked at. Not covered: a side that swaps lanes, and a game joined after
  4:00, where nobody is named;
- until the lanes say, a guess at the same two from the first second
  (`hok.heroes.usual`, added in `brief` and marked `role_by: usual`). The
  game's official hero list (pvp.qq.com's `herolist.json`, read 2026-12-17)
  gives each hero a class and the lanes he is usually played on, the main
  one first; `tools/official_heroes.py` writes them into `kb/heroes.csv`
  (140 of its 148 heroes are on the page). The five places of a side are
  shared out among its five heroes every way there is, a way costing each
  hero the position of that place in his own list, and a role is named only
  when every cheapest way gives it to the same hero. In the four games it
  named both for each from the first state (0:00 to 0:04) and all eight were
  the ones the lanes later showed. It is a guess: a side with two junglers,
  or a hero played off his usual lane, names nobody or the wrong one until
  the sightings replace it. A hero played in several kits (元流之子) is known
  only by what all his kits share, which is nothing;
- `fight`, when heroes gather around the player: at least two of each side
  and five in all within 0.2 of the map of him, himself counted (a lane's two
  against two is not one). It gives how many against how many, the teammates
  who stand nearer the enemies than he does (the foremost first; none, and he
  is the foremost), the enemies nearest first with their class and the walk
  to him, and the enemies alive and out of sight. In the four games such
  moments are 6% to 18% of a game in 11 to 23 spells, and 14 to 24 of a
  game's 32 to 48 kills came within 10 s after one. Nothing in it is checked
  against hand-labelled fights;
- `watch`: the two of them as the enemies' own entries have them, and for one
  who is alive and has been seen, the walk from where he was last seen to the
  player. One unseen for longer than that walk has had time to arrive.

### Outputs per video

| File | Content | Rate |
|---|---|---|
| `timeline.json` | Video time to game time, match boundaries, segment labels | per segment |
| `deaths.json` | The portraits of the dead beside the minimap: rings, numbers, who each looks like, which teammates are grey, whether the row is on screen | 2 Hz |
| `tracks.parquet` | Hero positions | 5-10 Hz |
| `states.jsonl` | Full `GameState` | 1 Hz |
| `events.jsonl` | Event log | per event |

## 5. The GameState contract

Defined in `src/hok/schema/state.py`, with a worked example in
`docs/examples/gamestate.json` (illustrative values, generated from the schema).
The parts:

| Part | Fields |
|---|---|
| Time | `video_time_s`, `game_time_s`, `match_id`, `patch` |
| Point of view | layout (player / spectator / broadcast), side (blue / red), which hero is "me" |
| Score | kills per team |
| Heroes x10 | hero, team, role, player, position + named zone, alive, respawn, health, level, gold, K/D/A, items, ultimate ready, summoner spell cooldown |
| Me | gold, mana, skill cooldowns, locked target |
| Map | towers, lane states, jungle camps, objectives |
| Recent events | last minute or so |
| Derived | features computed by fusion |

Two conventions:

- **Uncertain values are wrapped**: `{"v": 0.62, "conf": 0.9, "state": "seen",
  "age_s": 0}`. For a hidden enemy the position reads `{"v": {...last seen...},
  "state": "inferred", "age_s": 14}`.
- **Positions use the player's own frame**: own base at (0, 0), enemy base at
  (1, 1), as the minimap draws it in all three sample videos. The side is stored
  separately because lanes and dragon pits are not symmetric between sides.
  Lanes are named by function (clash / mid / farm), never top / bottom.
  Confirmed by the survey: the red side's map is rotated 180 degrees so the
  player's base is always bottom-left; for blue the farm lane is the bottom
  lane and the clash lane the top, for red the reverse; the Tyrant pit is
  always on the farm-lane side and the Overlord pit on the clash-lane side.

The coach does not get the wrapped form. A renderer turns it into compact TiG
style JSON: plain values where confidence is high, `"unknown"` where it is not,
zone names instead of coordinates.

## 6. Knowledge pipeline

Two kinds of learning, because the two kinds of video teach differently.

### 6.1 Teaching videos: what coaches say

```
 video ─► transcript ─► chapters ─► grounding ─► cards ─► merge ─► playbook
```

1. **Transcript.** Speech recognition and subtitle reading are run both, then
   merged line by line, with the glossary (`kb/glossary.yaml` plus official
   hero, item and spell names) correcting game terms. Subtitles win where they
   exist. *Built so far: the subtitle reader only (`hok.knowledge.subtitles`,
   `uv run hok subs <id>`, score in section 8). All twenty teaching videos in
   the library carry burned-in subtitles, so speech recognition has not been
   needed yet. For a video without them, `uv run hok subs <id> --captions`
   takes the caption file saved at download (the uploader's, or the site's
   automatic ones). An article or pasted text is a source too
   (`hok.knowledge.text`, `uv run hok text <file or link>`): it is registered
   as `art_<hash>`, its transcript is its sentences, numbered, and its cards
   cite sentence numbers where a video's cite seconds.*
2. **Chapters.** Split the transcript into topics.
3. **Grounding.** For each chapter, attach what was on screen: a few keyframes,
   and from perception the game clock, the heroes and the map state. "At this
   point you should..." becomes "at 1:45, as jungler, after the second camp...".
4. **Cards.** Claude turns each chapter into knowledge cards
   (`src/hok/schema/knowledge.py`):

   | Field | Meaning |
   |---|---|
   | `situation` | When this applies |
   | `advice` | What to do |
   | `rationale` | Why it works |
   | `exceptions` | When not to |
   | `roles`, `heroes`, `vs_heroes`, `phases` | Where it is relevant |
   | `macro_actions` | Ids from `kb/taxonomy.yaml` |
   | `trigger` | Optional condition over GameState, for automatic alerts |
   | `evidence` | Video id, time span, the coach's exact words, frames |
   | `confidence`, `patch`, `status` | How much to trust it |

   Rules for this step: only what the coach said or clearly showed, no outside
   knowledge mixed in; the exact quote and time span are mandatory; text stays
   in the source language. The working rules are in `docs/CARDS.md`, and
   `uv run hok cards` fails any card whose quote is not in the cited video
   inside the cited span.
5. **Merge.** A new card that repeats an existing one adds its evidence there
   and raises confidence. A card that contradicts one is kept and both are
   flagged. Nothing is overwritten silently.
6. **Playbook.** Per role and hero, an ordered study guide generated from the
   cards, with links back to the video moments. This is the first thing you can
   use, and it needs almost no perception. *Built: `hok.knowledge.playbook`,
   `uv run hok playbook <name>`. Merging is done in the outline, by hand: cards
   that make the same point go on one line. Raising `confidence` from agreement
   and flagging contradictions are not built. On 2026-12-16 the twenty teaching
   videos gave 1,116 cards (1,367 quotes, each found in its transcript: 1,101
   word for word, 266 with a misread character put right) and five guides: mid
   (493 cards, ordered by the course of a game; 33 points join several cards,
   25 of them from more than one video), general, jungle, farm lane and clash lane (in the order of their
   videos, not yet merged by topic).*

### 6.2 Pro games: what strong players do

1. Perception turns the game into tracks, states and events.
2. **Norms** by role and game time: where they stand, when they first rotate,
   when objectives are taken, gold curves.
3. **Decisions.** At each decision point (after a kill, when a wave is cleared,
   30 s before an objective, on respawn) store the state and the macro action
   the player then took. Labels follow TiG's method: the action is written back
   onto the seconds leading up to it, and when two overlap the more important
   one wins. Tencent's JueWu-SL gives a starting order of importance: push
   tower, fight, farm lane, farm jungle, return, move. It also gives a second
   label that needs no action list: the map cell where the player's next series
   of attacks happens, which can be read straight from tracks and events.
4. **Case library.** The coach can look up "in situations like this, pros did X
   in 8 of 10 cases".
5. When casters or the player explain a play, that speech goes through 6.1 and
   is linked to the decision.

### 6.3 Who does the distilling

The step takes a prepared bundle (transcript chunk, keyframes, perception
summary, taxonomy, glossary) and returns cards in a fixed schema. Two ways to run
it against the same bundle:

- **In a Claude Code session**: I read the bundle and write the cards. No setup,
  good for the first videos while the card format is still being tuned.
- **Claude API**: for volume and for anything that must run without a session.
  Structured outputs keep cards valid against the schema, the Batches API halves
  the price for work that can wait, and prompt caching covers the fixed prefix
  (instructions, taxonomy, glossary). Default model `claude-opus-5-5`; a cheaper
  model for bulk passes is a cost decision for you to make once there are
  numbers.

## 7. Coach

One engine, three ways to use it.

```
 GameState ─► triggers (rules, instant) ─────────────────┐
     │                                                   ├─► advice
     └─► retrieve cards + similar pro cases ─► Claude ───┘
```

- **Triggers**: card conditions and timers evaluated directly on the state.
  Instant, no model call. "Tyrant in 30 s", "enemy jungler unseen 15 s and you
  are past the river".
- **Retrieval**: cards filtered by role, hero, phase and situation tags, plus
  the nearest pro decisions.
- **Reasoning**: state JSON and retrieved knowledge go to Claude, which answers
  in TiG's shape: a short analysis, then one instruction.

| Mode | Input | Output | Needs |
|---|---|---|---|
| Playbook | Knowledge base | Study guide per role and hero | 6.1 only |
| Replay | A recorded game and its `state.jsonl` | The calls a live coach would have made, in a page beside the video | Fusion, and an OpenAI key or a Claude API sign-in |
| Review | Recording of your game | Timestamped moments: what happened, what the cards say, what pros do, and the two or three habits that cost most | Perception on your footage |
| Live | Screen during play | Spoken short calls | Review working well first |

**Replay is built** (`hok.coach`, `hok.web`; `uv run hok serve`, then
http://127.0.0.1:8791). The page plays a recorded game. On the left the state
of each second goes by as JSON (the short form of `state.jsonl`) under the
video and a drawing of that state; on the right the coach speaks. Every five
seconds of video (3 to 30, chosen in the page) the page asks the server for a
call at that video time, and the server builds what the model is told from the
states up to that time only: the state of every second since the page last
asked, one line a second with the newest last (five lines at the default, at
most sixty), and what the coach said in the last two minutes. The first
version sent the one state of the moment with two earlier positions; the user
asked for the whole stretch (2026-12-16), so that a movement or a reading that
shows in one second only can be told from one that lasts.
It is the live loop run on a recording, so the calls can be judged against
what happened next, with no game client involved. `uv run hok coach <id> --at
6:40` does one call from the command line; `--dry` prints what would be sent.

What the model is given, and what it answers:

- Ahead of everything that changes, and cached by the API from call to call:
  the coach's rules and the guide of the player's role (`coach.knowledge`), one
  line a card with its id, title, when, what and why, in the guide's order,
  without the quotes. Cards about a hero other than the player's are left out.
  23 000 to 55 000 characters, depending on the role.
- **A preset is a role and a hero** (中路 妲己, 打野 刘备), from the player's own
  list in `kb/player.yaml`; the page's menu offers each, with how many cards the
  coach has about the hero (`uv run hok presets`). The player asked for it
  (2026-12-18): not the lane's knowledge alone, but the hero's, "tricks
  experience from professional", and advice on the hero's own position, fights
  and items. The guide then opens with a section of the hero's own
  (`knowledge.digest`): every card about playing him, from whichever guide
  holds it, filed under what it is about (skills, lane, ganks, fights and
  position, items, matchups; `knowledge.topic`, which sorts and adds nothing).
  His cards are in that section only, and a card an outline left out stays out.
  The rules (按这个英雄教) have a hero's card stand before the role's on the same
  matter, a fight read with the hero's cards on position first, and items named
  only as a card names them, with its condition, in a briefing or while the
  player is dead and can shop. The preset's hero is the player's word: it
  stands against the hero read off the screen (`Game.seen`), and the coach is
  told when the two differ. A hero no video has taught has no section, the
  first line of every question says so, and the coach teaches the role: on
  2026-12-18 that was 14 of the 20 presets (all six junglers among them). A
  teaching video of the hero is what fills one: the same day five videos of
  刘备 gave him 42 cards (114 in all, the rest a jungler's thinking in three
  losing games), which left 13 without.
  The first jungler with cards showed three things. His clearing was filed
  under a heading that named waves only: it is now 对线、清线和刷野, and a card
  about key presses while clearing stays under skills. The coach put his
  opening route (a card with a second of the clock in it) and his settings
  into the briefings of 2:00, 4:30 and 9:30: the rules now have a card for
  the opening stay in the opening, and a settings card be named in the
  opening briefing only (asked again at the same moments, and at 13:05 of a
  game not looked at, neither came back). And an item bought against one
  enemy hero is filed under 对位: a card about an item or runes says 出装 or
  铭文 in its own words (`knowledge.about_gear`, `docs/CARDS.md`), and such a
  card is asked about at a death only in a game that has that enemy.
  While the player is dead the coach is asked about items outright
  (`agent.shopping`): the hero's item cards that no call of this game has
  rested on yet are listed at the end of the question, until he has been told
  something since he died. The rules alone had not done it: of the first three
  deaths asked about under the 西施 preset, one was answered with an item.
  Runs, all on the player's own game (as 妲己, and again under the 西施 preset),
  24 questions to deepseek-flash: the opening briefing led with the hero's own
  card; in fights the call was where to stand, resting on the hero's cards
  ("靠鲁班身后，别站最前面"); a later briefing carried two of the hero's item
  cards. The first scoring of a death not looked at before (13:01): under 西施
  the call named the item a card gives against an assassin, with that
  condition, the enemy's jungler being one (the first asking, 15 s earlier, was
  answered and held back by the pause between calls, so it was asked again); as
  妲己, whose one item card is about the first wave, the coach said nothing and
  wrote that the card did not apply. One earlier call had dropped its card's
  condition ("大后期"). Under 打野 刘备, 12 more questions on two recorded
  jungle games: the opening call was his own ("回蓝区，24.5 秒存一技能"), dead
  at 2:56 the call was the first items of his build, and dead at 12:32 of the
  game not looked at before it was the item a card gives against much magic
  damage, the coach reading "特别多" as "偏多" of a line-up with one mage.
- The answer is JSON held to a schema: what matters most right now, whether to
  speak, the fact that set the call off (12 characters at most, or nothing),
  the call itself, which is an action (16 at most), how urgent, and the ids of
  the cards it rests on. An id that is not in the guide is dropped and shown
  as dropped; a call with no card is marked as resting on the state alone.
  Beside a call the page shows each card's advice and the coach's own words,
  with the link to the second they were said.
- **A call says what to do.** The first version's line could be a bare fact,
  and the player's verdict on it was: "米莱狄进上野了": and the advice? (2026-12-17).
  Asking for "a line that can be acted on" had not been enough at low effort,
  so the fact and the action are two fields, and a call without an action is
  not said.
- **The coach teaches, it does not only watch the map.** The first version
  spoke when the minimap changed, which is what the state mostly holds, and the
  player found it "guidance based on pure minimap info": the cards about
  skills, waves and trades were in the prompt and never came up. Two changes.
  A card whose "when" is met (a game time, a condition) is now a reason to
  speak by itself, map change or not. And a game is cut into the stretches the
  guides cut it into (`STAGES`: the opening, the two halves of laning, the
  first dragon, after laning, the ten-minute dragon, closing); a few seconds
  before each begins the same call is also asked for a briefing of how the
  player's hero and role play it: up to six points, the hero's own first, each
  resting on at least one card. A point with no card of the guide is dropped
  by the server, so the briefing is what the coaches taught. The answer also
  names what the player would want to know and the knowledge base does not
  say ("知识库没讲莱西奥一级学什么"), which tells him what to feed it next.
  The briefing is pinned above the calls and given back to the model on later
  ticks of the stage, so the calls build on it and do not repeat it.
- **It weighs how the sides stand.** Each state says the lead in kills and in
  towers, how many of each side are alive, and how often each hero has died
  (from the portraits; the player's own from his K/D/A). The rules say what
  ahead and behind change. The two teams' gold is not among these: the screen
  shows it only in the scoreboard panel, which no reader reads, and the coach
  is told so and told not to speak of gold leads.
- **A mode is what the player wants out of the game** (`MODES`, added
  2026-12-17 at the user's request). The standard mode coaches the game as
  the guides teach it. 极速刷钱 (`gold`) has one aim, in the user's words
  "每分钟一千经济", with every decision made around it. It is three things.
  A section of rules of its own, placed after the general rules and ahead of
  the guide, so that a mode is one cached text: gold comes before every other
  consideration; where it comes from in the state (the wave no teammate is
  on, camps that are up or about to return, river monsters and towers when
  they are safe); keep the player moving to the next source before he has
  finished this one; no detours and no fights that pay nothing; do not die.
  A line at the top of each question with where his income stands: earned so
  far, the rate over the game, what the target would have him at, and the
  last minute. And on the page, a strip with the same numbers for every
  second. The briefing of a stage becomes its farming route, and still stands
  on cards. The page starts a new session when the mode changes, so the coach
  does not carry calls made for another aim.

  The numbers in the mode's rules are measurements from the sample games, not
  memories of the game (section 8 has the tables). A player earns about 3 gold
  a second while dead (eight deaths in three games: 2.4 to 5.3 a second, and
  once 9.5, which was not looked into), a fifth of the target rate. A game
  that ended at 999 a minute was not at 1000 from the start: the jungler of
  the first sample game had 782 a minute at 2:00, 938 at 4:00 and passed 1000
  at 10:00, and the coach is given that curve so that it does not call the
  first minutes a failure. And what each source pays: a small camp about 60
  every 70 s, a buff 100 to 135 every 90 s, a wave eaten whole 220 to 270
  every 33 s, a kill 150 to 200, 155 a minute that comes by itself. The sum
  the coach is given follows from those: a player's own jungle taken the
  moment it comes back is at most about 500 a minute and a lane 400 to 500,
  so either alone is 550 to 650 with what comes by itself, and 1000 takes
  both, and kills and towers besides.

  The mode was judged and rewritten the day it was made (2026-12-17, the user:
  "be the judge to do another iteration of investigation to make it better").
  The first rules treated a kill and a step into the enemy's jungle as
  gambles ("没把握的人头不追", "有敌人看不见…不要赌"). Run over stretches of
  the three sample games with each call set beside what the player did in the
  next half minute (`coach.judge`, `hok judge`), that coach sent the player
  away from enemies beside him seven times when his group was no smaller than
  theirs, and five of those times he stayed and made a kill within the half
  minute. Kills were 24 % of the pro jungler's income. In lane it spoke at
  every question, a third of the time to say what the marksman was already
  doing, and it sent him to a camp while the wave was on the lane. What was
  changed:

  - the state works out what the model was getting wrong by arithmetic over
    coordinates: `farm`, `near_me`, `wave` and `camps_back_est_s` (P4);
  - the rules give the payouts and the sum above;
  - the next source is the first safe one in `farm` that no teammate is on;
  - a laner is on his lane when the wave is, and takes a camp only in the gap
    before the next wave reaches the lane;
  - a fight and the enemy's jungle go by numbers: the player's group (he and
    the teammates beside him) against the enemies who could be there. The
    coach cannot see health, so when enemies are beside him and he is not
    outnumbered it keeps quiet or says the count; outnumbered, or alone in
    the enemy's half with an enemy on him, it calls him out at once. An enemy
    whose place is not known is not a reason to call him off;
  - silence while he farms where he should, and nothing said twice.

  Section 8 has what the judging counted before and after, and what it could
  not show.
- It is told what the state does not hold (health, mana, levels, items, the
  teams' gold, who killed whom, who lanes against whom), and it gets the
  game's names: 小龙 and 大龙 by the icon in each pit, each side's red and
  blue buff, and which side lane is 发育路.
- A hero's skills, combos, builds and counters come from the cards only. The
  model knows the game from elsewhere, and the rule is that it does not use
  that for anything a card would have to say.
- It is told how to read the dead: a hero marked `dead` is not missing and is
  left out of every count until he is back; `revived_s` is a hero back from the
  dead and not seen since, setting out from his base; `alive_count` is how many
  of each side are alive, and a second without it is a second in which the
  portraits were not read. A name marked `sure: false` means one of that side
  is dead for certain and which one is the weaker reading.

Not built: rule triggers (every call goes through the model), retrieval finer
than role and hero (the whole guide is sent each time), pro cases.

The model is OpenAI's `gpt-6.2-sol` at low effort, by the user's choice of
provider (2026-12-16: "use gpt model"; the key is `OPENAI_API_KEY`). `--model`
takes another GPT model, or a Claude one (`claude-...`), which goes through the
Anthropic SDK and where a request the model declines is run again by the API
on the model Anthropic recommends (`fallbacks: "default"`). Both are told the
same thing and held to the same answer. What goes out is text only, the state
and the guide, and OpenAI is asked not to keep the call (`store: false`).

DeepSeek's `deepseek-flash` was added on 2026-12-17 at the user's request, and
the page's model label became a menu (`agent.OFFERED`): the server keeps one
coach a model, a tick names its model, and what was said in a game is the
session's, so another model picks the game up where the last one left it.
DeepSeek's API takes the OpenAI SDK's chat calls at `https://api.deepseek.com`,
and differs from the other two in four ways the coach has to know:

- It takes no schema for the answer, only `response_format: json_object`. The
  answer's fields are written out at the end of the fixed part of the request
  (`agent.shape()`, built from the same `ANSWER` the others are held to), and
  a field it leaves out when it has nothing to say is read as empty. An answer
  that cannot be read is asked for once more (`agent.AGAIN`), both askings
  counted in the cost; the start of one that still cannot be read is kept
  beside the error (`raw`).
- It caches the start of a request it has seen before by itself, with no
  breakpoint to set and no charge for writing; `usage.prompt_cache_hit_tokens`
  says how much was read. The rule that the fixed part stays byte-for-byte the
  same is what makes it hit.
- Its price doubles in its peak hours (01:00 to 04:00 and 06:00 to 10:00 UTC,
  Monday to Friday; `agent.PEAK`), so the estimate beside a call goes by the
  time of the call. Chinese public holidays are off-peak all day and are not
  known to the coach: the estimate runs high on them.
- The OpenAI SDK reaches for `OPENAI_API_KEY` when it is given no key. The
  coach gives DeepSeek's client `DEEPSEEK_API_KEY` or nothing: without it the
  call is refused here (`NoSignIn`) and OpenAI's key never goes to DeepSeek.

Its list price (read 2026-12-17) is $0.15 in, $0.60 out and $0.003 for cached
input, per million tokens off-peak.

Measured on 2026-12-18 with real calls, the pro jungle game 2:29 to 3:29 in
the 极速刷钱 mode, a question every 5 s (13 questions a run, off-peak):

| Model, effort | A call | Output tokens | Answered | Spoke | A call costs |
|---|---|---|---|---|---|
| `deepseek-flash`, low | 5 to 50 s (10 median) | 600 to 4 700 | 11 of 13, 2 past the 30 s limit | 10 | about $0.0018 |
| `deepseek-flash`, none (first run) | 0.8 to 4.2 s (1.3 median) | 80 to 150 (450 with a briefing) | 10 of 13, 3 unreadable | 10 | about $0.0007 |
| `deepseek-flash`, none (second run) | about the same | about 100 | 13 of 13 | 12 | about $0.0007 |
| `gpt-6.2-sol`, low (the earlier judged run) | 2.1 to 8.4 s (2.9 median) | 70 to 150 (430 with a briefing) | 13 of 13 | 5 | about $0.012 |

What followed from it:

- Thinking does not fit in the tick, so `deepseek-flash` is asked without it
  unless an effort is chosen (`agent.EFFORT_OF`); the page's menu shows each
  model's effort.
- The three unreadable answers of the first run did not come again in 19
  further questions (6 replayed, 13 in the second run), so what DeepSeek wrote
  in them was never seen. Its own documentation says its JSON mode sometimes
  answers with blank space and to ask again; that is what `AGAIN` does. The
  retry has only been run against a scripted answer.
- The guide's 34 432 tokens (by DeepSeek's count; 42 118 by OpenAI's) were read
  from its cache on every call after the first of a run.
- It speaks at almost every question where the GPT model stays silent while the
  player is already doing the right thing, and it calls camps 野猪 and 蓝区动物,
  words the state does not give it. The rules were written and judged on the
  GPT model; nothing in them has been changed or judged for this one.

Four rules from the player's word (2026-12-17). Each came from a call the page
had just made, and each is a rule of the game that no reader gives the coach:

- "before minute 4 ... tower has protection". Asked at 0:56 to 1:11 the coach
  had said 点塔 and 压塔 three times, on a card whose coach spoke at 3:33 of his
  own game. The state now says `towers_protected_s` until 4:00
  (`state.TOWERS_PROTECTED_S`: the player's word, since neither the minimap nor
  the HUD draws the protection; in the three sample games no tower fell before
  4:08, and two had lost health before 4:00), and while it is there the rules
  allow no call to hit a tower. A card that says to hit one waits.
- "打什么野是根据我位置决定的 ... 前期是不该打这些野的 只能打小野": the coach had
  sent a marksman to the red buff at 4:32. A buff is the jungler's. A player in
  another role is not shown one in `farm` before 6:30 (`agent.LANER_BUFF_S`),
  and the rules have him take small camps only, between waves. The time is
  measured: in the three games every buff of the player's side that went
  before 6:33 went with the jungler at it, and the first taken without him
  went at 6:33, 9:05 and 11:52, each a red buff taken by the marksman. From
  6:30 a buff is listed again and the call must carry the condition the cards
  give ("打野让红就吃红区").
- "我们随时都应该关注对面中野位置 并提高优先级 报点": where the enemy's mid laner
  and jungler are comes before everything but a call to run from a lost fight.
  Which two they are is worked out (P4, `state._roles`), and the state's
  `watch` says of each where he is, for how long he has been off the map and
  how long the walk from there to the player takes; the page shows the same
  two lines above the calls every second, with no model asked. The call still
  carries an action: the place is the `fact`. The place alone is said by the
  page itself since the feedback below.
- "进对面野要看当前时间 队友状态 位置 对方位置 状态 等等": a step into the enemy's
  jungle is called only when the time, the player's role, the teammates (alive,
  beside him, on which side of the map) and the enemies (at the place, last
  seen near it, the two watched ones, dead and for how long) all allow it, and
  `read` says on what. This stands in the standing rules now; 极速刷钱 keeps
  its own count of heads on top of it.

Judged with `deepseek-flash` (2026-12-17, 47 questions, about $0.12 by the
tool's own estimate):

| Rule | Stretch | Before | After |
|---|---|---|---|
| Towers | 莱西奥 0:40 to 1:15 (the one complained of) | 3 calls to hit a tower | none in 8 |
| Towers | 李白 3:05 to 3:40 (not looked at before) | | none in 8 |
| Buffs | 莱西奥 4:18 to 4:50, 极速刷钱 (the one complained of) | "复活先打红buff再收野" | "复活后回发育路清线再打小野"; no buff in 6 calls |
| Where the two are | 莱西奥 2:13 to 2:48 | | named in 5 of 8 calls, but "退回塔下" five times with the player two against two; he stayed, and after four of them made a kill |
| Where the two are | 澜 3:30 to 4:05 and 李白 1:25 to 2:00 (not looked at before; after the fix below) | | named in 9 of 16 calls; sent away while not outnumbered: 0 |

The first wording of the third rule had the coach call a retreat whenever one
of the two came near. It now counts heads first, his group against the enemies
beside him and the one arriving, and after one unheeded "退回塔下" reports
places and numbers only: the player sees health and cooldowns, the coach does
not. Not judged: the fourth rule on a stretch chosen for it (in the 澜 stretch
the coach called for the enemy's red buff as their jungler showed on the far
lane, and the player took it two seconds later), any of the four on the GPT
model, and a game the rules were not written beside.

Five points from the player after a game with the voice on (2026-12-17):

1. "总是说兵线在哪 太频繁了". The wave clock is for reckoning, not for saying:
   a rule section, and one mention a wave at most.
2. "总是头一句没说完 又继续说下一句 被覆盖了". The voice no longer cuts a main
   line (below), and a call is held back when it comes too soon: the model's
   answer is taken, shown small on the page and not said, when the last call
   is not 12 s old (`agent.QUIET_S`) or when its action is worded like one of
   the last half minute (`agent.hold`). One urgent call breaks the silence, a
   second on its heels does not, unless the player is outnumbered where he
   stands. The rules ask the model for the same pace; before this,
   `deepseek-flash` spoke at 33 of 33 questions asked 5 s apart.
3. "请focus on 当前位置的情况 ... 你应该帮我时刻提出最优解决策 来达到发育最大化".
   A call starts from `me.zone` and `farm`, which is already ordered from
   where he stands: the nearest unclaimed source is what he is at, and he is
   not sent back to the lane his role began on unless that wave is the
   soonest thing he can reach.
4. "团战时提醒我们展位 但要根据敌我英雄位置状态来说". `fight` (P4) and a rule
   section: where to stand comes from the cards on fights and positioning,
   brought down to the heroes and places of the moment.
5. "时刻提醒我对方打野中路位置 特别是对面是刺客冲脸那种". The two are named
   from the first second (the guess from usual lanes, P4), `watch` carries
   each one's class, and the page says where they are itself (报点): the
   second one of them shows on another side of the map, comes within 6 s of
   walking (9 s for a hero whose class has 刺客; this one is said at once,
   over a sentence), goes missing (the mid laner, after 10 s), or dies. The
   same hero is not spoken of twice within 10 s. On the four games that is
   3.5 to 4.9 lines a minute, a third of them a coming-near. These are
   choices of what is worth hearing, set by running the games through the
   page's code; the player has not yet heard them in a game.

6. "别说上河道下河道 说对抗路发育路" (after hearing the first 报点). `top` and
   `bot` are the JSON's words only. The page's `placeName` names the river
   and the two halves of each side by lane (发育路河道, 敌方对抗路一侧), the
   rules and their examples do the same, the game's line of each question
   gives the two names and what each JSON place is called with them, and
   `agent.lane_words` rewrites 上河道, 下路, 上半区, 上野 and their like in
   whatever the model wrote: `deepseek-flash` had kept writing them beside
   rules that already asked for the lanes' names. Which lane is which is
   read off the river monsters in the first five seconds of a game; before
   that the page says 河道 and the model's words are left alone. Checked on
   the page's code over two games (no upper or lower word in 127 报点) and on
   seven questions of a stretch not looked at before (none left, $0.02).

Judged in 极速刷钱 with `deepseek-flash` (about $0.12 in all). The first two
stretches were read while the rules were written and are spent; the last two
rows are other games, scored once, with the old rules run on the same seconds
from the commit before:

| Stretch | Rules | Said, of questions | Held back | Of the wave | Back to a lane | Worded like the call before |
|---|---|---|---|---|---|---|
| 莱西奥 9:20 to 10:40 | old | 17 of 17 | | 10 | 3 | 0 |
| | new | 8 of 17 | 4 | 2 | 1 | 0 |
| 莱西奥 5:05 to 6:20 | old | 16 of 16 | | 12 | 5 | 1 |
| | new | 10 of 16 | 2 | 4 | 0 | 0 |
| 影 6:00 to 7:15 and 李白 8:00 to 9:15 (not looked at before) | old | 30 of 32 | | 4 | 0 | 4 |
| | new | 13 of 32 | 10 | 1 | 0 | 0 |

In the 莱西奥 stretches the new rules gave six calls of where to stand ("站到
关羽身后输出", "退到元流之子身后"); five of them named the same teammate within
a minute, which is why a repeat is now judged by the action alone. In the
fresh stretches no fight gathered, so the positioning rule is not judged on
seconds it was not written beside. One call there was held that should not
have been ("一打三，退回中路塔下", 5 s after another urgent call): the
exception for an outnumbered player was added after it and has not been run
again. Not judged: whether a call that starts from where he stands is the
best one for his gold, which needs the half minute after each call compared
across many more of them than these.

The coach's voice (2026-12-17, at the user's request: "it only speak up for the
main messaging", with an option to read out the explanation, and a switch to
turn it on and off). The page says a call as it shows it:

- What is said is the line in large type, `fact` and `call`. `read`, the
  explanation under it, is said after it only when 读解释 is ticked. A stage's
  briefing is never read out: six points take longer to say than the stage
  takes to begin.
- A main line that has begun is said to its end. At first a new call cut off
  whatever was being said; with a call every 5 s that left most sentences
  half said (the player: "总是头一句没说完 又继续说下一句 被覆盖了"). Now a
  call that comes meanwhile waits, the newest call and the newest 报点 only,
  and is dropped if the voice is not free within 6 s. An explanation is the
  lesser thing: it is left out when something waited through the main line,
  and anything new cuts into it. One thing cuts into a main line: the enemy's
  jungler or mid laner coming near. Pausing or seeking the video, and
  unticking 语音, stop everything at once. Checked by running the page's own
  code with the sound stubbed out through eight situations (a call arriving
  mid-sentence, two arriving, one during an explanation, a 报点 and a call
  both waiting, the enemy coming near, a wait too long, silencing); not yet
  by ear in a game.
- The game's own sound is turned down to three tenths while the coach talks
  and given back afterwards.
- The voice is a model on this machine (2026-12-17, the user: "change the
  elevanlab to this", of Qwen3-TTS-12Hz-1.7B-Base). It runs as a program of its
  own, `tools/qwen_voice.py`, with its own dependencies (`uv run --script`), so
  that the coach's environment carries no speech model: mlx-audio and
  `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16`, the MLX conversion of that
  model (4.5 GB, fetched on the first start). Qwen's own package was not used:
  on Apple Silicon it runs slower than speech and has no streaming. The Base
  model has no voice of its own; it speaks in the voice of a clip, so each
  `data/voice/<name>.wav` with its words in `<name>.txt` is a voice in the
  menu. The service listens on 127.0.0.1:8793 only and refuses a request that
  carries an Origin, names another host, or is not JSON.
- The page's 本地语音 button starts and stops that program ("i should have a
  button to start and stop the the models"): `/api/voice/start` and `/stop`,
  which only the coach's own page may call. A model the coach started ends
  with the coach; one started in a terminal (`uv run hok voice`) is stopped by
  the button all the same. When the model the player started is ready its
  voice is selected; while it is off its place in the menu is kept, so that a
  paid voice is never the one fallen back to, and a sentence is then said by
  the browser with a note to press the button.
- ElevenLabs stays in the menu as a paid choice (`coach.voice`, the way the
  user's earlier projects speak): the page posts a sentence to
  `/api/voice/say` and plays the sound that comes back, so the key
  (`ELEVENLABS_API_KEY`) never reaches the page. The
  model is `eleven_flash_v2_5`: the player's choice, and the quicker of
  ElevenLabs' two real-time models when timed from here (the table below;
  Mandarin among its languages, $0.04 per 1 000 characters, the price of
  `eleven_v4_turbo`; read 2026-12-17). It is told the language is Chinese and
  to speak at 1.1 times its pace. 声音 lists the account's voices,
  those ElevenLabs has checked in Chinese first; changing it says a sentence in
  the new voice.
- The explanation's sound is asked for when the main line starts to play, not
  with it: it is ready when the line ends, and is not paid for when the call is
  cut off before then.
- A sentence is cut at 300 characters, only a voice of the account is used, and
  no more than 300 sentences are made in ten minutes: guards against a page
  gone wrong, since any device on the home network can reach the page.
- Without a voice model or a key, or when either fails, the browser's own
  voice says the sentence, and the trouble is noted once in the coach's column.

Checked in Chrome with made-up calls and the two voices stood in for: nothing is
said with the switch off; the main line alone; the explanation after it when
asked for; a new call cutting in; the switch turned off in the middle of a
sentence; the game's volume going from 0.8 to 0.24 and back.

Measured on 2026-12-17 with real sentences (five, 165 characters, under a cent
by the list price):

| Model | Sentence | Came back in | Takes to say |
|---|---|---|---|
| `eleven_v4_turbo` | a call, 20 characters | 0.83 s, 0.92 s | 4.3 s, 4.6 s |
| `eleven_v4_turbo` | a call, 26 characters | 0.80 s | 4.6 s |
| `eleven_v4_turbo` | an explanation, 79 characters | 2.13 s | 16.1 s |
| `eleven_flash_v2_5` | the same call of 20 characters | 0.27 s | 3.7 s |
| `eleven_flash_v2_5` | a call, 16 characters, later that day | 0.32 s, 0.25 s | 3.3 s, 3.5 s |
| `eleven_v4_turbo` | the same call of 16 characters | 0.60 s, 0.57 s | 3.6 s, 3.5 s |

- Through the page, by its home-network address, a call began to sound 0.92 s
  after it was shown. With the model's own 1.3 s that is some two seconds from
  the moment to the voice.
- An explanation takes longer to say than the default interval between
  questions, so with 读解释 ticked it is usually cut off by the next call
  unless the coach is asked less often.
- `eleven_flash_v2_5` came back half a second sooner on the one sentence it was
  given, and in half the time when the two were given the same sentence twice
  each on a connection already open (four sentences, a quarter of a cent). It
  became the default on that; `--voice-model` names another. The figures
  through the page above are `eleven_v4_turbo`'s and were not taken again.
  Nobody has compared how the two sound in Chinese: that is for the player's
  ear, like the choice of voice.
- An ElevenLabs key is made with a list of what it may do, and a key that lacks
  a right is answered with the same 401 as a wrong key (`missing_permissions`
  in the body). Such a key is not treated as refused: one that may speak and
  may not list voices speaks in the voice named by `HOK_VOICE`.

The model on this machine, measured the same day (Apple M5 Max, 48 GB; the
bf16 weights; one voice, a clip of the Mac's own 婷婷 voice made as a stand-in):

| Sentence | First sound made after | Whole sentence back in | Takes to say |
|---|---|---|---|
| 2 characters, the first after loading | 0.89 s | 1.12 s | 1.2 s |
| 6 characters | 0.17 s | 0.59 s | 1.8 s |
| a call, 19 characters | 0.17 s | 1.49 s | 5.4 s |
| a call, 23 characters | 0.18 s | 1.85 s | 6.5 s |
| a call, 27 characters | 0.17 s | 1.91 s | 6.8 s |
| an explanation, 41 characters | 0.18 s | 2.78 s | 10.2 s |

- It makes speech about three and a half times as fast as it is said, and
  costs nothing. From the button to ready took 7 s with the weights on disk.
- The page waits for the whole sentence: through the page a call of 16
  characters was ready to play 1.5 s after it was asked for, against 0.8 to
  0.9 s from ElevenLabs. The first sound exists after 0.17 s, so sending the
  sound as it is made would take over a second off; that is not built.

Making a voice (2026-12-17, the user: "build me a web app for training voice,
input is like voice name, wav file loading, and click start training"). The
model is not trained: it speaks in the voice of the clip it is handed. So the
page (`/voice`, `coach.clips`) cuts a clip out of the recording it is given: 6
to 12 s of talk between two pauses, at an even loudness, one channel at 24 kHz.
The words are kept beside it only when they can be the clip's own (the stretch
was named, or the whole recording was kept). Whose voice a recording holds
cannot be told from the file, so the person adding it says, nothing is kept
without that, and what they said is written beside the clip. A removed voice
leaves the menu and goes to `data/voice/.removed/`.

A sentence that runs on. With words beside a clip that are only part of what
the clip says, the model sometimes did not end the sentence and filled its
whole allowance with sound: the same 23 characters said 12 times each way gave
19.2 s of sound twice with part of the words, and never with all of them or
with none (5.5 to 6.5 s). The program cannot know the words are wrong, so it
watches the result: a sentence whose sound fills three quarters of its
allowance is said again by the sound of the clip alone (`ran_on`), and the
answer says so (`X-Again`, shown once on the voice page).

The model on another Mac of the house (2026-12-17, the user: "i have a macmini,
lets deploy the voice model on my macmini"). `tools/voice_host.sh user@host`
copies the program, uv and the model's folder there over SSH and installs one
LaunchAgent; the coach is then started with `HOK_VOICE_URL=http://name.local:8793`.

- The other Mac not answering must cost the coach nothing, and once did
  (2026-12-18). It slept. Its name still resolved, each asking how it was took
  6 to 8 s to fail (its addresses are tried in turn, each for the request's
  own 2 s), every look at the voices asked twice, the lookers waited in a
  line, and `/api/voice` gave no answer in 40 s. The page waited for the
  voices before choosing a game, so it sat in replay mode with the tablet
  named in the menu and a voice menu holding the browser's voice alone. Since
  then: the page does not wait for the voices to show a game; another
  computer is waited for `AWAY_WAIT_S` (2 s) whatever its addresses, and one
  that said nothing is asked again after `AWAY_ASK_S` (30 s), not at every
  look; ElevenLabs' list of voices has 5 s and the same pause after a
  failure. The coach's own card no longer names the other Mac (the user had
  dropped it for the coach's voice the day before); with nothing named, the
  model is looked for on this machine, where nothing listening refuses at
  once.
- The program there runs with `--lan --standby`. `--lan` listens on both
  address families and lets in loopback, link-local and private addresses only:
  any other caller is hung up on before a byte is read, a request with an
  `Origin` (a web page, even one of the house) is refused, so is a POST that is
  not JSON, and so is a `Host` that is not an address or a `.local` name.
  Anyone on the home network can make it speak or stop; that is the same trust
  the Home Toolbox page already has.
- `--standby` waits without the model: `POST /start` loads it, `POST /stop`
  ends the program, which gives all the memory back, and launchd starts it
  again, waiting. So the page's button means the same as on this machine:
  start is "load the model", stop is "free the memory". The coach never runs a
  program on the other Mac.
- The voices stay on the machine the coach runs on. Each sentence goes with
  its voice's clip and words (`LocalVoice._clip`, a 0.3 MB clip adds under
  0.1 s); the other Mac reads the clip through a file that is gone again at
  once and keeps the sound of the last eight in memory. One clip may live in
  its own folder so that the model is tried once as it loads.
- The model is a plain folder there, read with `HF_HUB_OFFLINE=1` and
  `uv run --offline`: after the install nothing is fetched. The install
  fetches Python 3.12 and the program's 48 packages from PyPI (about 1 GB).
- No password: the other Mac's user allows this Mac's SSH key themselves, and
  nothing needs sudo. A LaunchAgent runs while that user is logged in at the
  Mac; a daemon that starts before login would need sudo and was left out.
- Listening on IPv4 alone cost over a second a request: a `.local` name gives
  its IPv6 addresses first, and each was refused only after 0.2 to 1 s.

Measured on a Mac mini (M4, 10 cores, 16 GB, the bf16 weights, the stand-in
voice sent with each sentence), asked from the coach's own code on the M5 Max:

| Sentence | First sound made after | Whole sentence back in | Takes to say |
|---|---|---|---|
| 6 characters | 0.78 s | 1.91 s | 1.4 s |
| 9 characters | 0.77 s | 2.46 s | 2.0 s |
| a call, 20 characters | 0.75 s | 5.53 s | 5.2 s |
| a call, 25 characters | 0.76 s | 6.29 s, 6.48 s | 6.0 s, 6.2 s |

- It makes speech about as fast as it is said, against three and a half times
  on the M5 Max, so a call is heard about 4 s later than from this machine.
  Loading took 39 s the first time and 8 s after that; reading its state by
  name takes 0.01 to 0.08 s.
- That Mac was in Low Power Mode when these were taken (`pmset -g`:
  `lowpowermode 1`, seen afterwards; no heat or performance warning, no swap
  in use). How much of the gap to the M5 Max is that setting and how much the
  chip was not measured: it was not timed again with the mode off.
- At that speed the voice is of no use at the default interval. In the
  player's first game with it (37 calls, each made in 3.7 to 11.3 s) nothing
  was heard: a call is asked for every 5 s, a sentence came back as the next
  call was shown, and the page drops what arrives after a newer call and cuts
  off what is playing. The player went back to the paid voice.
- At that speed the page waiting for the whole sentence is the whole delay.
  Sending the sound as it is made would let a call start after 0.8 s, with the
  making just keeping ahead of the playing. Not built. A smaller model (the
  0.6B Base, or 4-bit weights) was not tried either.
- Not checked: a caller from outside the home network (none was at hand; the
  rule is tested on addresses, `tests/test_voice_service.py`), the Mac after a
  restart, and how it sounds.
- Not checked: how it sounds (the player's ear), a whole game of it, the
  memory it holds, and the smaller weights (8-bit 3.1 GB, 4-bit 2.3 GB).
- One fault was found by the first real run and by no test: the coach asked
  the service to stop without the JSON type the service insists on, was
  refused, and reported it stopped. The test's stand-in for the service now
  refuses what the real one refuses.

Measured on 2026-12-16 with real calls on the three games:

| Model, effort | A call, guide cached | A call costs | A 16-minute game, every 5 s | What it said in 8 ticks in a row |
|---|---|---|---|---|
| `gpt-6.2-sol`, low | 1.8 to 3.3 s (2.3 median) | about $0.007 | about $1.3 | spoke 3 times, cited cards that fit |
| `gpt-6.1-terra`, none | 2.4 to 4.9 s (3.7 median) | about $0.0035 | about $0.7 | spoke 6 times |
| `gpt-6.1-terra`, low | 4.3 to 7.6 s (5.2 median) | about $0.0035 | about $0.7 | spoke 3 times |
| `gpt-6-luna`, low | 1.2 to 5.2 s (1.9 median) | about $0.0006 | about $0.1 | spoke 6 times; named the river monster 暴君, which the state does not say |

The table is for the first version, one state a call. With the five states of
the default interval a call to `gpt-6.2-sol` is about $0.010 (2 500 to 2 700
fresh input tokens beside 37 367 cached, 60 to 90 out) and takes 2.5 to 3.3 s:
about $1.9 for a 16-minute game asked every 5 s. The rules and guide carry an
explicit cache breakpoint (`prompt_cache_breakpoint` on the first message,
`prompt_cache_options: {"mode": "explicit"}`), so the states of the moment
are never written to the cache.

With the rules for briefings and strength (2026-12-17) the fixed part is
39 600 tokens for the jungle guide: a call is about $0.011 and 2.8 to 4.8 s,
the call that also carries a briefing about $0.013 and 7 to 9 s (350 to 490
tokens out), seven of them a game.

The 极速刷钱 mode adds its rules to the fixed part (42 100 tokens with the
jungle guide after the rewrite of 2026-12-17), cached like the rest, and a
change of mode is one more cache write. With the parts of the state that are
worked out for the coach a question is about 3 400 tokens: $0.012 a call in
the judged runs, $0.116 for the first of a guide.

OpenAI answers an account that is out of credit with the status of a rate
limit and no word of quota in the message (type `insufficient_quota`, code
`credit_balance_exhausted`). The coach reads the error's type and code and
says the credit is used up, where it used to say "asked too often".

The first call of a guide writes the cache: 3 to 13 s, and $0.04 to $0.10.
The Claude path is checked against the SDK over a test transport only: no call
has reached a Claude model. The costs are from the token counts of the answers
at list prices, not from a bill.

Two things these first calls found. From GPT-6.2 on, top-level `instructions`
are placed after the input, where nothing is cached: eight calls in a row cost
ten times what they should, so the rules and guide go as the first message of
the input. And a mark the minimap reader read as a steady "6" beside the lower
river pit made every model announce the river monster again and again, which
is why the fusion now believes a countdown only once it ticks down with the
clock (section 10, step 5). Whether the calls are good coaching is for the
player to judge in the page: nobody has yet.

The player's first look found the next fault: at 8:39 of the first game, with
three enemies dead, the coach said to hold off the river monster, because the
state knew dead enemies only as enemies out of sight. With the dead read
(section 4, P3) the same stretch asked again (four calls, 8:24 to 8:39) reads
"三打二" and calls the river monster at 8:24. One stretch of one game: it
shows the reading reaches the model, not how often the calls are right.

The second look (2026-12-17) is the one that changed what the coach is for,
above. Asked again on the same game after the changes (seven calls): the
opening briefing for the jungler is four points on where to start and whom to
watch, and says the knowledge base has nothing on 澜's first skill or
first clear, which is true: one card names him. At 2:04 it says to take the
camp beside him and wait for the mid laner, on a card; at 3:34, one enemy down
and the 小龙 26 s away, to call the mid laner to the mid wave, on two cards
about lane priority before the dragon. For a marksman (莱西奥) the laning
briefing is six points on trades, the back minions and level two, the river
bird, and the enemy jungler at 1:20. Seven calls on two games show the shape
is right. They do not show the advice is right: that is still the player's
to judge.

The 极速刷钱 mode was asked at the same two moments of that game, and a
third (four calls with a marksman's laning briefing, 2026-12-17). At 3:34,
where the standard coach called the mid laner to the mid wave: "敌方小野刚收完，
退回自家野区收小野". At 4:25, where it said to take the red buff and leave
the 大龙: "收脚边小野，再打自家蓝", and the briefing is a route: after the
blue side, the side lane nobody is on, then the camps on that side; when the
enemy shows on one side, the other side's lane; no solo push across the river
with enemies unseen. Each of its five points stands on cards ("中后期兵线一定
比野区值钱" among them). Every `read` opens with the income and the gap to the
target. The marksman's briefing: do not chase to the tower, clear the back
minions, then the own side camps, and not past the river at 1:20 with the
jungler unseen. That is the shape asked for; whether the routes are the
fastest is the player's to judge.

Review finds moments worth discussing by itself: deaths, lost objectives, long
stretches away from where pros stand at that time, triggers that fired.

A useful trick for review: if the game's own replay of your match can be
recorded in spectator view, the two recordings together give both what was true
and what you could see at that moment. Advice then separates "you could not have
known" from "it was on your minimap". To be confirmed that the replay shows this.

## 8. Measuring quality

- **Golden set**: hand-checked frames and short clips, a few hundred per reader,
  drawn from every layout and video kind. Claude proposes the labels, a person
  confirms.
- **Per-reader metrics and first targets**:

  | Reader | Metric | Target |
  |---|---|---|
  | Clock | exact match after smoothing | 100% of in-game seconds |
  | HUD digits | exact match per field | 99% |
  | Minimap heroes | found when visible / correct identity | 97% / 97% |
  | Minimap position | error as share of map width | under 2% |
  | Events | precision and recall | 97% |

- **Measured so far: minimap heroes** (2026-12-16, `uv run python -m hok.minimap.score`).
  Two golden sets, 52 frames, 255 scored avatars, 240 of them with a hero
  name: a teaching video (37 frames, one every 20 s) and a clip of another
  game with another map colouring (15 frames, one every 3 s).

  | Models | Found | False alarms | Team right | Hero, no roster | Hero, ten of the match | Hero, five of the team |
  |---|---|---|---|---|---|---|
  | detector v1 + identity v1 | 255 / 255 | 16 | 255 / 255 | 92.6% | 95.9% | 96.7% |
  | detector v3 + identity v2 | 253 / 255 (99.2%) | 4 (precision 98.4%) | 253 / 253 | 95.8% | 98.3% | 100% |
  | detector v3 + identity v3 | 253 / 255 (99.2%) | 4 (precision 98.4%) | 253 / 253 | 95.8% | 97.5% | 99.2% |
  | detector v4 + identity v4 (current) | 253 / 255 (99.2%) | 0 | 253 / 253 | 94.6% | 98.3% | 99.6% |

  Identity v3 is v2 trained again on the corrected hero table (145 classes:
  the global version's own heroes are classes of their own). The v4 models
  add purple and pink enemy rings and mirrored avatars to the training
  scenes. Hero scores of v2, v3 and v4 differ by two or three avatars, which
  is the spread between training runs, not a change in quality; the four
  false alarms are gone.

  When no roster is known, the identity model's own confidence says how far a
  name can be trusted. On these two sets with identity v4: every name given
  at 0.5 or more was right (206 of 206); of the names under 0.5, 22 of 35.
  So with no roster a name under 0.5 is a guess. With the roster of the
  avatar's team the choice is among five and nearly every name is right.

  A third set, the user's 15 screenshots (`data/golden/minimap/user_shots/`,
  several games and videos), scores finding and team only: 74 scored avatars,
  22 hard ones (arcs behind other avatars, one map dimmed by a shop popup,
  three boxes on screen furniture beyond the map's border, which the pipeline
  crops away). Its boxes started from detector v3, so v3's own score there
  means nothing; detector v4 found 74 of 74 with no false alarm and every
  team right, the purple and pink rings included.

  How far to trust these numbers: the labels were checked by Claude frame by
  frame, not yet by the user. Boxes and hero names started from a model's own
  reading, which favours the model on avatars a person could argue about. The
  generator was taught from the mistakes on these same two videos, so a third
  video is the first fair test. Avatars with only an arc of ring showing are
  marked hard and left out both ways (37 of them). The two misses are avatars
  cut by the map edge or mostly behind another avatar; of detector v3's four
  false alarms two sat on a ring that peeks out from behind another avatar.
  The user looked at the readings of their screenshots, said they were mostly
  right, confirmed that a purple or pink ring is an enemy, and corrected one
  hero: an ally the model called 露娜 at 0.09 is 铠 (`user_shots/verified.json`; `hok.minimap.score`
  re-reads it for every model). The cause: that avatar is the mirror image of
  铠's official picture. Flipped back, the same model reads 铠 at 0.86, and
  the official picture matches the crop at 0.90 flipped against 0.16 as shown.
  The map in that screenshot is not mirrored and the other avatars in it are
  not, so why this one is remains unknown; of 92 avatars in the screenshots it
  is the only clear case: of 34 avatars there read with confidence over 0.8,
  the official picture fits 31 better as shown, by a wide margin, and none
  better mirrored. The generator now mirrors 15% of avatars, and identity v4
  reads this one as 铠 at 0.62. Reading a crop both ways and keeping the
  surer answer is not the fix: about 1% of ordinary avatars give a confident
  wrong name when mirrored.
- **Measured so far: HUD numbers** (2026-12-16, `uv run python -m hok.hud.score`).
  Golden set: 96 frames, 32 spread evenly over each of the three library videos
  (two global-client games with different HUD layouts, one mainland teaching
  video). 362 field views show a value (clock 91, score 90, K/D/A 90, gold 91);
  22 show none (loading screens, one row covered by a panel).

  | Digit reader | Clock | Score | K/D/A | Gold | Wrong | Made up |
  |---|---|---|---|---|---|---|
  | v1, synthetic rows only: the epoch its synthetic validation picked | 90 / 91 | 85 / 90 | 62 / 90 | 89 / 91 | 1 | 1 |
  | v1, same run, last epoch | 90 / 91 | 84 / 90 | 46 / 90 | 89 / 91 | 2 | 1 |
  | v1, same run, a checkpoint from about epoch 11 of 40 | 91 / 91 | 89 / 90 | 90 / 90 | 90 / 91 | 2 | 1 |
  | v2 with the video under test left out of training (three models) | 91 / 91 | 90 / 90 | 90 / 90 | 90 / 91 | 1 | 1 |
  | v2 with all three videos in training (in use) | 91 / 91 | 89 / 90 | 90 / 90 | 90 / 91 | 2 | 1 |

  What is not right is missed (no reading), except the last two columns:
  a wrong value, or a value where the frame shows none. Reading the rows: the
  synthetic-only reader got worse on real frames the longer it trained, while
  its synthetic validation score kept rising (mAP50-95 0.81 at epoch 11, 0.85
  at the end); it did not misread, it lost confidence in the game's own
  typeface and dropped under its threshold. Real rows labelled by the game's
  rules fix that. The fourth row is the fair one for a new video: 361 of 362
  right. The mistakes that remain, in every version: a score read off a row
  whose lower half a panel covers (11 vs 13 read as 11 vs 1 or 11 vs 12); a
  gold number read during its glow animation (79 as 75); and for v2 in use a
  hero's level badge that drifted beside the score (0 vs 0 read as 0 vs 4). The
  cleaning step removes the two score mistakes, since kills cannot go down.
  Labels: every frame was compared with its picture by Claude, not yet by the
  user; they started from a model's reading, three of them were corrected.

  Whole videos, checked against what the game itself shows
  (`uv run hok hud <id>`, two frames a second):

  | Video | Timeline | Final score and K/D/A | Steps found |
  |---|---|---|---|
  | `pov_8a399c62` | one match, starts at video 45.25 ± 0.25 s, clock reaches 15:20 as on the end screen; 99.9% of 1,801 clock readings on the fitted line | 23 vs 23 and 4/5/5, as on the end screen | 14 K/D/A steps (4 + 5 + 5); 45 score steps for 46 kills (two fell in one half-second) |
  | `pov_54251709` | one match, starts at 23.25 ± 0.25 s, clock reaches 14:45 | 36 vs 12, as on the end screen; 20/1/2 | 23 K/D/A steps (20 + 1 + 2); 47 score steps for 48 kills |
  | `teach_35247930` | one match in four running stretches; the picture stands still twice (27 s at 2:15, 19 s at 9:20) and jumps 3 s once | 21 vs 8 and 8/2/9 when the video ends at 11:34 | 19 K/D/A steps (8 + 2 + 9); 29 score steps (21 + 8) |

  In a match the clock is read in 97.8 to 99.7% of frames, the other three
  fields in 96.5 to 99.7%. A frame without a reading keeps the value of its
  neighbours; the ones looked at were HUDs covered by a panel or dimmed, but
  they were not all looked at. The client in `pov_54251709` is set to
  Indonesian (its end screen says MENANG) and prints 1.558 for 1,558; a
  separator is background to the digit reader, so nothing changes for it, but
  the fixed sentences of step 3 will need one list per language.

- **Measured so far: HUD numbers on eight new videos** (2026-12-16). The first
  fair test: eight videos added after the reader was finished and never used to
  train it. Seven are mainland-client videos in seven different layouts (three
  commentary videos with cuts and speed-ups, one zoomed in so that the HUD is
  cropped, four full games, three of them letterboxed) and one is a highlight
  montage of several games on the Taiwan client. Twelve frames spread evenly
  over each, 96 in all, 358 field views with a value.

  | Videos | Clock | Score | K/D/A | Gold | Wrong | Made up |
  |---|---|---|---|---|---|---|
  | The seven single-game and commentary videos | 79 / 80 | 80 / 80 | 80 / 80 | 78 / 78 | 1 | 2 |
  | The montage (`pov_d018c907`) | 8 / 10 | 9 / 10 | 10 / 10 | 10 / 10 | 1 | 1 |

  The mistakes: a clock at 01:56 read as 01:55 (over that whole video 4 of
  2,046 clock readings are more than a second off the fitted timeline, so this
  is rare and the timeline does not move); gold read as 23 and 51 while the
  open scoreboard covered the last digit of 233 and 513 (a cleaning rule now
  drops a gold value that stands at a tenth of itself and comes back whole);
  and in the montage a dim clock missed, a number read off a menu, and a clip
  of another game (Arena of Valor) whose score sits a little differently.
  Checked by Claude on the sheets, not yet by the user.

  The new videos found two faults in the timeline, not in the reader, both
  fixed and under test: one misread just before a cut held up every stretch
  after it (a commentary video lost everything past its fourth minute), and
  the fit assumed real time, so in the two sped-up videos 23% and 85% of the
  clock readings were more than a second off the game time it gave. With the
  fit that follows the clock's own steps, 11 of 925 and 3 of 905 are. Read
  rates in a match on the eight videos: clock 92 to 99.7%, the other fields 95
  to 99.8%, lowest on the montage.

- **Measured so far: rosters.** Scoreboard: ten matches in eight mainland
  videos. Ten heroes and the player's own hero in nine; in one the ten heroes
  but no own row (the scoreboard is on screen for two frames of that video,
  drawn faded). In eight of the nine the title of the video names the hero
  played and the own row agrees with it. Four matches were compared with the
  scoreboard picture by eye, all ten names right in each; the other six were
  not. One of the four was first read with nine heroes: the name 暃, a single
  character the text recogniser does not know, came out as 呈 or 菲 in four
  frames of thirty-two and was missed in the rest, and it was the player's own
  hero. Those two misreadings are now mapped to it, and a seat still empty
  after the vote goes to a name read there twice or more. Not read: the
  montage, whose client prints names in traditional characters (the sweep ran
  in simplified Chinese and English). Loading screen:
  both global-client videos with a
  loading screen give ten heroes each, the player's own hero and the team split.
  They agree with the names on the scoreboards and with the minimap: given this
  roster the minimap reader puts the player's ring on the same hero in every
  frame that has one. Two videos is not a score. The mainland loading screen (the teaching video)
  is laid out differently and is not read yet.
  The third loading screen, the player's own first recording (a tablet of
  1920x1200, the global client set to Chinese), was a test the reader failed:
  it gave one hero of ten, and that one wrong. The cards were read with
  English first and came out as noise ("C21K DO D1"), and the one line that
  matched was the player's own handle (it begins with Allain, and was taken
  for 亚连). With Chinese
  first nine of ten were read in the last frame (吕布 as 昌布 there, right in
  the six frames before), and one card showed the second fault: the skin is
  named 曹操 and the hero 法提赫, the global version's hero with 曹操's skills,
  whose Chinese name the table did not have. Now: the hero's line by its place
  on the card, both language orders, a vote over the frames. Ten of ten on this
  screen, checked by eye against the cards, and the two earlier screens read
  as before. Three screens is still not a score.

- **Measured so far: countdowns** (2026-12-16, `uv run python -m hok.hud.timers --score`).
  Own respawn: in `pov_8a399c62` all five deaths are followed by the countdown
  found, giving 14, 21, 23.5, 30.5 and 40.5 s against 14, 21, 23, 30 and 40 s
  noted while watching (a death is timed to half a second); in `pov_54251709`
  the one death gives 39 s, the number the screen shows at that moment.
  Cooldown buttons of `pov_8a399c62`: all five found and named (Movement,
  Slow, Damage, Smite, Recovery). Text recognition alone found four and, on a
  first sheet of 96 hand-checked button views (24 random moments), had 92
  right and 4 missed, all four under the slash drawn across a button. With the
  digit reader reading the same places that sheet is 96 of 96, but it was
  looked at while fixing, so it is no longer a score. A second sheet of 24
  other moments (115 views of the five buttons, plus 5 under a panel) gave 114
  right and 1 made up at first scoring; the made-up one (text recognition read
  0.9 as 9, which lined up with the next countdown five seconds later) led to
  the rule that one place shows one number at a time, after which that sheet
  too is 115 of 115. The honest figure is the 114 of 115. Cooldown buttons
  of the other videos are found (four to eleven places each) but neither
  named nor checked, and the same holds for teammates' respawn slots.

  Own respawn on all eleven videos, after the death-replay label rule: the
  place is found in nine, each time under the label. Leaving the montage out,
  25 of 30 deaths are followed to their respawn (12 to 47 s, rising with game
  time). The five not followed: two deaths of the ten in a heavily cut
  commentary video, the one death of another whose countdown is cut away, one
  death during which the open scoreboard dims the number, and one in the
  zoomed video, where the number is half off the top of the picture. In that
  last video the earlier rule had named a teammate's number in the row of
  teammates to watch; now it names nothing, which is right. In
  `pov_54251709` the label settles which of two candidate places is the
  player's. One death falls inside a cut and is reported as 20 to 27 s.
  Checked against the picture: twelve countdowns in five of the new videos
  (the number on screen at a known clock time against the fitted moment of
  zero); all twelve agree within half a second.

- **Measured: minimap layers** (2026-12-16, `uv run python -m hok.minimap.layers <id> --sheet N --seed S`,
  then `--score`; labels in `data/golden/minimap_layers/`). Three videos, two
  global and one mainland, checked by Claude against the enlarged minimap; the
  user has not looked at these sheets.

  | Layer | First sheets (18 frames) | Fresh sheets after two fixes (12 frames, 2 rightly refused as not a minimap) |
  |---|---|---|
  | Towers (`up` / `low` / `down`) | 251 of 252 | 154 of 154 |
  | Camps | 176 of 181 | 109 of 111 |
  | Buffs | 68 of 68 | 38 of 38 |
  | River monsters | 26 of 27 | 13 of 13 |
  | Countdown digits | 6 of 7 | 3 of 3 |
  | Minion dots | 87 marked: 24 false, 12 missed | 26 marked: 0 false, 12 missed |

  The first sheets found two faults, both fixed before the second: the five
  wrong camps were all yellow markers of the mainland client read as cleared
  (the rule knew only the global orange), and the false minion dots sat on a
  panel, a big portrait and the red lane arrows (the rule now asks that a
  dot's surroundings are the map). What is still wrong on the fresh sheets:
  two camp markers read `down` in the second they fade back in, and minion
  recall (dots on or beside a tower icon, a pair in mid lane). Wave starts come
  out at 33.0 s apart on all three lanes of all three videos, which is the
  game's wave interval.

  Tower falls were checked against film strips of the place over game time
  for six of the 21 falls reported in the two global videos, the ones earlier
  rules had got wrong or left unclear: each reported window contains the fall
  seen on the strip, and a tower that stayed at its last sliver for the last
  three minutes of a game is reported `low`, not fallen. The other fifteen
  windows were not checked one by one. Known gaps: on the mainland
  video a teal icon takes the place of an ally second tower after its body is
  gone (meaning unknown, that fall is not reported); a fall needs five `down`
  readings, so a tower falling in the last two seconds of a video can be
  missed.

- **Measured: subtitles** (2026-12-16, `uv run python -m hok.knowledge.subtitles <ids> --sheet N --seed S`).
  Each sample is a random moment of a teaching video: the cue the transcript
  holds for that instant against the picture. Fourteen videos, two moments
  each, checked by Claude.

  | Sheet | Moments | Right | Wrong |
  |---|---|---|---|
  | seed 2, first scoring | 28 | 23 | 3 showed the neighbouring line (moments within 0.06 s of a line change), 2 carried one extra character read off an icon behind the line |
  | seed 3, after the rule for the extra character, first scoring | 28 (4 with no subtitle on screen) | 26 | 2 with one wrong character each (虾 for 下, 況 for 况) |

  The seed 1 sheet was used while building the reader and is not a score.
  From the two wrong characters in about 230 on the second sheet, expect about
  one character in a hundred to be misread; hero names and jargon are where it
  shows (米莱迪 for 米莱狄). Cards may put such a character right
  (`docs/CARDS.md`).

- **Measured: who is dead** (2026-12-16, the three player-view games; no command
  scores it yet, the checks were scripts run by hand).

  The readings, a game each:

  | | game 1 (1080p, global client) | game 2 (letterboxed, low resolution, Chinese client) | game 3 (letterboxed, global client) |
  |---|---|---|---|
  | Portraits not readable (a panel on them, or the screen dimmed) | 64 of 1766 frames | 104 of 1818 | 47 of 1841 |
  | A number read on a dead enemy's portrait, share of the frames sampled, best of the four boxes tried | 1.00 | 0.55: countdowns not used | 0.88 |
  | Enemy deaths followed, beside our kills on the scoreboard | 36, 36 | 21, 22 | 25, 23 (two extra in the last 8 s of the game) |
  | Teammates' deaths followed, beside their kills less the player's own deaths | 11, 11 | 8, 8 | 18, 18 |
  | Each teammate's deaths, beside the end screen | 6, 3, 1, 1: the same | no end screen in the video | 6, 3, 7, 2: the same |
  | Each enemy's deaths, beside the end screen | 9, 8, 5, 8, 6 for 10, 7, 5, 8, 6 | no end screen | 5, 6, 7, 3, 4 for 6, 5, 6, 3, 3 |

  These totals were watched while the tracker was being fixed, on these same
  three games, so they show that it was fixed and are **not a score**: no game
  the tracker has not seen has been run through it.

  The names of dead enemies were checked once, after the fixes, on a sheet of
  thirty deaths (ten a game, seed 1) looked at without the tracker's answers:
  28 agree. For 22 the hero could be told by eye; for 8 (players' skins, small
  grey faces) only that portraits looking alike got the same name and
  different ones different names. Both misses are in the low-resolution game.
  By the tracker's own confidence: 23 of 23 right at 0.9, 3 of 5 at 0.7, 2 of
  2 at 0.5, which is why a name under 0.9 reaches the coach as not sure.

  What broke on the way, each found by looking at frames:

  - Teammates "died" for three seconds and enemies "came back" whenever the
    player opened the big map or used a teleport: the panel sits on the
    portraits. The scoreboard and shop do the same to the enemies' row while
    leaving the teammates' row visible but dimmed.
  - One death became three in the low-resolution game: its countdown was read
    as the same wrong number for seconds, and the tracker ended the death when
    that countdown ran out. A countdown is now believed only when most of the
    readings agree on it, and not at all in a video that reads few of them.
  - A dark portrait has no stable saturation; the colour left in it (largest
    less smallest channel) separates a dead teammate from a live one by 4 to 1
    where saturation gave 2 to 1 and flickered.
  - The teammates' row was in the loading screen's order in two games and not
    in the third.
  - A hero with several forms (元流之子) is five classes to the identifier and
    none under his own name.

  Not checked: how close `respawn_in_s` is to the real wait; a game in which
  four teammates are dead at once; broadcast and spectator layouts, which draw
  the dead elsewhere.

- **Measured: the player's income** (2026-12-17, `state.Income`).

  The game shows what a player has earned only in the scoreboard and on the
  end screen; his unspent gold is on screen all game. The sum of its rises,
  with what he holds when first seen (300), against the end screen's figure
  for the player in the three sample games, each read once by eye:

  | game | summed | end screen | off |
  |---|---|---|---|
  | 澜 (global client) | 14 758 | 14 824 | −0.4 % |
  | 李白 (global client) | 10 935 | 11 006 | −0.6 % |
  | 莱西奥 (mainland client, low resolution) | 13 790 | 13 590 | +1.5 % |

  The sum runs under because income arriving in the same reading as a
  purchase is lost to the fall: summed from the states a second apart instead
  of from every reading (two a second) the first game came out 1.6 % under
  and the marksman, who buys often, 9.6 % under, so the tally is fed every
  reading. One reading in the low-resolution game was 88 618 too
  high for half a second and had passed the reader's cleaning; a rise of more
  than 800 in a step (the most real income in one step was 420) is not
  counted. Why that game comes out over is not known. Three games, and the
  end screen is the only check: no value in the middle of a game was checked.

  The player's own first recording was a test the sum failed: 2 470 earned
  by 0:20, when a game gives 300 until the first minions. He had the shop
  open, and the shop is a see-through panel over the counter: the counter
  showed through dimmed, and while the shop turned a page a stale picture of
  the screen did (50, 850, 50, 300, 0, 300, 5, 25, 825 read in six seconds
  while the counter stood at 25). Now gold is read only while the counter is
  on screen and every digit is sure (`hud.read.GOLD_SURE`, `BAG_LIT`): on
  screen means that the money bag printed over the number is gold-coloured,
  measured as the share of its box that is (0.27 to 0.50 in the open in four
  games, 0.00 under a panel). That game: 300 at 0:20 and 10 354 by the end
  instead of 12 527; it shows no end screen with the figure, so the total is
  unchecked. The three other games measured come out as before (13 793 for
  13 790, 13 340 for 13 355, 10 932). How gold-coloured the digits
  themselves are was tried first and does not tell: a one-digit number has
  too little gold in it. Dropping readings under a dimmed bag as well (share
  under 0.2) would bring the game that runs over to 13 471, 0.9 % under its
  end screen, and take 4 % off another whose readings there were right: not
  done.
  A video that joins a game late has no total and no rate over the game, only
  the last minute.

- **Measured: where gold comes from** (2026-12-17).

  Every rise of the player's unspent gold in the three sample games, set
  against what happened in the same second or two (a kill of his, a camp or
  buff that went while he stood at it, a tower, a river monster), and steps
  of 3 as the gold that comes by itself. Gold a minute by source:

  | source | 澜, jungle (985) | 莱西奥, farm lane (893) | 李白, jungle (695) |
  |---|---|---|---|
  | minions, and rises matched to nothing | 313 | 419 | 228 |
  | his own kills | 238 (20 kills) | 167 (11) | 61 (4) |
  | by itself | 155 | 156 | 157 |
  | small camps | 115 | 40 | 98 |
  | buffs | 99 | 58 | 74 |
  | towers | 41 | 16 | 38 |
  | river monsters, assists | 24 | 39 | 41 |

  One payment: a kill 150 to 210 for 29 of 35 and 235 to 420 for the other
  six (why was not looked into); an assist 25 to 53 (twice 110 to 120); a
  small camp 26 to 159, 41 of 51 between 40 and 100, the middle one 62; a
  buff 100 to 137 for 23 of 32 (40 to 156); a tower 42 to 135 to each of the
  team; a river monster 42 to 180 (11 of them). The marksman's first row was
  497 a minute in his first two minutes and 396 in the next two, which at a
  wave every 33 s is 220 to 270 a wave. The first row is what is left over,
  so it holds every payment the matching missed, and the split is only as
  good as the events: a camp counts as his when it went while he stood within
  0.1 of the map of it.

  Times: a small camp was read as back 69 to 73 s after it was read as taken
  and a buff 87 to 94 s, in all three games; longer gaps are returns the
  reader missed under a hero's portrait. A wave was first seen leaving a base
  at 14.5 to 15.8 s after each multiple of 33 s (three lanes, three games)
  and was at the middle of its lane 17 to 18 s later (the median of each lane
  of each game, 7 to 16 waves each). The player's own speed while moving was
  0.039 to 0.041 of the map a second (the median of each game).

  The return time reckoned from those, scored against every return the reader
  saw: for the player's side, 115 returns had an estimate standing when the
  camp came back, 102 within 6 s of it, and the other 13 came back sooner
  than said, by 7 to 69 s; 23 more had none (a countdown was read instead, or
  the estimate had been dropped as overdue). For the enemy's side 35 of 81
  were within 6 s and 46 came back sooner, by up to 83 s: the map shows an
  enemy camp gone when someone next looks at it. So the enemy's are not
  reckoned.

- **Measured: the 极速刷钱 coach, judged** (2026-12-17, `hok judge`).

  Three stretches, `gpt-6.2-sol` at low effort, the coach's memory of the
  game kept through each as on the page. Counted by rule: calls that sent the
  player away (撤, 退, 别追, 回头 and the like in the call) while enemies were
  within 0.15 of the map of him and his group was no smaller than theirs, and
  of those the ones after which he stayed and made a kill within 30 s.

  | stretch | rules | questions | calls | sent away, not outnumbered | then he made a kill |
  |---|---|---|---|---|---|
  | 澜 0:59 to 3:29, every 5 s | first | 31 | 15 | 2 | 2 |
  | | rewritten | 31 | 12 | 1 | 1 |
  | 莱西奥 0:29 to 2:29, every 10 s | first | 13 | 13 | 4 | 3 |
  | | final | 13 | 6 | 0 | 0 |
  | 李白 4:29 to 6:29, every 10 s | first | 13 | 8 | 1 | 0 |
  | | final | 13 | 8 | 1 | 0 |
  | 澜 2:29 to 4:24, every 5 s | final | 24 | 9 | 2 | 1 |

  "Rewritten" is the first rewrite; "final" has the paragraphs on fights and
  the enemy's jungle put as a comparison of numbers, after the second row
  showed two calls made on a rule of that rewrite ("do not go where two
  enemies are out of sight"). No death came within 10 s of a question
  without a call to leave, under any rules.

  Read by eye, each call against the player's next 20 s:

  - 澜 (20/1/2), first rules: 7 calls were what he then did, 4 were
    something else that could be defended, and 4 would have cost him: at 1:49
    and 2:14 it sent him to his camps 2 s before kills (922 and 562 gold in
    the half minute), at 3:24 and 3:29 out of the enemy's jungle where, four
    kills ahead and five against four, he took a kill, a camp and the red
    buff (608 and 697). Rewritten: 6, 4 and 2. It kept quiet from 1:49 to
    2:14, and called the buffs before they were back ("自家红9秒刷新，现在转
    去收自家红", from the reckoned return).
  - 莱西奥 (12/2/4), first rules: 4 calls were what he then did, 4 told him
    what he was doing, 4 would have cost him (off the lane to a camp with the
    wave there, or away before a kill), and one sent him back at two against
    three, where he made a kill. Final: 4, none, none, and the same one; one
    more was something else.
  - 李白 (4/5/5): the two calls to leave came 2 s and 4 s before he died,
    under both rules. The rest were the camps and buffs he went to.
  - 澜 2:29 to 4:24, final rules: 5 calls were what he then did, 3 something
    else, 1 would have cost him. From 3:34 on the stretch had not been looked
    at before: 11 questions, 4 calls, 3 of them what he then did ("刚拿人头，
    五打四，和瑶一起反敌方红", and he took it 12 s later), the fourth not
    checkable from the events.

  What is left, and what this does not show. At 2:59 the pro, alone at the
  edge of the enemy's jungle with one enemy on him, was told to leave under
  every version, and made the kill 3 s later; at 4:29 of his game 李白 stood
  the same way, was told the same, and died 2 s later. The state has no
  health, and by the map the two are one case. The coach does not find the
  gank the pro makes between camps (1:24 to 1:44). Nobody follows a call on
  a recording, so no gold is measured: the counts are of calls that would
  have taken the player from what paid him. The three players are strong
  ones, and a rule that leaves a fight to a player who is not outnumbered
  suits them. The stretches of the first two games, and 澜's up to 3:29,
  were looked at while the rules were changed; only 3:34 to 4:24 was not,
  and the run that held it ended at 4:24, seven questions short, when the
  API stopped answering. The sentences of fact in the rules (what each source pays,
  the estimate's error, gold while dead) were corrected against the tables
  above after the last run, and the rules as they now stand have not been
  run. The standard mode is sent the same new
  parts of the state and was not judged. 138 questions answered, $2.50.

- **Measured: river monsters and buffs by name** (2026-12-17).

  The river rule was changed after a wrong call, and checked three ways. On
  the checked sheets (six sheets of the three games, looked at before this
  change): river places 39 of 40 right, 38 before; towers, camps, buffs and
  countdowns as before (405 of 406, 288 of 292, 106 of 106, 9 of 10). By a
  rule of the game, no monster is there before the first one comes at 4:00:
  frames reading "there" before 3:59 went from 20 to 2 over the three games
  (the two are in the low-resolution game, at 3:52). And the frames with a
  countdown read at a pit went from 459 to 937. The sheets were drawn before
  the change and hold few frames of that minute, so the second check is the
  one that bears on it; no new sheet was drawn. What is left: a pit read as
  there for 3 s once in game 1 (7:19), and single frames of "away" during a
  long stay of the 大龙 in game 3, which the fusion does not act on.

  Which buff is which: twelve frames, one for each buff of each game at the
  moment the player first stood beside it. Ten show the monster or the icon
  of the target bar, and all ten fit the rule (own red on the bottom side,
  enemy red on the top side); two show neither. All three games have the 小龙
  in the upper river, so they are the same side of the map: that a player of
  the other side sees the same layout rests on the view being turned with the
  team (section 5), and has not been looked at in a video.

  Each hero's deaths, counted from the portraits, at the end of the game: the
  same numbers as the per-hero counts under "who is dead" below, and with the
  same caveat.

- **Rule violations as a free metric**: clock going backwards, kills
  decreasing, impossible jumps, banner and score disagreeing. Counted on every
  video with no labels needed; a rise means something broke.
- **Label where it hurts**: frames where sources disagree or confidence is low
  go to the golden set first.
- **End to end**: on held-out pro games, hide what the pro did, ask the coach,
  compare. This is TiG's accuracy metric, so there is a published reference
  (about 87% for a strong general model reading engine state). It measures
  perception and knowledge together.

## 9. Live use

Live use is the recorded pipeline with two parts changed: the pictures come from
a device's screen instead of a file (`hok.live.screen`), and the readers take
them one at a time instead of a whole video (`hok.live.engine`). The fusion
(`state.Fuser`), the coach, its page and its voice are the same ones. It reads
the screen and speaks advice; nothing in it can touch the device, the game or
its inputs.

**The source.** A phone or tablet that adb sees (a cable with USB debugging,
or wireless debugging). Its screen is read the way scrcpy reads it: scrcpy's
server file is copied to the device, started there, and sends the screen as
H.264 over adb. It is started with `control=false audio=false power_on=false`:
no channel that could carry a touch or a key is opened, no sound is taken, the
device is not woken (a test holds these three). Each packet is decoded as it
arrives (PyAV), at most 1920 px on the long side and 30 pictures a second; a
still screen sends none. The readers take two a second; the rest is for the
picture on the page, which asks for one as often as the device sends one. It
was 10 a second until the player asked for 30 (2026-12-17), which with the
same bit rate is what a recording is made at. Measured on the tablet in the
game's lobby: 29.9 pictures a second arrive, decoding them and making the
page's pictures takes 16% of one core, and a picture for the page (960 px
wide, about 73 KB) is handed over in 1.3 ms; one made already is not made
again for a still screen. scrcpy says of its own protocol that it changes
without notice, so the reader is written against versions 4 and 5 and refuses
another. On the Galaxy Tab S8+ (2800x1752, sent as 1920x1200) the first
picture came 0.54 s after asking, and after stopping nothing is left running
on the device or forwarded on the Mac. A recording is made by scrcpy itself,
with `--no-control --no-audio --no-window --no-power-on --record`, and goes
into the library as one of the player's own games with the source
`adb:<serial>`.

**Where the HUD is.** The recorded pipeline finds the HUD of each video by
looking at the whole of it (36 frames for the clock and counts, a death for
the portraits). Live, that is not searched for as the game runs: the places
come from a `Profile`, taken from the newest recording *of the same device*
that the recorded pipeline has read, and scaled when the live pictures have
the same shape at another size. So **the first game on a device is recorded
and not coached**; processing that recording is also the readers' test on the
device's layout (a tablet's 16:10 screen has not been read yet: every sample
so far is 16:9).

**What hindsight did, and what replaces it.** One picture every half second,
one state every second, each from that picture and earlier ones only.

| The recorded pipeline | Live |
|---|---|
| Game time fitted to the whole video | The clock on screen, plus the part of a second: `t - clock` of the last minute's readings, less half a second. Three agreeing readings before it is believed; a clock gone back more than 5 s is another match; unread for 10 s is no game |
| Score and K/D/A cleaned over the game | A new value counts on its second reading in a row (a second late), and never goes down on one reading |
| A gold reading that is a digit slip is dropped by its neighbours on both sides | A reading waits for the three after it: the gold of a state is 1.5 s old. The readings made before the clock was believed are kept and counted, or the 300 a game starts with is lost |
| The clean map is the median of the whole game | The median of the game so far; no place is read in the first 20 s |
| A tower's reading counts between two frames that showed its place | The towers are read a second late for that |
| A panel over the portraits, a greyed teammate: judged against the portraits' usual look over the game | Against their usual look so far |
| Whose portrait each place of the teammates' row holds | Settled after 40 pictures with nobody dead; until then deaths are not followed |
| The ten heroes off the last frame of the loading screen | Every look at the loading screen votes, seat by seat (a single look left a hero unread in 10 of 48 on one game, and got one wrong in one of the last, as the screen faded). A game joined after its loading screen has no heroes |
| The player's respawn countdown, the cooldowns (a sweep of the video with text recognition) | Not read. The player is dead from the step of his deaths in the K/D/A until his own marker is on the minimap twice running (while dead it was read in 3 of 159 pictures, never twice running; after his return within 1.5 s in all eight deaths) |

**Checked** by reading the three sample games, and the player's own first
recording off the tablet (妲己), the live way
(`uv run python -m hok.live.engine <id>`: the file's pictures twice a second,
nothing from later) and putting every state beside the recorded pipeline's
state of the same second (3 578 seconds in all, 2026-12-17, redone that day
after gold under a panel stopped being read). This compares
the two ways of reading, not either with the truth:

| | 澜 | 莱西奥 | 李白 | 妲己 (the tablet) |
|---|---|---|---|---|
| Game time, worst difference | 0.02 s | 0.21 s | 0.17 s | 0.02 s |
| A hero's place the same, where both give one | 100% of 6 872 | 99.6% of 7 893 | 100% of 7 578 | 100% of 7 549 |
| Enemies dead, teammates dead | 100%, 100% | 100%, 100% | 100%, 100% | 100%, 100% |
| The player alive | 99.7% | 99.4% | 98.6% | 99.1% |
| Score (a second late at each kill) | 97.0% | 98.3% | 97.4% | 98.1% |
| Towers down | 98.1% | 99.1% | 99.0% | 99.2% |
| Towers low | 95.8% | 99.3% | 98.0% | 98.5% |
| Camps up | 98.6% | 98.8% | 98.8% | 100% |
| River monsters (nothing in the first 20 s) | 94.9% | 94.9% | 96.9% | 90.9% |
| Earned at the end, live and recorded | 14 746, 14 758 | 13 793, 13 790 | 10 932, 10 935 | 10 354, 10 357 |
| Events, whatever their second: live, recorded, in both | 304, 304, 303 | 342, 344, 340 | 316, 317, 316 | 284, 284, 284 |

The recorded figures of the three sample games are from readings made before
gold under a panel was left out; the live ones are with it. The tablet's game
first came out at 89.7% for towers down and 31.9% for towers low: the reader
looked for the first towers of the side lanes where they stand for the other
side (below), read one of them low off a hero's portrait beside it at 0:33,
and the live way kept that for ten minutes.

A tower's fall is seen about 4 s later than in the recorded reading, and the
player counts as dead a second or two longer. A whole game is read in about
105 s on this Mac, 0.11 s for each second of play; a look at the loading
screen takes 0.1 to 0.7 s.

**Not checked.** A game on the tablet read live as it is played: the one
game so far was recorded, read by the recorded pipeline and then read the
live way from the file. How late a picture is by the time it is read (the first one took
0.54 s to arrive; that includes starting the server). A device turned while
it is watched, and a pulled cable, beyond the made-up device of the tests. The
voice during a live game. Watching and recording the tablet at once was tried
for nine seconds through the running coach: 42 pictures were read while scrcpy
recorded, and a 1920x1200 file of the screen came into the library; a whole
game of it has not been.

**The session and the page** (`hok.live.session`, `hok.web`). The 对局 menu
lists the devices under 实时. Choosing one puts its screen in the player's
place; 开始 watches it, 录下来 also records it, 停止 ends both and puts the
recording into the library with the commands to run on it. The states arrive
as they are made and feed the same stream, map and coach as a recorded game's;
the coach is asked with the time of the newest state. A device's screen can
show anything on the device, so starting, stopping and the picture are refused
to any page not opened on this machine (by the name the page was reached
through; `hok serve --live-lan` opens them to the home network) and to another
site's page in this machine's browser. The player twice opened the page on
this machine by the home network's name and could not press 开始: a page
refused this way is now told the address that works here
(`http://localhost:<port>`) and shows it as a link. The page keeps the display awake while
a game is read: a browser slows a page that is not shown, and the coach with
it.

Loading PyAV beside OpenCV prints a warning that two copies of libavdevice
define the same classes. Neither copy's device capture is used.

Clause 6.4(6) of Tencent's game licence bans playing through third-party
software that Tencent did not make or authorise, with no exception for
advice-only tools. Enforcement is aggressive: in September 2026 a phone running
the Doubao assistant drew a "third-party assist tool" ban with its agent
switched off. So live use in ranked play risks the account, and USB debugging
being on is itself something a game can see. Recorded review has no such
problem, and practice or custom matches are the place to try live mode.

## 10. Build order

| Step | What | Done when |
|---|---|---|
| 0 | Library, contracts, ingest | Built: videos go in, audio and previews come out |
| 1 | Segment + register + clock | Every provided video has a correct `timeline.json`. Built for player-view videos, including cut, sped-up and frozen commentary videos and several matches in one video (section 8) |
| 2 | Teaching distillation | First playbook for your role from your teaching videos. Built: subtitle reader and transcripts for the twenty teaching videos (`hok subs`), card format and its check (`docs/CARDS.md`, `hok cards`), cards for all twenty videos and a playbook for each of the four roles plus a general one (`hok playbook`). Cards and playbooks are local files (`kb/cards/`, `kb/playbook/`), not in the repository |
| 3 | Minimap | Ten hero tracks, towers, camps, objectives per game. Started first at the user's request. Built: finding the minimap in a video, hero detection, team and identity, and the layers under the avatars (towers with health state, camps, buffs, river monsters, minion waves: `hok map`), each scored on checked real frames (section 8). Not built: tracking through stacks, broadcast layouts |
| 4 | Remaining HUD + events | Gold, K/D/A, cooldowns, kills and objectives in the event log. Built: score, K/D/A, gold, and from them the times of every kill, death and assist of the player; the ten heroes; the player's respawn times; cooldowns on the global client; who is dead and for how long, off the portraits beside the minimap (`hok dead`, added 2026-12-16 when the coach was seen taking dead enemies for missing ones); the river monsters and buffs by name, and a countdown over a river icon no longer read as the monster (2026-12-17). **Stopped here by the user's decision (2026-12-16):** pop-up text, scoreboard details, shop and end screen are not built |
| 5 | Main view + fusion | Fusion of what is read into one GameState: hidden-enemy belief and lane state from the minimap. Built: `uv run hok state <id>` (`hok.state`) writes `state.jsonl`, one GameState a second, from `hud.json`, `minimap.json`, `timers.json` and the roster; `--at 6:40` prints one in a few lines. A state holds only what was read at its moment or before (an enemy off the map keeps its last place and the age of the sighting; a tower is down after five readings in a row, about 4 s after it fell; where the reader names one hero at two places the one beside its last place is taken, and a jump across the map counts once it is seen twice, which removed every there-and-back flicker in the three games and left 22, 87 and 34 jumps of a tracked hero to somewhere other than its base, unexplained; a countdown beside a camp or a pit counts once two readings fall by as much as the clock moved, after which the 24 countdowns believed in one game are the 24 of the reader's own summary, each within 2 s), except that the clock, score, K/D/A and gold are the readers' cleaned values and the game clock comes from a timeline fitted to the whole video. Checked against the readers' own outputs on the three games that have both readings: the kill events equal the final score and the player's own kills and deaths in all three (36-12, 22-10, 23-23), and the eleven tower falls of one game sit at the reader's own times. Not checked against hand-labelled frames. Lanes and pits are named as the minimap draws them (top, bot): the side, and so which is the clash lane, is not read. **Not built by the user's decision (2026-12-16):** health, mana, levels and anything read from the main view |
| 6 | Pro cases + review mode | Review report on one of your own games. Built ahead of it, at the user's request (2026-12-16): the coach in replay mode, section 7 |
| 7 | Live | Spoken calls in a practice match. Built (2026-12-17, section 9): a device's screen as the source, watched only; the readers a picture at a time, agreeing with the recorded pipeline on the three sample games; the session, `hok live` and the page's 实时 source with recording. Not done: a game on the user's tablet, which first has to be recorded and read once |

Step 2 comes early on purpose: it gives you something to study after a few
videos, and it only needs the clock from step 1 to pin advice to game time.

On 2026-12-16 the user narrowed capture: "the most important part is already
done". What is left to build in perception is the rest of step 3 (towers,
camps, objectives and minion waves on the minimap); after that the work moves
to step 2 for mid lane and to step 6. The coach will therefore not know who
killed whom, items, health, mana or levels. Sections 2 to 5 still describe
those parts of the screen; they are a record of what is there, not a plan.

## 11. Tools

| Need | Choice | Note |
|---|---|---|
| Language, packaging | Python 3.12, uv | |
| Decode | ffmpeg (hardware decode on Apple Silicon) | |
| Detection | Ultralytics YOLO on MPS | Already used in `../vision` |
| Digits, icons, scene labels | Small PyTorch classifiers | |
| Text on screen | Apple Vision (`hok.ocr`), on-device | Used to find fields and read hero names; good on plain words and large numbers, poor on small digits between icons. Chinese on game fonts not benchmarked yet |
| Speech | FunASR Paraformer-zh with a hotword list first; Qwen3-ASR on MLX with a context prompt as second pass | To be benchmarked on real coach audio; section 12 |
| Storage | JSON lines, Parquet, DuckDB for queries | |
| Contracts | Pydantic | `src/hok/schema` |
| Knowledge base | YAML files in `kb/` | Readable and diffable by hand |
| Reasoning | For the coach, OpenAI API (`openai` SDK, Responses) by default or Claude API (`anthropic` SDK); prompt caching, JSON held to a schema | Sections 6.3 and 7 |
| Coach's page | FastAPI and uvicorn on 127.0.0.1, one HTML file, no build step | `hok.web` |
| The coach's voice | Qwen3-TTS 1.7B Base on MLX (mlx-audio), a program of its own under `tools/`; ElevenLabs as the paid choice; the browser's voice last | `hok.coach.voice`, `hok voice`; section 7 |
| A device's screen | adb and scrcpy's server, started for watching only; PyAV decodes the H.264 as it arrives | `hok.live.screen`; scrcpy 4 and 5 |
| Reference data | Official hero, item and spell lists and avatars (`hok assets`); `kb/heroes.csv` maps them to global-version names | 140 heroes, 115 items, 12 spells, 140 avatars, 32 global icons that differ |

## 12. Prior art

From a web survey on 2026-12-16. Every source below was opened and read unless
marked otherwise.

**Detection data for this game.** Nothing public is reusable at scale. The
Roboflow sets are tiny or off-target (10 to 2,945 images; the largest covers ten
heroes only), and the GitHub projects ship weights without data or a licence.
The closest work is a Bilibili demo of a YOLO model for all-hero minimap avatars
trained on synthetic data, with no public code. So the minimap training set is
built here, synthetically, as section 4 plans.

**Minimap tracking in other games.** Three results back the approach.

- PandaScore (League of Legends, 2018) trained on champion portraits plus
  synthetic minimap artefacts and used a sequence model to carry positions
  through overlaps: over 95% within 20 px. A detector trained on real frames
  failed on champions it had not seen.
- Maknee (2021) trained on fully synthetic minimaps and reached AP50 0.999 on
  real frames, against 0.20 for a model trained on 100k real crops at a single
  resolution. Fully covered icons were still missed, which is what tracking is
  for.
- PandaScore (2023) handles HUD layout changes by fitting a parametrised
  overlay template to detected boxes, the same idea as P2.

**Main view.** A Tencent paper (arXiv 1907.07854) found units by health-bar
template matching, took self / friend / enemy from the bar colour, then
classified the hero image. It ran at about 5 fps and broke on new skins. Hence
bars first here, and identity from the minimap link, not from the hero's look.

**State and intent representations.**

- JueWu-SL (arXiv 2011.12582): the feature list worth mirroring (health,
  cooldowns, gold, level, buffs, past positions; kill, gold and tower
  differences; time; a minimap grid) and the intent labels used in 6.2.
- TiG (arXiv 2508.21365): 40 macro actions built as verb x place: take or defend
  objectives and towers; fight or group by zone (three lanes, two river halves,
  each jungle, each high ground); clear minions by lane; take each buff and
  camp; recall; none. The prompt is the state JSON plus the candidate actions;
  the answer is analysis, then action. No code, data or weights are released.
  `kb/taxonomy.yaml` follows the same shape.
- Every Tencent system reads the game engine. None goes from pixels to state.

**Speech recognition.** Accuracy figures are vendor-reported on different test
sets, so the ranking is a starting point only.

| Model | Vocabulary biasing | On Apple Silicon |
|---|---|---|
| FunASR Paraformer-zh | Hotword list | Yes (`funasr`); speed not measured |
| Qwen3-ASR 0.6B / 1.7B | Context prompt | Yes (`mlx-qwen3-asr`); about 12-33x realtime on an M4 Pro |
| Fun-ASR-Nano | Hotword list | CPU; GPU support unconfirmed |
| SenseVoice-Small | None documented | Yes, very fast |
| Whisper large-v3 / turbo | Soft prompt only | Yes (`mlx-whisper`); weakest on Mandarin in FunASR's tests |

**Still open.**

- Whether the minimap avatar changes with the skin. In the one game checked it
  does not (two heroes in skins showed default avatars). One game is thin
  evidence; a recording of the same hero in two skins would settle it.
- Season timings. Sources disagree (the first objective spawn is given as 2:00
  or 4:00) and S46 announces further changes. They stay in per-season config,
  and timers read from the screen take priority.
- Position belief for hidden enemies. No MOBA-specific prior work was found.

Sources: [TiG](https://arxiv.org/abs/2508.21365) ·
[JueWu-SL](https://arxiv.org/abs/2011.12582) ·
[health-bar detection](https://arxiv.org/abs/1907.07854) ·
[PandaScore 2018](https://www.pandascore.co/blog/league-of-legends-getting-champion-coordinates-from-the-minimap-using-deep-learning) ·
[PandaScore 2023](https://pandascore.co/blog/automated-object-localisation-in-esports-video-streams) ·
[Maknee](https://maknee.github.io/blog/2021/League-ML-Minimap-Detection2) ·
[synthetic minimap demo](https://www.bilibili.com/video/BV1QHymYuEPD/) ·
[FunASR](https://github.com/modelscope/FunASR) ·
[mlx-qwen3-asr](https://github.com/moona3k/mlx-qwen3-asr/) ·
[map mirroring](https://zhuanlan.zhihu.com/p/269491417) ·
[Tencent game licence](https://game.qq.com/contract.shtml)

## 13. Assumptions to confirm

- The user plays the global version (said 2026-12-16) and names heroes in
  Chinese; their profile and hero pool are in `kb/player.yaml`
  (kept out of the repository; `kb/player.example.yaml` is the template). The videos
  studied so far are from the mainland client (王者荣耀), so both rosters and
  both sets of icons have to work. Knowledge is kept in Chinese. The official
  hero list of the global version has not been synced: the table rests on the
  mainland list, the Fandom wiki, 58 heroes shown on the official global site
  and what the user said, and the wiki is behind the game.
- Roles in scope: jungle, mid, farm lane and clash lane. Confirmed by the user
  on 2026-12-16; they do not play roam. Mid comes first (the user's choice);
  the order of the other three is not decided yet.
- Your own games will be screen recordings from your tablet (16:10, a layout the
  sample videos do not cover yet).
- Still open after the user's answers of 2026-12-16: their rank; what the
  global client calls Garuda, Lapulapu, Fatih and Devara in Chinese; pictures
  of Florentino (佛洛伦, in the user's jungle pool), Annette and Lorion, which
  no source found so far has, so the identity model cannot name them yet.
- The global client draws the same minimap avatars as the mainland one, as far
  as one video shows: on `pov_8a399c62` (global client, 2026-10) the reader,
  given the ten heroes from the loading screen, boxed and named the avatars on
  the six frames looked at. Not scored yet. A crowded cluster sometimes gets
  two boxes on one avatar.
- Frame times: until 2026-12-16 the frame sampler labelled every frame half a
  sampling step too early (15 s at one frame per 30 s). Fixed in
  `frames.py` and `prep.py`; the stored times of the `teach_35247930`
  golden set were corrected and checked against the video. Those of `clip_pov`
  could not be checked (its clip is not in the library). Scores are unaffected:
  they are computed on the stored images.
