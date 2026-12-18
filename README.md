# HoK Coach

Turns Honor of Kings (王者荣耀) video into structured game state and coaching
knowledge, then uses both to coach.

Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

What can be read off the screen besides the minimap, and the plan for reading
it: [docs/CAPTURE_PLAN.md](docs/CAPTURE_PLAN.md) (Chinese)

## Giving it videos

From a link (YouTube, Bilibili, anything yt-dlp reads):

```sh
uv run hok get https://www.youtube.com/watch?v=EeYQtAfxW8k      # a strong player's game (the default kind, pro_pov)
uv run hok get <link> --kind teaching --role mid --hero 张良     # say what it is while fetching
uv run hok get <link> --from 2:10 --to 18:30                    # only that part of a long video
uv run hok get <link> <link> <link>                             # several at once; --playlist takes a whole playlist
uv run hok get <link> <link> --kind auto                        # guess teaching or pro_pov from each title; fix a wrong guess with hok tag
```

It takes the sharpest picture up to 1080p at the highest frame rate, with
sound, and never downloads the same link twice. Next to the video it writes
`source_info.json`: the uploader's title, description and chapters, and the
date it was published. `--kind` is one of the four folders below.

From files, put each one in the folder that says what it is:

| Folder | For |
|---|---|
| `data/inbox/teaching/` | A coach explaining how to play |
| `data/inbox/pro_pov/` | A strong player's own screen |
| `data/inbox/pro_match/` | Tournament broadcast or spectator view |
| `data/inbox/my_game/` | Your own games, to be reviewed |

A `urls.txt` in one of these folders, one link per line, is fetched the same
way as `hok get`. Then:

```sh
uv run hok inbox
```

Each video moves to `data/videos/<id>/` and gets:

- `meta.json`: what it is, where it came from, what has been run on it
- `audio.wav`: 16 kHz mono, ready for speech recognition
- `preview/sheet_*.jpg`: small frames every 15 s, for skimming the whole video
- `keyframes/kf_*.jpg`: a full-size frame every 60 s

Links are downloaded with yt-dlp, which sites break from time to time. If a
link that opens in a browser fails, update it (`uv lock --upgrade-package
yt-dlp && uv sync`) or drop the file in directly; local files always work. No
browser sign-in is used unless you pass `--cookies-from-browser chrome`.

## Other commands

```sh
uv run hok list                                   # the library
uv run hok add <file> --kind teaching             # one local video, file left in place
uv run hok tag <id> --role jungle --hero 镜        # what a video is about
uv run hok tag <id> --kind teaching               # it was filed under the wrong kind: moves it and its checked frames to the new id
uv run hok prep <id> --force                      # redo audio and previews
uv run hok assets                                 # official hero / item / spell lists and avatars
```

## Minimap hero recognition

Finds each hero avatar on the minimap, its team (ring colour) and which hero it
is. Both models train on synthetic minimaps only; real frames are kept for
scoring.

```sh
uv run python -m hok.minimap.locate <id>                     # where the minimap sits in this video
uv run python -m hok.minimap.background <id>                 # clean map backgrounds from a video
uv run python -m hok.minimap.synth --train 6000 --val 500    # synthetic training images
uv run python -m hok.minimap.detector --epochs 30            # avatar + team detector (YOLO11n)
uv run python -m hok.minimap.identify --scenes 24000         # which hero (ResNet-18)
uv run python -m hok.minimap.review <id>                     # run on real frames, write check sheets
uv run python -m hok.minimap.review <id> --ally A B C D --enemy E F G H I --me X   # same, roster known
uv run python -m hok.minimap.score                           # score the reader on every checked golden set, and on avatars the user named
uv run python -m hok.minimap.names                           # draw kb/heroes.csv as a picture to check names against faces
```

The minimap is found in each video by matching the clean map background at
several sizes (`locate`, stored in the video's `meta.json`); `--box X Y W H`
overrides it. Broadcast layouts are not found yet. `kb/heroes.csv` is the hero
list: official Chinese name, global-version English name, and how each pairing
was verified. Extra pictures for a hero (a second face, a redrawn icon) go in
`data/assets/minimap/variants/<hero id>_<anything>.jpg` and train into the same
class. Checked real frames and their labels live in `data/golden/minimap/<id>/`.

## Clock, score, K/D/A, gold and the ten heroes

One command per video finds the HUD, reads the ten heroes off the loading
screen or the scoreboard, reads the four always-on numbers twice a second and
fits game time to video time, then looks for countdowns:

```sh
uv run hok hud <id>            # or --all; --no-timers skips the countdown search; --lang zh-Hans en-US for the mainland client
```

It writes, next to the video: `timeline.json` (which stretch of video is which
stretch of game time; cuts, a second match, a frozen picture and a stretch
played faster than the game each start a new stretch), `hud.json` (every reading, the cleaned series, and each step of
the score and of the player's K/D/A with its time), `screen_text.json` (all
text on screen once a second) and `timers.json` (the player's respawns, and
every place on screen that counts down: cooldown buttons, teammates' respawn
slots). The roster goes into `meta.json`, and the minimap reader takes the ten
heroes from there.

The parts, each runnable on its own:

```sh
uv run python -m hok.hud.layout <id> --show out.png    # where the clock, score, K/D/A and gold sit in this video
uv run python -m hok.hud.roster <id>                   # the ten heroes and the player's own, per match: loading screen, else scoreboard (needs the text sweep); --redo
uv run python -m hok.hud.read <id>                     # read the whole video; --refit keeps the readings and only fits again
uv run python -m hok.hud.review <id> --n 32            # sample frames, pre-label them, draw check sheets for a person
uv run python -m hok.hud.score                         # score the digit reader on the hand-checked frames
uv run python -m hok.hud.digits_synth --n 8000 --val 600   # synthetic digit sheets
uv run python -m hok.hud.digits train --epochs 40          # digit reader v1, synthetic only
uv run python -m hok.hud.digits_real build                 # real HUD rows, labelled by the game's rules
uv run python -m hok.hud.digits_real train --name hud_digits_v2   # v2: v1 + the real rows
uv run python -m hok.hud.screen_text <id>              # all text on screen, once a second
uv run python -m hok.hud.timers <id>                   # countdowns: own respawn, cooldown buttons, respawn slots; --text-only leaves the digit reader out
uv run python -m hok.hud.timers <id> --review          # check sheet of the cooldown buttons; --seed N draws other moments (a sheet looked at while fixing is spent)
uv run python -m hok.hud.timers --score                # score cooldowns on the hand-checked sheets
uv run pytest -q                                       # the timeline and cleaning rules
```

How it works: the fields are found once per video with on-device text
recognition (`hok.ocr`, Apple Vision), because every video places them
differently. The numbers themselves are read by a small detector of the ten
digits (`hok.hud.digits`): text recognition alone gets the clock and the gold
right but not the score or the K/D/A, which sit between icons. The detector is
first trained on synthetic rows, then on real rows from the library's videos
that are labelled without a person: a row is kept only when the reading agrees
with a value the game's rules give (the clock must match video time minus match
start; kills, deaths and assists never go down). Hand-checked frames
(`data/golden/hud/<id>/`) are never trained on and give the score.

Countdowns are found without knowing the layout: a number at a fixed place
whose value falls by one a second is a countdown, and what it follows says what
it is (the player's own respawn starts when their deaths go up, a teammate's
when the enemy's kills go up, a cooldown starts over and over from the same
value).

## Towers, camps, buffs, river monsters and minion waves

```sh
uv run hok map <id>            # after hok hud; --redo reads the video again
```

Reads the layers under the avatars off the minimap twice a second and writes
`minimap.json` next to the video: each tower as up, low (its icon drains with
its health) or down, with the window in which it fell; camp and buff markers
cleared and back, with the countdown before a buff returns; the two river
monsters, which icon each pit shows (the gold one is the Tyrant, 小龙; the
purple one the Overlord, 大龙) and whether it is there, away, or counting down;
minion dots per lane and the start of each wave. Scores are in
`docs/ARCHITECTURE.md` section 8.

```sh
uv run python -m hok.minimap.layers <id> --sheet 6 --seed 3   # check sheet of random moments, enlarged
uv run python -m hok.minimap.layers --score                   # score against the hand-checked sheets
```

## Who is dead

```sh
uv run hok dead <id>           # after hok hud and hok map: deaths.json
```

An enemy who is not on the minimap is either out of sight or dead, and the two
call for opposite things. The game draws which: beside the minimap, a dead
enemy's portrait in a red ring with the seconds until he is back, and each
teammate's portrait, grey while he is dead. `hok dead` finds the two rows in the
video (players scale and move them) and reads them twice a second. How it was
checked, and what it gets wrong, is in `docs/ARCHITECTURE.md` section 8.

## One game state a second

```sh
uv run hok state <id>            # after hud, map and dead: state.jsonl, one GameState a line
uv run hok state <id> --at 6:40  # the state at that game time, in a few lines; --full for every field
```

The state at a moment holds only what was read at that moment or before: where
each of the ten heroes is or was last seen and how long ago, who is dead and
for how many more seconds, towers, camps, river monsters, minion fronts, the
score, the player's K/D/A, gold, respawn and cooldowns, and the events of the
last minute. Without `deaths.json` the state is still built, and says of
nobody but the player whether he is alive.

The short form (`--at`, and what the coach reads) uses a player's names: 小龙
and 大龙 by the icon in each pit; the red and the blue buff of each side (the
minimap draws the four alike, so this goes by the place: a player sees his own
red buff on the bottom side); which side lane is 发育路 and which 对抗路, by
the side the 小龙 is on. It also says how the sides stand: the lead in kills
and in towers, and how often each hero has died so far. The two teams' gold is
not in it: the screen shows it only in the scoreboard panel, which is not read.

The player's own income is in it. The screen shows only his unspent gold, so
the fusion adds up its rises (a fall is a purchase): `earned` so far,
`gold_per_min` over the game, and `gold_last_min`. Against the end screens of
the three sample games the sum was 0.4 % under, 0.6 % under and 1.5 % over.

Some things in a state are worked out, not read, because a reader of the JSON
would have to do sums over coordinates to get them. Each rests on a number
measured in the sample games, but the towers' protection, which is the
player's word:

- `camps_back_est_s`: when a camp of the player's side that was taken is due
  back, 70 s for a small camp and 90 s for a buff. A countdown the map itself
  shows (`camps_back_in_s`) is believed first. The enemy's camps are not
  reckoned: the map shows one gone when someone next looks, not when it went.
- `wave`: the minion clock. A wave leaves each base at 0:15 and every 33 s,
  and is at the middle of its lane 18 s later.
- `near_me`: the teammates and enemies within a fight's reach of the player.
- `fight`, when at least two of each side and five heroes in all stand around
  him: how many against how many, which teammates stand between him and the
  enemies, the enemies nearest first with their class and the seconds to
  reach him, and the enemies alive and out of sight.
- `farm`: the sources of gold he could be at soonest (camps, buffs, the waves
  whose place is known), each with the walk to it, the wait for it and who
  stands at it.
- `towers_protected_s`: until 4:00 the towers cannot be brought down, and the
  coach calls for none.
- `role` on two of the enemies, and `watch`: which enemy is the mid laner and
  which the jungler, from who was seen holding which lane in the first four
  minutes (right in four games of four, named between 0:45 and 2:13), and
  where the two are now: the place, the seconds off the map, the walk from
  there to the player, and the hero's class. Until the lanes say, the two
  are guessed from the lanes each hero is usually played on by the game's
  own hero list and marked as a guess (right for all eight in those four
  games, from the first second). The page shows it above the calls every
  second.

## The coach, on a recorded game

```sh
uv run hok serve --open          # http://127.0.0.1:8791; the page has a menu of models, --model sets the one it starts with
uv run hok coach <id> --at 6:40  # one call from the command line; --dry prints what would be sent
uv run hok coach <id> --at 6:40 --mode gold   # the same moment in the 极速刷钱 mode
uv run hok coach <id> --at 6:40 --hero 西施    # taught as that hero, whatever hero the screen showed
uv run hok presets               # the page's presets (a role and a hero of kb/player.yaml) and the cards behind each hero
uv run hok judge <id> --from 1:00 --to 3:30 --mode gold --tag r4   # the coach over a stretch, judged; a paid call a question
uv run hok judge <id> --score r1 r4                                 # the counts of saved runs, no call
```

The page plays a game that has a `state.jsonl`. Left: the video, a drawing of
the state, and the state of each second as JSON. Right: the coach, asked every
five seconds with the state of every second since it last asked and nothing
later. It says two kinds of thing, and names the knowledge cards each rests on:

- a call: what to do now, with the thing that set it off before it ("敌方刚掉
  一人，叫婉儿一起抢中线"), or silence. A fact with nothing to do about it
  is not a call;
- a briefing, as each stage of the game begins (the opening, the two halves of
  laning, the first dragon, after laning, the ten-minute dragon, closing): how
  the player's hero and role play the stage, in up to six points, each resting
  on a card, and what the knowledge base does not yet say about it.
  `uv run hok coach <id> --at 0:10 --brief` prints one.

The page's 预设 menu is a role and a hero the player plays on it (中路 妲己),
from `kb/player.yaml`. With a hero chosen the coach is given, ahead of the
role's guide, every card about playing that hero, under what it is about
(skills, lane, ganks, fights and position, items, matchups), and teaches the
hero and not the lane alone. What it says of a hero is what a card says: a
hero no teaching video has covered has no cards, the menu and the page say so,
and the coach teaches his role.

The coach weighs how the sides stand (kills, towers, who is alive, who keeps
dying) before it speaks.

The page's 模式 menu chooses what the coach is for. 标准 coaches the game as the
guides teach it. 极速刷钱 puts one thing first, gold a minute against a target
of 1000: every call says where to go and what to take next so that the gold
keeps coming, every briefing is the stage's farming route, and a strip above
the calls shows what the player has earned, his rate over the game and over
the last minute, and how far that is from the target. Changing the mode starts
the coach's memory of the game again.

The mode's rules hold what each source pays, measured in the sample games (a
small camp about 60, a buff 100 to 135, a wave 220 to 270, a kill 150 to 200),
and what follows from it: a jungle or a lane alone is at most 550 to 650 a minute, so
1000 takes both and kills besides. The next source is the first safe one in
`farm`. A laner is on his lane when the wave is and takes a camp between
waves. Whether to fight or to enter the enemy's jungle goes by numbers, the
player's group against the enemies who could be there: the coach cannot see
health, so it does not call him out of a fight he is not outnumbered in, and
it calls him out at once when he is.

`hok judge` is how a change to those rules is checked. It runs the coach over
a stretch of a recorded game and prints each call beside what the player did
in the next half minute and what that paid, and it counts the calls that sent
him away from enemies beside him when he was not outnumbered. Nobody follows
the calls on a recording, so what a call would have earned is not measured.

The model is chosen on the page, from a menu that says which ones are signed
in; the choice is kept by the browser, and changing it in the middle of a game
keeps what the coach has said so far. `--model` (for `hok coach` and `hok
judge` too) takes the same names:

| Model | Sign-in |
|---|---|
| `gpt-6.2-sol` (the default), `gpt-6.1-terra`, `gpt-6-luna`, `gpt-6.3-astra` | `OPENAI_API_KEY` |
| `deepseek-flash` | `DEEPSEEK_API_KEY` |
| `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`, `claude-fable-5-2` | `ant auth login`, or `ANTHROPIC_API_KEY` |

The state and the role's guide are sent as text, the video is not. With the
default model a call takes 3 to 5 s (7 to 9 with a briefing) and a 16-minute
game asked every 5 s costs about $2.

`deepseek-flash` is asked without thinking unless `--effort` says otherwise:
that way a call takes 0.8 to 4.2 s (1.3 median) and costs about $0.0007, some
$0.15 for a 16-minute game (twice that in DeepSeek's peak hours, 01:00 to
04:00 and 06:00 to 10:00 UTC on weekdays). Thinking at `low` it took 10 s a
call and ran past the time limit twice in 13. On the one minute both models
were asked about it spoke 12 times in 13 where `gpt-6.2-sol` spoke 5, and it
names camps in words the state does not use: the rules were written and judged
on the GPT model, not on this one.

Some rules of the game no reader gives the coach, and the player has said them:
before 4:00 the towers are protected, so no call is to hit one; a buff is the
jungler's, so a player in another role is sent to small camps only and is
shown no buff among his sources of gold before 6:30; where the enemy's mid
laner and jungler are comes before everything but a call to run; and a step
into the enemy's jungle is called only when the time, the teammates and the
enemies all allow it. A call starts from where the player stands now, not
from the lane his role began on, and names a place by its lane (发育路河道,
对抗路一侧), never as upper or lower; the wave is spoken of seldom; and when a
team fight gathers around him the call is where to stand, from who is before
him, who is nearest and who is out of sight. A call the model makes within
12 s of the last, or worded like one of the last half minute, is shown small
and not said.

The page can say a call aloud. 语音 turns the voice on and off, 读解释 adds the
explanation printed under the call, and 声音 chooses the voice. What is said
is the line in large type, the fact and the action; a stage's briefing is never
read out. A main line that has begun is said to its end: a call that comes
meanwhile waits for it, and an explanation gives way to anything new. 报点
adds a line the page makes itself, with no model asked: where the enemy's
jungler and mid laner are, the second one of them shows on another side of
the map, comes near (this alone cuts into a sentence), goes missing or dies.
The game's own sound is turned down while the coach talks.

The voice is a model on this machine, Qwen3-TTS 1.7B Base through MLX, and
costs nothing. The page's 本地语音 button starts and stops it (the first start
fetches 4.5 GB of weights; after that it is ready in about 7 s), and
`uv run hok voice` runs it in a terminal. It speaks in the voice of a clip:
put `data/voice/<name>.wav` (5 to 15 s of one speaker) beside `<name>.txt`
with the clip's words, and `<name>` is in the menu. Use your own voice or a
made one, not someone else's; `docs/VOICE_RUNBOOK.md` has the steps. A call of 20 characters is ready 1.5 to 1.9 s
after it is shown and takes 5 to 6 s to say.

声音管理 on the page (`/voice`) makes a voice from a recording you load: give
it a name, the file, and the words said in it if you have them. Nothing is
trained: the model speaks in the voice of the clip it is handed, so the page
cuts 6 to 12 s of even talk between two pauses and keeps that. It asks whose
voice the recording holds and keeps nothing without an answer.

The model can do its work on another Mac of the house and leave this one's
memory and GPU to the readers:

```bash
tools/voice_host.sh user@name.local        # copies the program and the model there, and keeps it running
HOK_VOICE_URL=http://name.local:8793 uv run hok serve
```

The other Mac needs Apple Silicon, Remote Login on, and this Mac's SSH key
allowed for that user (`ssh-copy-id user@name.local`, typed by you: no password
goes through the coach or its tools). Its program answers the home network's
addresses only, never a web page, and waits without the model in memory: the
page's button then reads `name 语音` and loads it there (8 s) or lets it go.
The voices stay in `data/voice/` here and go with each sentence. Speed is that
Mac's: an M4 mini makes speech about as fast as it is said, so a call of 20
characters is heard 5.5 s after it is shown, against 1.5 s on an M5 Max
(the mini was in Low Power Mode when timed; not timed again with it off).
That is too slow for a call every 5 s: each sentence arrives as the next call
is shown and is dropped, so nothing is heard. Ask less often, or use a
quicker voice.

ElevenLabs is the paid choice in the same menu, with `ELEVENLABS_API_KEY` set
(`--voice-model`, default `eleven_flash_v2_5`): $0.04 per 1 000 characters by
the list price, about $0.0008 for a call and $0.004 with its explanation, and
a call of 16 characters comes back in about 0.3 s (0.6 s from
`eleven_v4_turbo`, the same price). The sentence is all
that is sent to it. An explanation of 79 characters took 16 s to say, longer
than the default interval, so with 读解释 on the next call usually cuts it
off: ask less often (每隔 15 秒) to hear them through. With neither, the
browser's own voice speaks.

## Live: the game as it is played

```sh
uv run hok live                  # the devices adb sees, and whether each one's games can be read yet
uv run hok live watch            # read the screen for a few seconds and say what arrives
uv run hok live record           # record the screen into the library until Ctrl-C, then print what to run on it
uv run hok serve                 # the page: choose the device under 对局 › 实时, press 开始
```

A phone or tablet with USB debugging on is read the way scrcpy reads it, but
for watching only: no touch or key can be sent, no sound is taken, the device
is not woken (`hok.live.screen`). The readers then work a picture at a time
(`hok.live.engine`) and give the coach the same state a second as a recorded
game does, so the page, the modes and the voice are the ones above.

The first game on a device is recorded, not coached: where its HUD sits is
taken from a recording of the same device that `hok hud`, `map`, `dead` and
`state` have read. Tick 录下来 and press 开始, play one game, press 停止, run
the commands the page shows. From the next game on, 开始 before the loading
screen (it names the ten heroes) and the coach follows the game.

Read the live way, the three sample games agree with their recorded reading
on a hero's place in 99.6 to 100% of sightings, on who is dead in every
second, and on towers, camps and river monsters in 95 to 99% of seconds
(`docs/ARCHITECTURE.md` section 9, with what is read later live: a kill by a
second, gold by a second and a half, a tower's fall by about four). No game on
a tablet has been read yet.

Starting, stopping and the screen's picture work only in a browser on this
machine, unless the server is started with `--live-lan`. Live use in ranked
play risks the account: Tencent's licence bans third-party software whether or
not it only advises. A practice or custom match is the place for it.

## Teaching videos and articles: transcript and cards

```sh
uv run hok get <link> --kind teaching --role mid   # YouTube or Bilibili
uv run hok subs <id>           # read the burned-in subtitles into transcript.json; --redo recognises again
uv run hok subs <id> --captions   # a video with no burned-in subtitles: use its caption file
uv run hok text <file or link> --title ... --author ... --role mid   # an article or pasted text; --show prints what a page gave
uv run hok backup              # pack kb/cards and kb/playbook into data/kb_backups before changing them
uv run hok script <id>         # print the transcript for reading
uv run hok cards               # check every knowledge card against the transcript it quotes
uv run hok playbook mid --titles   # every card in one line, to write or extend the outline from
uv run hok playbook mid        # build kb/playbook/mid.md from kb/playbook/mid.outline.txt and the cards
```

A card is one piece of advice a coach gave, with the source, the place in it
and his exact words (`docs/CARDS.md`). A playbook is a study guide for one role:
an outline orders the cards into chapters and puts cards that make the same
point side by side; every sentence in it comes from a card, and every card
links to the second of the video where it was said. Cards and playbooks are
local files under `kb/cards/` and `kb/playbook/`: they quote the videos word
for word and are not part of this repository.

## Layout

```
src/hok/schema/   data contracts: GameState, Event, Card, VideoMeta
src/hok/          library, prep, assets, cli, frames (decode), ocr (on-device text recognition, macOS)
src/hok/live/     live use: screen (a device's screen over adb, watched only), engine (the readers a picture at a time), session (watching, reading, recording)
src/hok/minimap/  minimap hero recognition: locate, synth, detector, identify, reader, review; layers (towers, camps, buffs, river monsters, minions)
src/hok/knowledge/  teaching videos: subtitles (transcript), cards (load and check), playbook (study guide from cards)
src/hok/hud/      HUD numbers: layout, roster, digit reader, whole-video read, timeline, review, score
tools/            qwen_voice.py: the voice model's own program, with its own dependencies (run by `hok voice` and the page's button); voice_host.sh puts it on another Mac of the house
tests/            the timeline and cleaning rules, the minimap layer rules, the subtitle and card rules
kb/               knowledge base: hero table, player profile, taxonomy, glossary; cards and playbooks (local only)
data/             videos, assets, datasets, golden frames (local only)
models/           trained weights (local only)
docs/             design
```

Requires Python 3.12, uv and ffmpeg; for YouTube links also deno, which
yt-dlp uses to read the site's player.
