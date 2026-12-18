# HoK Coach

A coach for Honor of Kings (王者荣耀) built from video. Read
`docs/ARCHITECTURE.md` before changing anything; it holds the design, the build
order and which parts exist.

## How the work is organised

- The user supplies videos: coach teaching sessions, pro games, their own games.
  Most arrive as YouTube links: `uv run hok get <link> --kind <kind>` downloads
  and registers one (`src/hok/fetch.py`). Files go through `uv run hok inbox`
  (from `data/inbox/<kind>/`) or `uv run hok add`. Each lands in
  `data/videos/<id>/` with `meta.json`.
- `uv run hok hud <id>` finds the HUD of a video, reads the ten heroes off the
  loading screen or the scoreboard and the clock, score, K/D/A and gold twice a
  second, and writes `timeline.json` and `hud.json` beside the video
  (`--lang zh-Hans en-US` for a mainland-client video, or the global client
  set to Chinese). On a loading-screen card the hero's name is the line at
  its place, not whichever line matches a hero: skins and players are named
  after heroes too. Game time anywhere
  else comes from `hok.hud.read.game_time`, never from video time.
- `uv run hok map <id>` (after `hud`) reads towers, camps, buffs, river monsters
  and minion waves off the minimap into `minimap.json`.
- `uv run hok dead <id>` (after `hud` and `map`) reads who is dead off the
  portraits beside the minimap into `deaths.json`: without it an enemy who is
  dead only counts as out of sight.
- `uv run hok state <id>` (after `hud`, `map` and `dead`) fuses what they read
  into one `GameState` a second (`state.jsonl`), each built only from readings
  up to its own moment. It reads no picture itself.
- `uv run hok serve` is the coach's page (`hok.web`, `hok.coach`): a recorded
  game plays, its state goes by, and every few seconds the model is asked for a
  call with the state of every second since it last asked, and nothing later.
  A call is an action, with the fact that set it off: a fact alone is not
  said. The one exception is the page's own 报点: where the enemy's jungler
  and mid laner are, said by the page the second it changes, at the player's
  request and with no model asked. A call the model makes too soon after the
  last one, or worded like a recent one, is shown small and not said
  (`agent.hold`); an urgent one while he is outnumbered always is. A call
  starts from where the player stands now (`me.zone`, `farm`), not from the
  lane his role began on. A place is named by its lane (发育路河道, 敌方对抗路
  一侧), never as upper or lower: the page's `placeName` and the rules say
  so, and `agent.lane_words` rewrites what the model wrote. As each stage of the game begins the coach also writes a briefing of
  how the player's hero and role play it; a point of it that rests on no card
  is dropped. What the coach knows of a hero comes from the cards only.
  A preset (the page's 预设, `--hero`, `uv run hok presets`) is a role and a
  hero of the player's own list (`kb/player.yaml`): the guide then opens with
  that hero's cards from every guide, under what each is about
  (`knowledge.digest`, `knowledge.topic`), and the rules have the coach teach
  the hero: his position, his fights, his items as a card names them. The
  preset's hero is the player's word and stands against the one read off the
  screen. A hero with no cards has no section and the coach is told so: his
  skills and items are never filled in from memory of the game, a teaching
  video is what fills them. While the player is dead the coach is asked
  about his hero's item cards outright (`agent.shopping`), each card once a
  game: that is when he can shop, and the rules alone did not bring it up.
  Which cards are about items is read from their words (`knowledge.about_gear`:
  a card says 出装 or 铭文), never from a list of item names.
  A mode (`coach.agent.MODES`) is what the player wants out of the game: the
  standard one, and 极速刷钱 (`--mode gold`), in which every call is about
  making gold fastest against 1000 a minute. A mode adds a section to the
  rules; a number in it is one measured in the videos, never one remembered
  from the game. A change to a mode's rules is judged before it is kept:
  `uv run hok judge <id> --from 1:00 --to 3:30 --mode gold --tag <name>` puts
  each call beside what the player did next, and `--score <name> ...` counts
  saved runs without calling the model. A stretch that was looked at while
  changing the rules is spent, like a check sheet: score a new one too.
  The rules and the role's guide go first in the request and must stay
  byte-for-byte the same from call to call (the API caches them); anything that
  changes goes in the user message.
  The model is a GPT one by default (`OPENAI_API_KEY`); the page's menu and
  `--model` also take `deepseek-flash` (`DEEPSEEK_API_KEY`) and the Claude
  ones. A model thinks at `low` unless `agent.EFFORT_OF` gives it its own
  default (`deepseek-flash`: none, measured) or `--effort` is given.
  A provider is given its own key only, never another's. A model for
  the menu goes in `agent.OFFERED` with its list price in `agent.PRICE`, read
  off the provider's own page on the day, not remembered. A call to any of
  them spends the user's money: keep test runs to a few ticks, and say
  afterwards what they cost.
  A rule of the game that no reader gives (the towers' protection before
  4:00, a buff being the jungler's) enters as the player's word: the constant
  says so and quotes it, and what the sample games show beside it is written
  down. A call that names where an enemy is still carries an action.
  The page says a call aloud when 语音 is ticked (`coach.voice`): the line in
  large type only, its explanation when 读解释 is ticked, never a briefing.
  A main line that has begun is said to its end: what comes meanwhile waits
  for it, the newest only, and is dropped if it has waited too long. Anything
  new cuts into an explanation; only the enemy's jungler or mid laner coming
  near cuts into a main line. A change to this is run through the page's own
  code with the sound stubbed out before it is kept.
  The voice is a model on this machine (`tools/qwen_voice.py`, Qwen3-TTS
  through MLX, a program of its own with its own dependencies; `uv run hok
  voice`, or the page's 本地语音 button, which starts and stops it). It speaks
  in the voice of a clip in `data/voice/` (local only): the user's own voice
  or a made one, never a clip of someone else. A voice is made on the page's
  声音管理 (`/voice`, `coach.clips`): a recording the user loads is cut to a
  clip, nothing is trained, and the person adding it says whose voice it is.
  The model can do its work on another Mac of the house
  (`tools/voice_host.sh user@name.local`, then `HOK_VOICE_URL`): there the
  program runs under launchd with `--lan --standby`, lets in the home
  network's addresses only and never a web page, and waits without the model
  until the button asks. The clips stay here and go with each sentence. That
  Mac is reached by this Mac's SSH key only: a password for it is never used,
  typed or kept, whoever offers it. ElevenLabs
  (`ELEVENLABS_API_KEY`) is the paid choice in the same menu and is never
  fallen back to by itself; it is paid by the character, so the same care
  goes for its tests. The browser's own voice is the last resort.
- Live use (`hok.live`, `docs/ARCHITECTURE.md` section 9): `uv run hok live`
  lists the phones and tablets adb sees, `hok live record` records one's
  screen into the library, and the page's 对局 menu has them under 实时. The
  screen is watched and never touched: `screen.ARGS` starts scrcpy's server
  with no control channel, no sound and no wake-up, and a test holds that.
  The readers work a picture at a time (`live.engine`), each state from that
  picture and earlier ones only. Where the HUD sits comes from a recording of
  the same device that the recorded pipeline has read, so a new device's
  first game is recorded and read, not coached. A change to the engine is
  checked by reading a sample game the live way beside its `state.jsonl`
  (`uv run python -m hok.live.engine <id> --out ...`), and the figures in
  section 9 are redone. Starting, stopping and the screen's picture are for
  the machine the server runs on (`server.LOCAL`); do not loosen that without
  the user asking.
- Teaching videos are the knowledge base, not test material for the readers:
  `uv run hok subs <id>` reads the burned-in subtitles into `transcript.json`,
  `uv run hok script <id>` prints it, cards are written from it by the rules in
  `docs/CARDS.md`, and `uv run hok cards` checks every quote against the
  transcript. `uv run hok playbook <name>` builds a study guide from an outline
  and the cards; the outline orders and groups cards and adds no advice.
- New material for the knowledge base (a video, an article, pasted text) goes
  through the `hok-kb` skill. A video without burned-in subtitles:
  `uv run hok subs <id> --captions`. An article: `uv run hok text <file or
  link>`; its cards cite sentence numbers. `uv run hok backup` before changing
  `kb/cards/` or `kb/playbook/`: they are not in git.
- `src/hok/schema/` holds the contracts. `GameState` is what perception produces
  and what the knowledge pipeline and coach consume. Change it deliberately and
  bump `SCHEMA_VERSION`.
- `kb/` is the knowledge base. Cards are YAML, in the language of the source
  video, and every card cites the video id, time span and the coach's exact
  words. Never write a card from general knowledge of the game. `kb/cards/` and
  `kb/playbook/` are local only: they hold the coaches' words.

## Rules for perception code

- Find the HUD in each video before reading it; videos are letterboxed, cropped
  and covered by subtitles. No fixed pixel positions.
- Every reader reports confidence and can answer "occluded" or "unknown".
- A reader is finished when it has a score on hand-checked frames, not when its
  output looks right on one video.
- Look at real frames before designing a reader (`preview/` and `keyframes/`
  under each video).
- Hand-checked frames (`data/golden/`) are for scoring only. Training data is
  synthetic, or real frames labelled by a rule of the game (`hud/digits_real.py`),
  and leaves out frames within a second of a golden one.
- A model trained on synthetic pictures is chosen by its score on real checked
  frames, not by its score on synthetic validation pictures: the two disagreed
  for the digit reader.
- A check sheet that was looked at while fixing a reader is spent. Draw a new
  one (`--seed`) for the score, and report the first scoring of it.
- A new video is a test: run the readers on it before touching them, check a
  sheet, and write down what broke. Most faults so far were found this way and
  were in the rules around the readers (timeline, which place is whose), not in
  the reading.
- Commentary videos are cut, sped up and frozen. Anything timed goes through
  `timeline.json` (`game_time`, and `timers.game_axis` for countdowns), never
  through differences of video time.
- Panels cover parts of the HUD for seconds at a time (the big map, a
  teleport's picture, the scoreboard). A reader of a HUD element says whether
  the element is on screen, and what was read under a panel is not a reading:
  the portraits of the dead "vanished" and teammates "died" under each one.
- Some of a thing's colour at its place is not the thing: in the minute before
  a river monster comes, its countdown is printed over the pale icon in the
  monster's own bright colour, and was read as the monster being there.
- What the minimap does not draw is not guessed from memory of the game: which
  buff is red was settled by looking at each buff in the main view.
- What the player has earned is the sum of the rises of his unspent gold
  (`state.Income`), fed every HUD reading. A rise too large for one step is a
  misread coming or going and is not income. The check is the end screen's
  figure for the player. Gold is read only while the counter's money bag is
  on screen and every digit is sure: the shop is a see-through panel over
  it, and what showed through was summed as income.
- What a state works out for the coach (`farm`, `near_me`, `fight`, `wave`,
  `camps_back_est_s`, `watch`, in `state.brief`) uses constants measured in
  the sample games, at the top of `state.py`. Which enemy is the mid laner
  and which the jungler is worked out too (`state._roles`, from who is seen
  holding which lane until 4:00) and is named only when the fit is clear.
  Until then the two are guessed from the lanes each hero is usually played
  on and marked `role_by: usual` (`hok.heroes`). A hero's class and usual
  lanes are columns of `kb/heroes.csv`, filled from the game's official hero
  list by `tools/official_heroes.py`, never from memory; a hero the list
  does not have, or one played in several kits, is unknown, except a hero
  of the global version whom the table gives another's skills (`kit_of`:
  法提赫 plays 曹操's), who takes that hero's class and lanes. A
  camp's return is reckoned only for the player's side: scored against the
  returns the reader saw, the enemy's were right less than half the time.
- The first tower of each side lane stands at one of two places, by the side
  the game is seen from: the table of places is chosen for each game from
  its own clean map (`layers.sites_on`), never taken as the one table. The
  four games the table was measured on were all seen from one side, and the
  first game from the other read two towers as never standing.
- A tower's minimap icon is its health bar: it empties from the top as the
  tower loses health, and a drained icon is a standing tower. Only plain map
  is a fallen one.
- Frame times come from `hok.frames` (`fps=...:round=up`); a plain ffmpeg `fps=`
  filter labels frames half a step early.

## Boundaries

- Screen and audio only. No reading the game's memory, network traffic or files,
  and nothing that sends input to the game.
- Recorded video is where the readers are made and scored. Live use reads a
  device's screen and speaks advice, nothing more; in ranked play it risks the
  account, so it is tried in practice and custom matches.
- Videos are the user's study material: keep them local, never publish them or
  anything cut from them.

## Environment

macOS on Apple Silicon (use MPS for PyTorch). Run everything through `uv run`.
`uv run pytest -q` and `uv run ruff check src tests` before committing. The
repository is public: no videos, images, weights, cards or `kb/player.yaml` in it
(`.gitignore` covers them, and the backups under `data/kb_backups/`; check
`git status` before each commit).
