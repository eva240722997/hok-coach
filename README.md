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

## Layout

```
src/hok/schema/   data contracts: GameState, Event, Card, VideoMeta
src/hok/          library, prep, assets, cli
src/hok/minimap/  minimap hero recognition: locate, synth, detector, identify, reader, review
kb/               knowledge base: hero table, player profile, taxonomy, glossary, cards
data/             videos, assets, datasets, golden frames (local only)
models/           trained weights (local only)
docs/             design
```

Requires Python 3.12, uv and ffmpeg; for YouTube links also deno, which
yt-dlp uses to read the site's player.
