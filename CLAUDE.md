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
- `src/hok/schema/` holds the contracts. `GameState` is what perception produces
  and what the knowledge pipeline and coach consume. Change it deliberately and
  bump `SCHEMA_VERSION`.
- `kb/` is the knowledge base. Cards are YAML, in the language of the source
  video, and every card cites the video id, time span and the coach's exact
  words. Never write a card from general knowledge of the game.

## Rules for perception code

- Find the HUD in each video before reading it; videos are letterboxed, cropped
  and covered by subtitles. No fixed pixel positions.
- Every reader reports confidence and can answer "occluded" or "unknown".
- A reader is finished when it has a score on hand-checked frames, not when its
  output looks right on one video.
- Look at real frames before designing a reader (`preview/` and `keyframes/`
  under each video).

## Boundaries

- Screen and audio only. No reading the game's memory, network traffic or files,
  and nothing that sends input to the game.
- Recorded video is the target. Live use is a later step, advice only.
- Videos are the user's study material: keep them local, never publish them or
  anything cut from them.

## Environment

macOS on Apple Silicon (use MPS for PyTorch). Run everything through `uv run`.
