# Writing knowledge cards from a teaching video or an article

A card is one piece of advice a coach gave, written so that a player can act on
it, with the place in the source where it was said. The schema is
`src/hok/schema/knowledge.py`; a finished file to copy the form from is
`kb/cards/mid/teach_1416e89f.yaml` (local, see "Where cards live").

## The source

```
uv run hok script <video_id>     # the transcript: start in seconds, m:ss, the line
```

The transcript is the only source. Nothing from general knowledge of the game
goes into a card: not a reason the coach did not give, not a number, not a hero
the coach did not name. If the coach gave no reason, `rationale` is `""`.

Where a transcript comes from, best first:

| Source | Command | What to expect |
|---|---|---|
| Subtitles burned into the video | `uv run hok subs <id>` | The creator's own text, read by text recognition: a wrong character here and there |
| The video's caption file | `uv run hok subs <id> --captions` | The uploader's captions are as good as subtitles. Automatic captions are speech recognition: names of heroes and game terms are often wrong, and a line whose meaning is not plain is left out |
| An article or pasted text | `uv run hok text <file or link>` | Exact. One line a sentence, numbered |

A video with neither subtitles nor captions has no transcript yet: speech
recognition is not built.

The reading has slips: a wrong character here and there, a line read twice, a
stray character at the end of a line. Where the meaning is still plain, use the
line. Where it is not, leave that point out; do not guess what was meant.

## What becomes a card

- Go through the whole transcript in order. Every point of teaching gets a card:
  a rule (when X, do Y), a principle, a timing, a matchup, a way to execute
  something, a common mistake and its fix.
- One card, one piece of advice. A list the coach gives as a list ("three
  things") stays one card. Two different situations are two cards.
- Greetings, requests to like and subscribe, jokes, and play-by-play with no
  lesson in it ("nice, got the kill") are not cards.
- When the coach explains a general point through the game on screen, write the
  general point, and put what was on screen into `situation`.
- A teaching video of five minutes gives about twenty cards. Fewer than one card
  a minute of teaching means points were skipped.

## Fields

| Field | What goes in it |
|---|---|
| `id` | `<video id without teach_>-<two digits>`, in the order of the video (three digits throughout when a file has more than 99 cards) |
| `title` | The advice in one line |
| `kind` | `principle`, `rule`, `timing`, `matchup`, `mechanic`, `mistake` |
| `roles` | `clash`, `jungle`, `mid`, `farm`, `roam`. The roles the advice is for; `[]` when it is for everyone |
| `heroes` | Only when the advice is about playing that hero: it rests on the hero's skills, items or limits. General advice a coach merely shows on a hero carries none. In a guide about one hero, a point that could be either is tagged with the hero: an untagged card claims it holds for every hero. Official Chinese names from `kb/heroes.csv` (column `cname`), also where the coach uses a nickname and the source makes the hero certain |
| `vs_heroes` | Only when the advice is about playing against that hero |
| `phases` | `opening` (the first minutes, up to the first tyrant), `laning`, `mid`, `late`. 前期 is `opening` and `laning`, 中期 `mid`, 后期 `late`. Leave out when the coach ties it to no phase |
| `situation` | When this applies |
| `advice` | What to do |
| `rationale` | Why, as the coach gave it; `""` if he gave none |
| `exceptions` | When not to, if the coach said so. A caveat of another kind (a cost, a risk) goes into `advice` |
| `macro_actions` | Ids from `kb/taxonomy.yaml`, with a place where it is clear: `rotate`, `gank(farm_lane)` |
| `priority` | 1 = the heart of the source, what the coach stresses or repeats; 3 = an ordinary point; 5 = an aside. A guide lists its priority 1 points at the top (速记), so 1 is for the few things the coach himself puts first |
| `evidence` | One to three places where the coach says it (below) |

A card about what to buy or which runes to carry says 出装 or 铭文 in its
`title` or its `situation` ("刘备打澜的出装：反甲"): the coach files a hero's
cards by their words, and an item's name alone tells it nothing.

`situation`, `advice`, `rationale` and `title` are written in the language of the
video, in plain words, keeping the coach's own terms (线权, 掉点, 提速) and his
numbers exactly. `confidence`, `patch`, `status`, `trigger` and `related` are left
out; they are filled in when cards are merged.

## Evidence

```yaml
evidence:
  - video_id: teach_1416e89f
    t_start_s: 172.1      # start of the first line quoted
    t_end_s: 187.8        # start of the line after the last one quoted
    quote: 首先我们抓边的时候要确保有绝对线权，第二就是观察敌方压线深不深
    game_time_s: 94       # see below
```

- `t_end_s`: the start of the line after the last one quoted. When a pause
  follows (a blank line in the script), three seconds after the start of the
  last quoted line instead, so that the span does not run through the silence.
- An article (`art_...`) has sentence numbers where a video has seconds:
  `t_start_s` is the number of the first sentence quoted and `t_end_s` the
  number after the last one quoted (sentences 12 to 14: `12` and `15`; one
  past the last sentence of the text is fine). The quote is the sentences as
  written, one after the other with their own punctuation. `game_time_s` only
  when the text names a game time.
- `game_time_s`: when the coach names a game time (四分钟 → 240), that time.
  When the advice is about the moment of the game on screen and the script
  shows the clock there, that clock. Otherwise leave it out: the clock on
  screen while the coach talks about something else says nothing.

- The quote is the coach's words as the transcript has them, lines joined with
  "，". Lines may be left out from the start or the end of a passage, not words
  from the middle of a line. A character the reader plainly got wrong may be put
  right (a look-alike: 井且 → 并且, 天招 → 大招); a stray character, digit or
  piece of an overlay at the start or the end of a line may be dropped; nothing
  else is changed. A slip that is the creator's own, a word that only sounds
  like the right one, stays as it is in the quote; `advice` uses the right
  word.
- A whole line too garbled to quote is not skipped inside a quote. End the
  quote before it, and if the lines after it are needed, give them as a second
  evidence entry.
- When the coach makes the same point again later in the video, add the place
  to the card as further evidence. When the later passage adds something, it is
  a new card.
- The span is the passage the quote comes from, at most two minutes. Quote the
  sentences that carry the advice, not the whole chapter.
- A reader of the card must be able to see from the quote alone that the coach
  said what `advice` says. If the quote does not show it, the card claims too
  much.

## Where cards live

```
kb/cards/<role>/<source_id>.yaml     role: mid, jungle, farm, clash, all_roles
                                     source_id: teach_1416e89f, art_0c9d2e41; card ids drop the prefix (1416e89f-01)

video: teach_1416e89f  # the source id, also for an article (video: art_0c9d2e41)
title: ...
author: ...
demo_hero: 妲己        # optional: the hero played in the game on screen; leave out when the video shows several, and for an article
cards:
  - id: 1416e89f-01
    ...
```

The folder is the role the video is about. A card in it that is for another
role says so in its own `roles`.

`kb/cards/` stays out of the public repository (`.gitignore`): a card file holds
a large part of a creator's script word for word.

## From cards to a playbook

```
uv run hok playbook mid --titles     # every card in one line
uv run hok playbook mid              # kb/playbook/mid.outline.txt + cards -> kb/playbook/mid.md
```

The outline (`kb/playbook/<name>.outline.txt`; the form is described at the
top of `src/hok/knowledge/playbook.py`) orders the cards into chapters. One
line is one point; several ids on a line are cards from different places that
make the same point, and the guide then says how many sources made it. Put
cards on one line only when they all say the same thing, not when they are
about the same subject: a reader takes "同一观点" at its word. The outline adds no
advice of its own. A card that is in no chapter and not under 不收录 (with a
reason) fails the build, so nothing drops out unseen.

## The check

```
uv run hok cards <video_id>      # this video's cards
uv run hok cards                 # all of them
```

It fails a card whose quote is not in the cited video inside the cited span
(a character put right is allowed, not more than one in ten), a card with no
evidence, an unknown hero name or macro action, a repeated id. A file is
finished when the check reports no problems.
