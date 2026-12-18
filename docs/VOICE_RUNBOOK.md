# Runbook: a voice for the coach

For an agent (or a person) asked to "train", set up or change the voice the coach
speaks in. Run from the repo's root. Every command here was run on 2026-12-17 on the
Mac this project lives on (Apple M5 Max), except the steps marked **not run**.

## 0. Read first

**There is nothing to train.** The model (Qwen3-TTS 1.7B Base, in MLX form) has no
voice of its own and learns none: each time it speaks, it is handed a reference clip
(5 to 15 seconds of one person talking) and the exact words said in that clip, and it
speaks the new sentence in that voice. "Training a voice" here means preparing one
good clip and its words. It takes minutes and no GPU job. Real fine-tuning exists
upstream and is not set up here (section 7).

**Whose voice.** The clip is one of these, and nothing else:

1. the user's own voice, recorded by the user (section 2);
2. a designed voice: made by a model from a description in words, so it is nobody's
   (section 3);
3. a voice whose owner has agreed to this use, where the user can show that. Ask.

Not a clip of someone else. Nothing cut from a video, stream, game, podcast or
audiobook of a voice actor, caster, streamer, coach, singer or public figure,
whatever the purpose and however private the use. A voice identifies a person the way
a face does, and for a voice actor it is their work. Everything the downloader
fetched (`~/workspace/media-dl/downloads/`) and everything under `data/videos/` is
somebody else's voice. If that is the clip you are handed: do not cut it, convert it
or write out its words for this; tell the user plainly, and offer section 2 or 3.
`CLAUDE.md` says the same ("the user's own voice or a made one, never a clip of
someone else"), and so does `README.md`.

**Also:**

- Clips stay on this machine. `data/voice/` is git-ignored and the repo is public:
  look at `git status` before any commit.
- No clip goes to a cloud voice service (ElevenLabs' cloning or any other).
- A model download is gigabytes: ask the user first, naming the model, where it comes
  from and its size.
- Leave the machine as you found it: stop the model when you are done unless the user
  is using the coach (`uv run hok voice stop`).

## 1. What is where

| | |
|---|---|
| The voice program | `tools/qwen_voice.py`: its own dependencies (`mlx-audio==0.6.10`), run by `uv run hok voice` or the page's 本地语音 button. Listens on `127.0.0.1:8793` only. |
| The voices | `data/voice/<name>.wav` with `data/voice/<name>.txt` (the clip's words). `.mp3 .m4a .flac` are read too. The folder is looked at on every request: a new pair is a voice at once, no restart. |
| The model | `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16`, 4.5 GB, already in `~/.cache/huggingface/hub/`. |
| The coach's page | `http://localhost:8791` (Home Toolbox card `hok-coach`): 语音 on/off, 声音 chooses the voice. 声音管理 (`/voice`) makes a voice from a recording the user loads. |
| On another Mac | Section 9. With `HOK_VOICE_URL` set on the coach, the model runs there; the voices are still the clips in `data/voice/` here. |
| The voice there now | `临时-Mac婷婷`: a stand-in made with macOS `say`. Keep it until the user has chosen its replacement; removing it is the user's call. |

## 2. Path A: the user's own voice

**1. The user records.** You cannot do this part. Voice Memos, or QuickTime Player →
New Audio Recording; 15 to 30 seconds in a quiet room, the microphone a hand's width
away; in the tone the coach should have (brisk and clear, as if calling a play to a
teammate), because the result copies the clip's pace and mood; a clear pause before
and after the sentence that will be kept. Something to read, though any words do as
long as the `.txt` matches them:

> 打野在下半区露头了，中路可以压线，注意河道视野，三十秒后小龙刷新。

**2. Find the pauses**, to cut on them and not through a word:

```sh
ffmpeg -hide_banner -nostats -i RECORDING -af silencedetect=noise=-35dB:d=0.25 -f null - 2>&1 \
  | grep -o "silence_[a-z]*: [0-9.]*"
```

On the test recording this printed, among others, `silence_end: 2.299` and
`silence_start: 9.798`: the sentence runs from 2.30 s to 9.80 s. Start 0.1 s before
the first and end 0.1 s after the second. (Cutting by guess kept two extra words at
the end of the first try, words the `.txt` did not have.)

**3. Cut and convert** to one channel, 24 kHz, 16 bit, at an even loudness:

```sh
ffmpeg -hide_banner -loglevel error -y -ss 2.2 -to 9.9 -i RECORDING \
  -ac 1 -ar 24000 -af "highpass=f=60,loudnorm=I=-18:TP=-2" -c:a pcm_s16le data/voice/NAME.wav
```

The program resamples whatever it is given; this keeps the clips alike. `NAME` is
what the menu will show.

**4. Write the words**: exactly what is said in the cut clip, punctuation included,
nothing more.

```sh
printf '%s' "打野在下半区露头了，中路可以压线，注意河道视野，三十秒后小龙刷新。" > data/voice/NAME.txt
```

The model takes the clip as the start of its own speech and the `.txt` as what was
said in it, so words that differ tend to come out as stray or missing syllables (not
measured here). Without a `.txt` the clip still works, less well: only the colour of
the voice is taken.

**5. Check the clip:**

```sh
ffprobe -v error -show_entries format=duration:stream=codec_name,sample_rate,channels -of compact=p=0:nk=0 data/voice/NAME.wav
ffmpeg -hide_banner -nostats -i data/voice/NAME.wav -af volumedetect -f null - 2>&1 | grep -E "mean_volume|max_volume"
```

Wanted: `pcm_s16le`, `24000`, `1` channel, 5 to 15 s, mean volume near −18 dB and a
maximum below 0 dB (the test clip: 9.0 s, −18.1 dB, −2.6 dB). `afplay
data/voice/NAME.wav` plays it on the Mac's speakers.

## 3. Path B: a designed voice (**not run**: its model is not on this machine)

Qwen's VoiceDesign model speaks in a voice it makes up from a description. Upstream's
README has this very use ("Voice Design then Clone"): make a short clip with
VoiceDesign, then use it as the Base model's reference.

- **The download, to ask the user about first:**
  `mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16` from Hugging Face, 14 files,
  4.21 GB (the `-8bit` form: 2.87 GB).
- **Make a few candidates**, the same sentence in differently described voices. The
  command-line program was started in this environment (`--help`); the generation
  itself was not run, so read the first run's output with care:

```sh
uv run --no-project --python 3.12 --with mlx-audio==0.6.10 --exclude-newer 2026-12-10T00:00:00Z \
  python -m mlx_audio.tts.generate \
  --model mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16 --lang_code chinese \
  --instruct "成熟男声，三十多岁，音色低沉有磁性，吐字清晰，语气沉稳果断，语速偏快" \
  --text "打野在下半区露头了，中路可以压线，注意河道视野，三十秒后小龙刷新。" \
  --output_path /tmp/voice-design --file_prefix calm-male
```

- **Describe qualities, not a person:** age, pitch, pace, tone, the setting ("像职业
  教练在耳机里指挥"). A description that names or points at a real person is cloning
  by another road and falls under section 0.
- **The user picks by ear.** Then the chosen file is a recording like any other:
  section 2 from step 3 (no cut needed if it is 5 to 15 s), and its `.txt` is the
  `--text` it was made from, which is exact by construction.
- Afterwards the VoiceDesign model can be removed from Hugging Face's cache to give
  the disk back. The user's call.

## 4. Try the voice

```sh
uv run hok voice status                              # off, or ready with its voices
(nohup uv run hok voice > /tmp/hok-voice.log 2>&1 &) # start; ready in about 6 s
curl -s http://127.0.0.1:8793/voices                 # {"ready": true, ..., "voices": [{"id": "NAME", ...}]}

curl -s -D /tmp/say.headers -o /tmp/say.wav -H 'Content-Type: application/json' \
  -d '{"text": "对面打野在上路露头了，你去反蓝，十秒后回中路清线。", "voice": "NAME"}' \
  http://127.0.0.1:8793/say
grep -i "^x-" /tmp/say.headers                       # X-First-Seconds, X-Seconds, X-Audio-Seconds
afplay /tmp/say.wav

uv run hok voice stop                                # prints "stopped"; port 8793 is free again
```

The program answers only this machine's own programs: a request with an `Origin`
header, or a POST that is not `application/json`, gets 403. That is meant.

What the test run gave, for a sentence of 23 characters in two voices: first sound
after 0.21 to 0.25 s, the whole sentence back in 1.7 to 1.8 s, 5.7 to 6.2 s of sound
at 24 kHz. `ps` showed the program at 1.2 GB after two sentences.

**You cannot hear it; the user judges.** What you can check: the answer is 200 and
`audio/wav`, its length is plausible (about a quarter of a second a character at this
pace), it is not silent. Give the user several sentences in the coach's own manner to
listen to, with digits, hero names and a Latin word among them:

> 对面打野在上路露头了，你去反蓝，十秒后回中路清线。
> 4 分钟之前塔有保护，别点塔，清完兵去打小野。
> 澜没有大招，诸葛亮在下路，这波可以打。
> 红 buff 还有 15 秒刷新，先回城补状态。

They listen for: wrong or missing words, the first syllable of a sentence, pace, a
pitch that drifts, room echo or noise carried over from the clip.

## 5. When it does not sound right

In this order; the first is worth more than the rest together.

1. **Another clip.** The result copies the clip: its pace, mood, room and
   microphone. Cut a different 8 to 12 seconds, cleaner and more even, or record
   again in the tone wanted. Too slow or too flat is fixed in the recording; the
   program has no speed or pitch setting.
2. **The words.** `NAME.txt` against the clip, syllable by syllable. A filler word at
   the start, a cut-off last word.
3. **The cut.** On a pause at both ends (section 2, step 2), and no second speaker,
   music or keyboard under it.
4. **The language.** The program is started for Chinese (`--lang chinese`); a clip
   or sentences in another language want `--lang auto` or that language.

## 6. Use it in the coach

On the page (`http://localhost:8791`): 本地语音 · 启动 if the model is off, tick 语音,
and choose `NAME` in 声音 under "本机". The page remembers the choice in that
browser. Nothing in the code names a voice, so there is nothing to commit.

## 7. Fine-tuning (not set up, not run, not advised)

Upstream (`QwenLM/Qwen3-TTS`, folder `finetuning/`) can fine-tune a Base model on one
speaker: a JSONL of `audio`, `text` and one shared `ref_audio`, `prepare_data.py`,
then `sft_12hz.py`. Its examples load the model on `cuda:0` with FlashAttention 2; it
says nothing of Apple Silicon or MLX and names no amount of audio. What it writes is
a PyTorch checkpoint, which this project's MLX program does not read as it is. So it
means an NVIDIA machine and a conversion nobody here has tried, for a gain over a
good clip that has not been shown. If it is ever done, section 0 holds for every
recording that goes in.

## 8. What to tell the user afterwards

- Which path, and whose voice: their recording, or the description the voice was
  made from.
- The clip's name and length, and that its words were checked against it.
- What was tried: the sentences, the timings from the headers.
- What was not: how it sounds. Only they can say.
- What was downloaded or removed, and whether the model was left running.

## 9. The model on another Mac of the house

For when this Mac's memory and GPU are wanted for the readers. Nothing about the
voices changes: they stay in `data/voice/` here, and each sentence goes with its clip.

1. The other Mac: Apple Silicon, Remote Login on (System Settings, General, Sharing),
   and a user logged in at it. That user allows this Mac's key, typing their own
   password in their own terminal: `ssh-copy-id user@name.local`. **Never take, type
   or keep that password yourself**, also when it is offered in chat: say so and ask
   for the key. Nothing below needs sudo.
2. `tools/voice_host.sh user@name.local` from this project. It copies the program,
   uv and the model (4.2 GB, from this Mac's Hugging Face cache, a few minutes over
   Wi-Fi) into `~/hok-voice` there, lets that Mac fetch Python 3.12 and the program's
   packages from PyPI (about 1 GB, the only download), installs the LaunchAgent
   `com.hok-coach.voice` and prints the service's answer. Run again after a change to
   `tools/qwen_voice.py`. `VOICE_CLIP=<name>` also copies one clip, so that the model
   is tried once as it loads: the stand-in, or the user's own voice.
3. Start the coach with `HOK_VOICE_URL=http://name.local:8793` (on the Home Toolbox
   card: in its start command, then restart that card, not the hub). The button reads
   `name 语音：没开 · 启动`; `uv run hok voice status | start | stop` do the same from
   a terminal.
4. Try it as in section 4, with the same URL in `HOK_VOICE_URL`. Expect the speed of
   that Mac: an M4 mini makes speech about as fast as it is said (timed in Low
   Power Mode; `pmset -g` there shows `lowpowermode`), which is too slow to be heard
   when the coach is asked every 5 s: each sentence is dropped for the next call.

| | |
|---|---|
| It does not answer | That user must be logged in at the Mac (a LaunchAgent runs in their session; after a restart it waits for the login). `ssh user@name.local tail hok-voice/service.log`. |
| Back to this Mac's own model | Take `HOK_VOICE_URL` out and restart the coach. |
| Take it off the other Mac | `tools/voice_host.sh user@name.local remove` (the model too; uv's cache of Python and packages stays). |
| Who can use it | Any device on the home network can make it speak or stop. No web page can, and no address outside the home network is answered. |
