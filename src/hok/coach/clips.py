"""The voices the model on this machine speaks in: a recording goes in, a reference clip comes out.

    data/voice/<name>.wav    3 to 15 seconds of one person talking: one channel, 24 kHz, 16 bit
    data/voice/<name>.txt    the words said in it (the voice is closer with them)
    data/voice/<name>.json   where it came from, and what the person adding it said of whose voice it is

Nothing is trained. The model (`tools/qwen_voice.py`) speaks each sentence in the voice
of the clip it is handed, so making a voice is cutting a good clip: a stretch of talk
between two pauses, at an even loudness. The page at /voice does it with a file the
user loads (`hok.web.server`).

Whose voice a recording holds cannot be told from the file. The person adding one says
it is their own, or one whose owner agreed (`mine`); without that nothing is kept, and
what they said is written beside the clip. `CLAUDE.md`: the user's own voice or a made
one, never a clip of someone else.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

from .voice import VOICES

RATE = 24000  # what the model hears a clip at
CLIPS = (".wav", ".mp3", ".m4a", ".flac")  # what `tools/qwen_voice.py` takes for a clip
MIN_S, MAX_S = 3.0, 15.0  # a clip's length: upstream clones from 3 s, and the model's own notes ask for no more than 15
WANT_S = (6.0, 12.0)  # the stretch picked out of a longer recording
LONGEST_S = 1800.0  # of a recording, no more than this is listened to
FRAME_S = 0.02
PAUSE_S = 0.25  # quiet this long is a pause, a place to cut
QUIET_DB = 30.0  # a frame this far under the recording's own loud frames is quiet
FLOOR_DB = -55.0  # and so is one under this, however quiet the recording
PAD_S = 0.1  # kept on each side of the talk, inside the pauses
LEVEL_DB, PEAK_DB = -20.0, -1.0  # the loudness a clip is brought to (RMS of its talk), and the most a sample may reach
NAME = re.compile(r"\w[\w \-]{0,38}\w|\w")  # a file's name and a menu's entry: letters of any script, digits, spaces and hyphens inside
REMOVED = ".removed"  # where a removed voice's files go: out of the menu, not off the disk
MINE = "先确认：这是你自己的声音，或者声音的主人同意你这样用"


class Refused(ValueError):
    """A recording that is not made a voice. The message is for the page."""


def clean(name: str) -> str:
    name = " ".join(str(name).split())
    if not NAME.fullmatch(name):
        raise Refused("名字用文字、数字、空格和连字符，最多 40 个字")
    return name


def heard(source: Path) -> np.ndarray:
    """A recording as one channel at `RATE`, each sample between -1 and 1. ffmpeg reads whatever format it is."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-t", str(LONGEST_S), "-i", str(source), "-vn", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"]
    done = subprocess.run(cmd, capture_output=True, check=False)
    sound = np.frombuffer(done.stdout, dtype="<f4")
    if done.returncode != 0 or not len(sound):
        raise Refused("读不出这个文件里的声音：换成 wav、m4a 或 mp3 再试")
    return sound


def pauses(sound: np.ndarray) -> list[tuple[float, float]]:
    """The quiet stretches of a recording, in seconds: quiet by the recording's own loudness, so a soft one has its pauses too."""
    n = int(FRAME_S * RATE)
    frames = sound[: len(sound) // n * n].reshape(-1, n)
    if not len(frames):
        return []
    db = 20 * np.log10(np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1)) + 1e-9)
    quiet = db < max(float(np.percentile(db, 95)) - QUIET_DB, FLOOR_DB)
    out, start = [], None
    for i, q in enumerate([*quiet, False]):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if (i - start) * FRAME_S >= PAUSE_S:
                out.append((round(start * FRAME_S, 2), round(i * FRAME_S, 2)))
            start = None
    return out


def choose(total_s: float, quiet: list[tuple[float, float]]) -> tuple[float, float, bool]:
    """The stretch to keep, and whether it is all the talk there is. A short recording is kept from its first word to its last; out of a long one, the first run of talk of a clip's length that begins and ends on a pause."""
    talk, at = [], 0.0
    for s, e in [*quiet, (total_s, total_s)]:
        if s - at > FRAME_S:
            talk.append((at, s))
        at = e
    if not talk:
        raise Refused("这段录音里没有听到说话")
    first, last = talk[0][0], talk[-1][1]

    def padded(s: float, e: float) -> tuple[float, float]:
        return max(0.0, s - PAD_S), min(total_s, e + PAD_S)

    if last - first <= MAX_S:
        if last - first < MIN_S:
            raise Refused(f"说话的部分只有 {last - first:.1f} 秒：至少要 {MIN_S:.0f} 秒")
        return (*padded(first, last), True)
    for i, (s, _) in enumerate(talk):
        end = None
        for _, e in talk[i:]:
            if e - s > WANT_S[1]:
                break
            end = e
        if end is not None and end - s >= WANT_S[0]:
            return (*padded(s, end), False)
    return (max(0.0, first - PAD_S), first + 10.0, False)  # talk without a pause in it: ten seconds from its start, the cut where it falls


def level(piece: np.ndarray) -> np.ndarray:
    """A clip at the loudness every clip is kept at, so one voice is not louder than another."""
    piece = piece.astype(np.float64) - float(piece.mean())
    n = int(FRAME_S * RATE)
    frames = piece[: len(piece) // n * n].reshape(-1, n)
    rms = np.sqrt((frames**2).mean(axis=1)) if len(frames) else np.zeros(1)
    talk = float(np.sqrt((rms[rms >= rms.max() * 10 ** (-QUIET_DB / 20)] ** 2).mean())) if rms.max() > 0 else 0.0
    peak = float(np.abs(piece).max())
    if talk <= 0 or peak <= 0:
        return piece.astype(np.float32)
    gain = min(10 ** (LEVEL_DB / 20) / talk, 10 ** (PEAK_DB / 20) / peak)
    return (piece * gain).astype(np.float32)


def _files(folder: Path, name: str) -> list[Path]:
    return [p for p in (folder / f"{name}{ext}" for ext in (*CLIPS, ".txt", ".json")) if p.is_file()]


def about(folder: Path, clip: Path) -> dict:
    note = {}
    try:
        note = json.loads(clip.with_suffix(".json").read_text())
    except (OSError, ValueError):
        pass
    seconds = None
    if clip.suffix.lower() == ".wav":
        try:
            with wave.open(str(clip), "rb") as w:
                seconds = round(w.getnframes() / w.getframerate(), 2)
        except (OSError, wave.Error, EOFError):
            pass
    words = clip.with_suffix(".txt")
    return {
        "name": clip.stem,
        "seconds": seconds,
        "words": " ".join(words.read_text().split()) if words.is_file() else "",
        "added": note.get("added"),
        "source": note.get("source"),
        "from_s": note.get("from_s"),
        "to_s": note.get("to_s"),
        "confirmed": bool(note.get("mine")),  # said at the page to be the adder's own voice or an agreed one; a clip put in the folder by hand has no such word
    }


def listing(folder: Path | None = None) -> list[dict]:
    """The voices of the folder, as the model's program finds them: every clip, by its name."""
    folder = folder or VOICES
    found = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in CLIPS and not p.name.startswith(".")) if folder.is_dir() else []
    return [about(folder, p) for p in found]


def clip(name: str, folder: Path | None = None) -> Path | None:
    """A voice's clip by its name, and nothing else of the disk: the name comes from a page."""
    folder = folder or VOICES
    return next((folder / f"{v['name']}{ext}" for v in listing(folder) if v["name"] == name for ext in CLIPS if (folder / f"{v['name']}{ext}").is_file()), None)


def add(source: Path, name: str, *, mine: bool, words: str = "", start: float | None = None, end: float | None = None, origin: str = "", folder: Path | None = None) -> dict:
    """Makes a voice of a recording. `start` and `end` (seconds) name the stretch to keep; without them it is found (`choose`).

    The words are kept only when they can be the clip's own: when the stretch was named, or when all the talk of the recording was kept.
    """
    folder = folder or VOICES
    if not mine:
        raise Refused(MINE)
    name = clean(name)
    if _files(folder, name):
        raise Refused(f"已经有一个叫「{name}」的声音：换个名字，或者先把原来的删掉")
    sound = heard(source)
    total = len(sound) / RATE
    if start is not None or end is not None:
        s, e, whole = float(start or 0.0), float(total if end is None else end), False
        if not (0 <= s < e <= total + 0.05) or not (MIN_S <= e - s <= MAX_S):
            raise Refused(f"选的这一段要在录音之内（共 {total:.1f} 秒），长 {MIN_S:.0f} 到 {MAX_S:.0f} 秒")
        named = True
    else:
        s, e, whole = choose(total, pauses(sound))
        named = False
    piece = level(sound[int(s * RATE) : int(e * RATE)])
    words = " ".join(str(words).split()) if named or whole else ""
    folder.mkdir(parents=True, exist_ok=True)
    half = folder / f".{name}.part"
    with wave.open(str(half), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(piece, -1.0, 1.0) * 32767).astype("<i2").tobytes())
    half.replace(folder / f"{name}.wav")
    if words:
        (folder / f"{name}.txt").write_text(words, encoding="utf-8")
    note = {"added": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": origin, "from_s": round(s, 2), "to_s": round(e, 2), "recording_s": round(total, 2), "mine": True, "said": MINE.split("：", 1)[1]}
    (folder / f"{name}.json").write_text(json.dumps(note, ensure_ascii=False, indent=1), encoding="utf-8")
    return about(folder, folder / f"{name}.wav") | {"whole": whole, "recording_s": round(total, 2)}


def set_words(name: str, words: str, folder: Path | None = None) -> dict:
    folder = folder or VOICES
    found = clip(name, folder)
    if found is None:
        raise Refused("没有这个声音")
    words = " ".join(str(words).split())
    if words:
        found.with_suffix(".txt").write_text(words, encoding="utf-8")
    else:
        found.with_suffix(".txt").unlink(missing_ok=True)
    return about(folder, found)


def remove(name: str, folder: Path | None = None) -> list[str]:
    """Takes a voice out of the menu. Its files are moved aside (`.removed/`), not deleted: a recording may be the only copy."""
    folder = folder or VOICES
    if clip(name, folder) is None:
        raise Refused("没有这个声音")
    aside = folder / REMOVED
    aside.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    moved = []
    for p in _files(folder, name):
        p.replace(aside / f"{stamp} {p.name}")
        moved.append(p.name)
    return moved
