import json
import shutil
import wave

import numpy as np
import pytest

from hok.coach import clips as C

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg reads the recordings")


def recording(path, parts, rate=16000, loud=0.3):
    """A stand-in for a recording: stretches of sound (a wavering tone) and of quiet, in seconds, two channels at a rate that is not the clip's."""
    pieces = []
    for kind, seconds in parts:
        t = np.arange(int(seconds * rate)) / rate
        pieces.append(loud * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t)) if kind == "talk" else np.zeros(len(t)))
    one = (np.concatenate(pieces) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.repeat(one, 2).tobytes())
    return path


SENTENCE = [("quiet", 1.0), ("talk", 4.0), ("quiet", 0.5), ("talk", 4.0), ("quiet", 1.0)]


def read(path):
    with wave.open(str(path), "rb") as w:
        return w.getnchannels(), w.getframerate(), w.getsampwidth(), np.frombuffer(w.readframes(w.getnframes()), dtype="<i2") / 32767


def test_a_short_recording_is_kept_from_its_first_word_to_its_last():
    assert C.choose(10.0, [(0.0, 1.0), (9.0, 10.0)]) == (0.9, 9.1, True)
    assert C.choose(8.0, []) == (0.0, 8.0, True)  # talk from end to end
    with pytest.raises(C.Refused, match="至少"):
        C.choose(10.0, [(0.0, 4.0), (6.0, 10.0)])  # two seconds of talk
    with pytest.raises(C.Refused, match="没有听到"):
        C.choose(10.0, [(0.0, 10.0)])


def test_out_of_a_long_recording_comes_the_first_stretch_of_a_clips_length_between_two_pauses():
    quiet = [(0.0, 2.0), (5.0, 5.5), (9.0, 9.4), (14.0, 15.0), (30.0, 31.0)]  # talk: 2-5, 5.5-9, 9.4-14, 15-30, 31-60
    start, end, whole = C.choose(60.0, quiet)
    assert (round(start, 2), round(end, 2), whole) == (1.9, 14.1, False)  # three runs of talk, twelve seconds, and not into the fifteen that follow
    assert C.choose(60.0, [(0.0, 1.0), (20.0, 21.0), (40.0, 41.0)])[:2] == (0.9, 11.0)  # no pause to end on: ten seconds from the first word


def test_the_pauses_are_found_by_the_recordings_own_loudness():
    def sound(loud):
        t = np.arange(int(4 * C.RATE)) / C.RATE
        talk = loud * np.sin(2 * np.pi * 180 * t)
        return np.concatenate([np.zeros(C.RATE), talk, np.zeros(C.RATE // 2), talk, np.zeros(C.RATE)]).astype(np.float32)

    for loud in (0.3, 0.01):  # a recording made too softly has its pauses too
        assert C.pauses(sound(loud)) == [(0.0, 1.0), (5.0, 5.5), (9.5, 10.5)]


@needs_ffmpeg
def test_a_recording_becomes_a_clip_with_its_words_and_who_said_whose_voice_it_is(tmp_path):
    rec, folder = recording(tmp_path / "rec.wav", SENTENCE), tmp_path / "voice"
    with pytest.raises(C.Refused, match="自己的声音"):
        C.add(rec, "我的声音", mine=False, folder=folder)
    assert not folder.exists()  # nothing is kept of a recording nobody answered for
    made = C.add(rec, " 我的声音 ", mine=True, words="打野在下半区  露头了。", origin="rec.wav", folder=folder)
    assert (made["name"], made["words"], made["whole"], made["confirmed"], made["source"]) == ("我的声音", "打野在下半区 露头了。", True, True, "rec.wav")
    assert (made["from_s"], made["to_s"], made["seconds"], made["recording_s"]) == (0.9, 9.6, 8.7, 10.5)
    channels, rate, width, sound = read(folder / "我的声音.wav")
    assert (channels, rate, width) == (1, C.RATE, 2)
    assert abs(len(sound) / rate - 8.7) < 0.01 and 0.1 < np.abs(sound).max() <= 10 ** (C.PEAK_DB / 20) + 0.001
    note = json.loads((folder / "我的声音.json").read_text())
    assert note["mine"] is True and note["said"] == "这是你自己的声音，或者声音的主人同意你这样用"
    assert sorted(p.name for p in folder.iterdir()) == ["我的声音.json", "我的声音.txt", "我的声音.wav"]  # and no half-written file
    with pytest.raises(C.Refused, match="已经有"):
        C.add(rec, "我的声音", mine=True, folder=folder)
    for bad in ("", "../x", "a/b", ".hidden", "x" * 41, "a.wav"):
        with pytest.raises(C.Refused, match="名字"):
            C.add(rec, bad, mine=True, folder=folder)
    text = tmp_path / "notes.txt"
    text.write_text("not a recording")
    with pytest.raises(C.Refused, match="读不出"):
        C.add(text, "别的", mine=True, folder=folder)


@needs_ffmpeg
def test_every_clip_is_as_loud_as_another_and_a_long_recordings_words_are_not_taken_for_the_clips(tmp_path):
    folder = tmp_path / "voice"
    soft = C.add(recording(tmp_path / "soft.wav", SENTENCE, loud=0.01), "soft", mine=True, folder=folder)
    loud = C.add(recording(tmp_path / "loud.wav", SENTENCE, loud=0.9), "loud", mine=True, folder=folder)
    peaks = [float(np.abs(read(folder / f"{v['name']}.wav")[3]).max()) for v in (soft, loud)]
    assert abs(peaks[0] - peaks[1]) < 0.01 and 0.1 < peaks[0] < 0.5
    long = recording(tmp_path / "long.wav", [("quiet", 2.0), ("talk", 3.0), ("quiet", 0.5), ("talk", 3.5), ("quiet", 0.4), ("talk", 4.6), ("quiet", 1.0), ("talk", 15.0), ("quiet", 1.0)])
    made = C.add(long, "long", mine=True, words="the whole recording's words", folder=folder)
    assert (made["from_s"], made["to_s"], made["whole"], made["words"]) == (1.9, 14.1, False, "") and not (folder / "long.txt").exists()
    named = C.add(long, "named", mine=True, words="这一段的原话", start=2.0, end=8.0, folder=folder)
    assert (named["seconds"], named["words"]) == (6.0, "这一段的原话")
    for start, end in ((0.0, 20.0), (5.0, 6.0), (30.0, 40.0)):  # too long, too short, past the end
        with pytest.raises(C.Refused, match="选的这一段"):
            C.add(long, "another", mine=True, start=start, end=end, folder=folder)


@needs_ffmpeg
def test_a_voice_is_listed_its_words_changed_and_it_is_moved_aside_not_deleted(tmp_path):
    folder = tmp_path / "voice"
    C.add(recording(tmp_path / "rec.wav", SENTENCE), "甲", mine=True, folder=folder)
    shutil.copy(folder / "甲.wav", folder / "by-hand.wav")  # a clip put in the folder without the page
    (folder / "service.log").write_text("not a voice")
    assert [(v["name"], v["confirmed"], v["words"]) for v in C.listing(folder)] == [("by-hand", False, ""), ("甲", True, "")]
    assert C.clip("甲", folder) == folder / "甲.wav" and C.clip("../甲", folder) is None and C.clip("service", folder) is None
    assert C.set_words("甲", " 说了  这句。", folder)["words"] == "说了 这句。" and (folder / "甲.txt").read_text() == "说了 这句。"
    assert C.set_words("甲", "", folder)["words"] == "" and not (folder / "甲.txt").exists()
    assert sorted(C.remove("甲", folder)) == ["甲.json", "甲.wav"]
    assert [v["name"] for v in C.listing(folder)] == ["by-hand"] and len(list((folder / C.REMOVED).iterdir())) == 2
    with pytest.raises(C.Refused):
        C.remove("甲", folder)
