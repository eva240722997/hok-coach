from hok import ocr
from hok.knowledge import subtitles as S


def T(s, x, y, w=600, h=60, conf=1.0):
    return ocr.Text(s, conf, x, y, w, h)


def test_alike_takes_a_cut_or_slightly_misread_line_as_the_same():
    assert S.alike("我们形成以多打少的局面", "我们形成以多打少的局")
    assert S.alike("支援游走 也总是慢一拍", "支援游走也总是慢一拍")
    assert not S.alike("一旦敌方掉点", "我们形成以多打少的局面")


def test_cues_join_repeats_and_time_a_line_to_half_a_step():
    step = 0.25
    readings = [(10.0 + i * step, "清线快支援快有线权", 1.0) for i in range(6)] + [(11.5 + i * step, "这就是中路的职责", 1.0) for i in range(4)]
    cues = S.cues_from(readings, step)
    assert [c["text"] for c in cues] == ["清线快支援快有线权", "这就是中路的职责"]
    assert cues[0]["t0"] == 10.0 - step / 2 and cues[0]["t1"] == 11.25 + step / 2
    assert cues[0]["t1"] == cues[1]["t0"]


def test_a_single_unsure_glimpse_is_not_a_cue():
    assert S.cues_from([(3.0, "回城恢复", 0.3)], 0.25) == []


def test_settle_drops_an_end_character_the_readings_disagree_on():
    seen = ["控野区压经济逼团战前", "控野区压经济逼团战面", "控野区压经济逼团战面", "控野区压经济逼团战丽", "控野区压经济逼团战碗", "控野区压经济逼团战碗"]
    assert S.settle(seen, [0.5] * len(seen)) == "控野区压经济逼团战"


def test_settle_keeps_a_line_whose_readings_differ_only_in_punctuation():
    seen = ["都能立刻提升一个档次…", "都能立刻提升一个档次", "都能立刻提升一个档次。", "都能立刻提升一个档次…"]
    assert S.plain(S.settle(seen, [1.0] * 4)) == "都能立刻提升一个档次"


def test_settle_keeps_the_most_seen_reading_when_two_characters_vary():
    seen = ["很多时候一波人数差", "很多时候一波人数美", "很多时候一波人敌差", "很多时候一波人数差", "很多时候一波人教关"]
    assert S.settle(seen, [1.0] * 5) == "很多时候一波人数差"


def test_bands_are_where_changing_centred_lines_sit_and_small_rows_are_left_out():
    W, H = 1920, 1080
    samples = []
    for i in range(40):
        line = T(f"第{i}句教学字幕内容在这里", 660, 900, 600, 64)
        names = T("牛魔 桑启 少司缘", 700, 680, 520, 30)  # a row of hero names, half the size
        mark = T("王者提升班", 1500, 1000, 300, 40)  # a channel name that never changes
        samples.append((i * 2.0, [line, names, mark]))
    bands = S.find_bands(samples, W, H)
    assert len(bands) == 1
    top, bottom, letter_h = bands[0]
    assert top < 900 and bottom > 964 and letter_h == 64


def test_fixed_labels_are_text_seen_in_most_frames():
    frames = [[T("回城", 900, 20, 80, 30), T(f"第{i}句话", 700, 60)] for i in range(60)]
    assert S.fixed_labels(frames) == {"回城"}


def test_small_writing_in_the_band_is_not_part_of_the_line():
    texts = [T("那我在等技能", 700, 60, 500, 70), T("恢复", 1210, 70, 60, 30)]
    assert S._line(texts, 1920, letter_h=70)[0] == "那我在等技能"
