import pytest

from hok.knowledge import cards as C
from hok.schema.knowledge import Card, Evidence

CUES = [
    {"t0": 10.0, "t1": 12.0, "text": "首先我们抓边的时候"},
    {"t0": 12.0, "t1": 13.5, "text": "要确保有绝对线权"},
    {"t0": 13.5, "t1": 15.5, "text": "第二就是观察敌方压线深不深"},
    {"t0": 30.0, "t1": 32.0, "text": "那我们就帮打野提速"},
]


def test_spoken_is_what_was_said_inside_the_span():
    assert C.spoken(CUES, 11.9, 13.6) == "首先我们抓边的时候要确保有绝对线权第二就是观察敌方压线深不深"
    assert C.spoken(CUES, 16.0, 29.0) == ""


def test_a_quote_is_found_word_for_word_whatever_its_punctuation():
    said = C.spoken(CUES, 9.0, 16.0)
    assert C.found("首先我们抓边的时候，要确保有绝对线权", said) == 1.0


def test_a_misread_character_put_right_still_counts_and_other_words_do_not():
    said = C.spoken(CUES, 9.0, 16.0)
    assert C.ALIKE <= C.found("首先我们抓边的时候，要确保有绝对线权，第二就是观察敌方压线深不琛", said) < 1.0
    assert C.found("中路要多去边路支援才能赢下比赛拿到胜利", said) < C.ALIKE
    assert C.found("要确保有绝对线权", C.spoken(CUES, 29.0, 33.0)) < C.ALIKE  # said, but not there


def test_a_character_put_right_at_the_end_of_a_quote_is_not_stretched_into_the_next_line():
    said = "所以数到五秒我们就得走然后五秒之后再回来清线"
    assert C.found("所以数到五秒我们就得走，然后五秒之后再回来清秒", said[:11] + said[11:]) >= C.ALIKE
    assert C.found("所以数到五称我们就得走", said) >= C.ALIKE  # 秒 misread inside, and 秒 again further on


def card(**kw) -> Card:
    base = dict(id="x-01", title="抓边的条件", kind="rule", roles=["mid"], situation="有线权", advice="确保绝对线权再去", rationale="")
    return Card.model_validate({**base, **kw})


@pytest.fixture
def one_video(monkeypatch):
    monkeypatch.setattr(C, "cues", lambda video_id: CUES if video_id == "teach_x" else None)
    monkeypatch.setattr(C, "known", lambda: ({"妲己"}, {"gank", "rotate"}))


def test_check_passes_a_card_whose_quote_is_in_the_span(one_video):
    ok = card(evidence=[Evidence(video_id="teach_x", t_start_s=10.0, t_end_s=13.5, quote="首先我们抓边的时候 要确保有绝对线权")], macro_actions=["gank(farm_lane)"], heroes=["妲己"])
    problems, tally = C.check([ok])
    assert problems == [] and tally["word_for_word"] == 1


def test_check_names_what_is_wrong(one_video):
    cards = [
        card(id="x-01"),  # no evidence
        card(id="x-01", evidence=[Evidence(video_id="teach_x", t_start_s=29.0, t_end_s=33.0, quote="要确保有绝对线权")]),  # id again, quote elsewhere
        card(id="x-03", heroes=["妲已"], macro_actions=["fly"], evidence=[Evidence(video_id="teach_y", t_start_s=1.0, t_end_s=2.0, quote="要确保有绝对线权")]),
    ]
    problems, _ = C.check(cards)
    text = "\n".join(problems)
    for expected in ("no evidence", "used twice", "quote not found", "unknown hero", "unknown macro action", "no transcript"):
        assert expected in text
