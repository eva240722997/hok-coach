"""The scoreboard is found in a text sweep by its two columns of hero names."""

from collections import Counter

from hok.hud.roster import boards, seats

NAMES = {n: n for n in ["弈星", "狂铁", "苍", "张飞", "大乔", "马超", "敖隐", "杨戬", "少司缘", "裴擒虎", "暃"]}


def row(name: str, x: float, y: float) -> list:
    return [name, 1.0, x, y, 30.0 * len(name), 32.0]


def test_two_columns_of_names_are_a_scoreboard():
    left, right = ["少司缘", "裴擒虎", "狂铁", "苍", "弈星"], ["马超", "敖隐", "杨戬", "张飞", "罪"]  # 罪 is what 暃 is read as
    texts = [row(n, 335, 220 + 132 * i) for i, n in enumerate(left)] + [row(n, 1147, 220 + 132 * i) for i, n in enumerate(right)]
    texts += [["巅峰召唤师4", 1.0, 463, 220, 162, 34], ["0/0/0", 1.0, 698, 222, 170, 30]]
    (b,) = boards([{"t": 29.0, "texts": texts}], NAMES)
    assert [a["hero"] for a in b["left"]] == left and [a["hero"] for a in b["right"]] == right[:4] + ["暃"]


def test_hero_names_in_a_chat_line_or_a_kill_banner_are_not_a_scoreboard():
    scattered = [row(n, 300 + 140 * i, 400 + 7 * i) for i, n in enumerate(["马超", "敖隐", "杨戬", "张飞", "大乔", "狂铁", "苍", "弈星"])]
    one_column = [row(n, 335, 220 + 60 * i) for i, n in enumerate(["马超", "敖隐", "杨戬", "张飞", "大乔", "狂铁", "苍", "弈星"])]
    assert boards([{"t": 1.0, "texts": scattered}, {"t": 2.0, "texts": one_column}], NAMES) == []


def test_a_hero_with_several_kits_is_read_by_its_family_name():
    from hok.hud.roster import expand, hero_names

    assert hero_names()["元流之子"] == "元流之子"
    kits = expand(["弈星", "元流之子"])
    assert kits[0] == "弈星" and len(kits) > 2 and all(k.startswith("元流之子(") for k in kits[1:])


def test_a_rarely_read_name_takes_the_empty_fifth_seat_only():
    # thirty frames: four names read in nearly all of them, a one-character name in four, a stray name once
    here = Counter({"狂铁": 30, "苍": 29, "张飞": 30, "大乔": 28, "暃": 4, "马超": 1})
    assert seats(here, Counter(), 30) == ["狂铁", "张飞", "苍", "大乔", "暃"]
    # with five names read well there is no seat left for it
    full = here | Counter({"敖隐": 27})
    assert "暃" not in seats(full, Counter(), 30) and len(seats(full, Counter(), 30)) == 5
    # a name read more often in the other column belongs there
    assert "暃" not in seats(here, Counter({"暃": 9}), 30)


def text(s: str, up: float):
    """A line of a card as the recogniser gives it for the enlarged crop: `up` card widths above the loading percentage (800, with cards 300 apart)."""
    from hok.ocr import Text

    return Text(s, 1.0, 30, int((800 - up * 300 - (800 - 165)) * 3) - 15, 40 * len(s), 30)


def card(monkeypatch, english_first: list, chinese_first: list):
    import numpy as np

    from hok.hud import roster as R
    from hok.ocr import Text

    asked = []

    def read(img, languages=("en-US",), accurate=True):
        asked.append(languages)
        return english_first if languages[0] == "en-US" else chinese_first

    monkeypatch.setattr(R.ocr, "read", read)
    return R.read_card(np.zeros((1200, 1920, 3), np.uint8), Text("63%", 1.0, 980, 785, 40, 30), 300.0, R.hero_names()), asked


def test_the_hero_of_a_card_is_the_line_at_its_place_not_the_skin_s_name_or_the_player_s(monkeypatch):
    # the cards of the player's game of 2026-12-17, a Chinese client: read with English first they are noise
    c, asked = card(monkeypatch, [text("1219M", 0.31), text("some_one$", 0.17)], [text("曹操", 0.42), text("法提赫", 0.31), text("some_one$", 0.17)])
    assert (c.hero, c.hero_as_read, c.player) == ("法提赫", "法提赫", "some_one$") and len(asked) == 2  # the skin is named after another hero
    c, _ = card(monkeypatch, [text("C21K DO D1", 0.43), text("0E2", 0.32), text(":Allainx2", 0.18)], [text("过化咖啡", 0.43), text("妲己", 0.32), text("Allainx2", 0.18)])
    assert c.hero == "妲己"  # and not 亚连 (Allain), which the player's handle is close to (handles here are made up)
    c, _ = card(monkeypatch, [text("EXCLUSIVE", 0.53), text("Qwerty", 0.16)], [text("李小龙", 0.43), text("Qwerty", 0.16)])
    assert c.hero is None and c.lines == ["EXCLUSIVE", "Qwerty"]  # no line where the hero's name is printed: nobody
    # an English card is read at the first try
    c, asked = card(monkeypatch, [text("Heavenblade", 0.42), text("Allain", 0.32), text("player1234567", 0.18)], [])
    assert (c.hero, c.player, asked) == ("亚连", "player1234567", [("en-US", "zh-Hans")])


def test_each_seat_goes_to_the_hero_most_frames_of_the_loading_screen_gave_it():
    from hok.hud.roster import Card, Roster, voted

    def look(t: float, second: str | None, me: int = 0) -> Roster:
        ally = [Card(h, h, "p", is_self=i == me) for i, h in enumerate(["妲己", second, "赵云", "朵莉亚", "鲁班七号"])]
        return Roster(t, ally, [Card(h, h, "p") for h in ["法提赫", "裴擒虎", "安琪拉", "鬼谷子", "后羿"]])

    r = voted([look(150, "吕布"), look(152, "吕布"), look(154, "吕布", me=1), look(156, None)])  # 昌布 in the last frame, and the plate misjudged once
    assert [c.hero for c in r.ally] == ["妲己", "吕布", "赵云", "朵莉亚", "鲁班七号"] and r.me == "妲己" and r.video_t == 156
    assert voted([]) is None
    part = Roster(10, [Card("妲己", "妲己", "p")], [Card(None, None, None)])
    assert voted([part]) is part  # no frame with all ten cards: the best there is


def test_a_class_trained_under_an_english_name_answers_to_the_chinese_one_found_since():
    from hok.minimap.identify import named_since

    assert named_since({"cname": "Fatih", "en_name": "Fatih"}) == "法提赫"
    assert named_since({"cname": "曹操", "en_name": ""}) == "曹操" and named_since({"cname": "Devara", "en_name": "Devara"}) == "Devara"
