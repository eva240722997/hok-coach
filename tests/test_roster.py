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
