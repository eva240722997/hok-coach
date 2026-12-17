"""Link handling of the downloader. Nothing here goes to the network."""

from hok.fetch import tidy


def test_bilibili_page_in_any_language_becomes_the_plain_address():
    plain = "https://www.bilibili.com/video/BV1S7BiYDEuC/"
    assert tidy("https://www.bilibili.com/zh-Hans/video/BV1S7BiYDEuC/") == plain
    assert tidy("https://www.bilibili.com/zh-Hant/video/BV1S7BiYDEuC") == plain
    assert tidy("https://m.bilibili.com/video/BV1S7BiYDEuC?spm_id_from=333.1007&vd_source=abc") == plain
    assert tidy(" https://www.bilibili.com/video/BV1S7BiYDEuC/ ") == plain


def test_bilibili_part_number_is_kept_and_nothing_else():
    assert tidy("https://www.bilibili.com/zh-Hans/video/BV1S7BiYDEuC/?spm=1&p=3&t=20") == "https://www.bilibili.com/video/BV1S7BiYDEuC/?p=3"


def test_other_links_are_left_alone():
    for url in (
        "https://www.youtube.com/watch?v=EeYQtAfxW8k&t=2s",
        "https://b23.tv/abc123",
        "https://www.bilibili.com/bangumi/play/ep1234",
    ):
        assert tidy(url) == url
