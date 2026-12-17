from datetime import datetime

from hok import library
from hok.knowledge import cards as C
from hok.knowledge import playbook as P
from hok.knowledge import text as T
from hok.schema.knowledge import Card, Evidence
from hok.schema.video import Source, VideoKind, VideoMeta

ARTICLE = """中路的核心是线权。有线权才能先动！没有线权怎么办？
那就跟着打野走，帮他提速；不要一个人去抓边。

Clear the wave first. Then look at the minimap before you move. Version 3.5 changed nothing here."""


def test_a_text_becomes_numbered_sentences_with_their_paragraph():
    cues = T.sentences(ARTICLE)
    assert [c["text"] for c in cues[:5]] == ["中路的核心是线权。", "有线权才能先动！", "没有线权怎么办？", "那就跟着打野走，帮他提速；", "不要一个人去抓边。"]
    assert [c["text"] for c in cues[5:]] == ["Clear the wave first.", "Then look at the minimap before you move.", "Version 3.5 changed nothing here."]
    assert [(c["t0"], c["t1"]) for c in cues[:2]] == [(1, 2), (2, 3)]
    assert [c["para"] for c in cues] == [0, 0, 0, 1, 1, 2, 2, 2]


def test_a_closing_quote_stays_with_its_sentence():
    assert [c["text"] for c in T.sentences("他说：“先清线。”然后再走。")] == ["他说：“先清线。”", "然后再走。"]


def test_the_words_of_a_page_are_its_article_without_menus_and_scripts():
    body = "<p>" + "中路的核心是线权，有线权才能先动。" * 15 + "</p><p>第二段<br>换行</p>"
    title, words = T.words_of(f"<html><head><title> 中路攻略 </title><style>p{{}}</style></head><body><nav>首页 登录</nav><article><h1>中路攻略</h1>{body}</article><script>var a=1</script><footer>版权</footer></body></html>")
    assert title == "中路攻略"
    lines = words.split("\n")
    assert lines[0] == "中路攻略" and lines[-2:] == ["第二段", "换行"]
    assert "登录" not in words and "var a" not in words and "版权" not in words


def test_a_page_without_an_article_element_gives_its_body():
    _, words = T.words_of("<html><body><div>第一段话在这里</div><div>第二段话在这里</div></body></html>")
    assert words == "第一段话在这里\n第二段话在这里"


VTT_PLAIN = """WEBVTT
Kind: captions
Language: zh

00:00:00.300 --> 00:00:04.059
女孩子打王者的时候

00:00:04.100 --> 00:00:05.740
要玩就玩米莱狄
五秒公式法

00:00:05.900 --> 00:00:06.900
 
"""

VTT_ROLLING = """WEBVTT

00:00:00.160 --> 00:00:02.389 align:start position:0%
 
hello<00:00:00.480><c> everyone</c><00:00:00.960><c> welcome</c>

00:00:02.389 --> 00:00:02.399 align:start position:0%
hello everyone welcome
 

00:00:02.399 --> 00:00:04.630 align:start position:0%
hello everyone welcome
back<00:00:02.720><c> to</c><00:00:02.960><c> the</c><00:00:03.120><c> channel</c>

00:00:04.630 --> 00:00:04.640 align:start position:0%
back to the channel
 
"""


def test_a_caption_file_gives_a_cue_a_caption():
    assert T.vtt(VTT_PLAIN) == [{"t0": 0.3, "t1": 4.06, "text": "女孩子打王者的时候"}, {"t0": 4.1, "t1": 5.74, "text": "要玩就玩米莱狄 五秒公式法"}]


def test_automatic_captions_that_repeat_the_line_before_give_each_line_once():
    assert T.vtt(VTT_ROLLING) == [{"t0": 0.16, "t1": 2.39, "text": "hello everyone welcome"}, {"t0": 2.4, "t1": 4.63, "text": "back to the channel"}]


def card(video: str, t0: float, t1: float, quote: str) -> Card:
    ev = [Evidence(video_id=video, t_start_s=t0, t_end_s=t1, quote=quote)]
    return Card(id="x-01", title="没线权跟打野", kind="rule", roles=["mid"], situation="没有线权", advice="跟着打野走，帮他提速", rationale="", evidence=ev)


def test_an_article_is_registered_once_and_its_cards_cite_sentences(tmp_path, monkeypatch):
    monkeypatch.setattr(library, "VIDEOS", tmp_path)
    meta, created = T.add(ARTICLE, title="中路攻略", author="某教练", url="https://example.com/mid", role="mid")
    assert created and meta.kind is VideoKind.ARTICLE and meta.id.startswith("art_") and meta.probe is None
    assert T.add(ARTICLE + "\n", title="again")[1] is False  # the same words: the same source
    assert (tmp_path / meta.id / "source.txt").read_text() == ARTICLE
    script = C.script(meta.id).split("\n")
    assert script[0] == "    1  中路的核心是线权。" and script[3] == "" and script[4].startswith("    4  那就跟着打野走")
    assert C.check([card(meta.id, 4, 6, "那就跟着打野走，帮他提速；不要一个人去抓边。")])[0] == []
    problems, _ = C.check([card(meta.id, 6, 8, "那就跟着打野走，帮他提速；不要一个人去抓边。")])  # the words are not in sentences 6 to 7, nor two either side
    assert not problems  # two sentences of slack still reach it
    problems, _ = C.check([card(meta.id, 8, 9, "那就跟着打野走，帮他提速；不要一个人去抓边。")])
    assert len(problems) == 1 and "between sentence 8 and sentence 9" in problems[0]
    ev = Evidence(video_id=meta.id, t_start_s=4, t_end_s=6, quote="那就跟着打野走")
    assert P.link(ev) == "https://example.com/mid"
    assert P._source(ev) == "[某教练 第 4 句](https://example.com/mid)"


def test_a_point_made_by_a_video_and_an_article_counts_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(library, "VIDEOS", tmp_path)
    monkeypatch.setattr(P, "BOOKS", tmp_path)
    art, _ = T.add(ARTICLE, title="中路攻略", author="某教练")
    a = card(art.id, 4, 6, "那就跟着打野走，帮他提速").model_copy(update={"id": "a-01"})
    b = card("teach_x", 10, 12, "没线权就跟打野").model_copy(update={"id": "b-01"})
    (tmp_path / "t.outline.txt").write_text("title: 测试\nsources: mid\n## 一\na-01 b-01\n")
    monkeypatch.setattr(P, "pool", lambda sources: ({"a-01": a, "b-01": b}, []))
    text, problems, n = P.render("t")
    assert problems == [] and n["videos"] == 2
    assert "- 2 个来源都讲到这一点" in text and "来自 1 个教学视频和 1 篇文章" in text
    assert "- 某教练《中路攻略》\n" in text  # no link, and no blank left where it would be


def video(tmp_path, vid: str) -> None:
    (tmp_path / vid).mkdir()
    library.save(VideoMeta(id=vid, kind=VideoKind.TEACHING, title="t", source=Source(type="file", uri="x.mp4"), added_at=datetime(2026, 12, 16)))


def test_captions_become_the_transcript_only_where_there_is_none(tmp_path, monkeypatch):
    monkeypatch.setattr(library, "VIDEOS", tmp_path)
    video(tmp_path, "teach_aaaa0001")
    assert "no caption file" in T.captions("teach_aaaa0001")["problem"]
    (tmp_path / "teach_aaaa0001" / "subs.en.vtt").write_text("WEBVTT\n\n00:00:00.300 --> 00:00:04.059\n \n")  # a file with no words
    (tmp_path / "teach_aaaa0001" / "subs.zh.vtt").write_text(VTT_PLAIN)
    assert "no caption file in 'en'" in T.captions("teach_aaaa0001", lang="en")["problem"]
    out = T.captions("teach_aaaa0001")
    assert out["from"] == "captions:zh" and len(out["cues"]) == 2
    assert C.script("teach_aaaa0001").split("\n")[0].endswith("女孩子打王者的时候")
    assert "has a transcript already (from captions:zh)" in T.captions("teach_aaaa0001")["problem"]
    assert len(T.captions("teach_aaaa0001", redo=True)["cues"]) == 2
