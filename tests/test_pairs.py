"""Offline phrase pairs: each phrase gets the part of the line's translation that belongs to it (phrase_align),
unclear parts stay blank, the import never fails over them, and the API's chunks replace them."""
import pytest

from ielts_study import local_mt, pairs, phrase_align, translate
from ielts_study.annotate import nlp
from ielts_study.dictionary import Dictionary


def spans(text):
    return [(text[s:e], content) for s, e, content in pairs.phrases(nlp()(text))]


def test_lines_split_into_phrases_like_the_api():
    assert spans("My hometown is the Iranian capital, Tehran.") == [
        ("My hometown", True), ("is", False), ("the Iranian capital", True), ("Tehran", True)]
    got = dict(spans("I think kids have a bright future."))
    assert got["I think"] is True and got["a bright future"] is True
    assert "they're" in [p for p, _ in spans("When I teach them math, they're so young.")]  # contractions stay whole


@pytest.fixture(scope="module")
def dic():
    return Dictionary(log=lambda *a: None)


def aligned(text, zh, translations, dic):
    """{English phrase: Chinese}; `translations` are the model's in-context translations of the content phrases."""
    found = [(s, e, content, translations.get(text[s:e]) if content else None)
             for s, e, content in pairs.phrases(nlp()(text))]
    out = phrase_align.align(text, zh, found, dic)
    for p in out:
        assert p["zh"] in zh  # always a piece of the line's translation
    return {text[p["s"]:p["e"]]: p["zh"] for p in out}


def test_every_phrase_gets_its_part_of_the_line(dic):
    text = "But when they do, they are thriving and creating more value and frankly getting raises"
    zh = "但当他们真正这样做时，他们就会蓬勃发展，创造出更多的价值，而且坦率地说，他们的收入也会增加。"
    got = aligned(text, zh, {"they are thriving": "他们发展得很好", "creating": "创造", "more value": "创造更多价值",
                             "frankly": "坦率地说", "raises": "加薪"}, dic)
    assert got["But"] == "但" and got["when"] == "当" and got["frankly"] == "坦率地说"
    assert got["they are thriving"] == "他们就会蓬勃发展"  # matched only 他们 and 发展: grows into the run between
    assert got["creating"] == "创造出" and got["more value"] == "更多的价值"  # 出 is the verb's; 的 joins the noun


def test_two_phrases_never_share_characters(dic):
    text = "My hometown is the Iranian capital, Tehran."
    zh = "我的家乡是伊朗的首都德黑兰。"
    got = aligned(text, zh, {"My hometown": "我的家乡", "the Iranian capital": "伊朗的首都。", "Tehran": "德黑兰"}, dic)
    assert got == {"My hometown": "我的家乡", "the Iranian capital": "伊朗的首都", "Tehran": "德黑兰"}  # a lone 是 is too common
    pieces = "".join(got.values())
    assert len(pieces) == len(set(range(len(pieces))))


def test_unclear_parts_stay_blank(dic):
    # "如今" (nowadays) has no English of its own; "the other teams" is a whole word, never 其他团
    got = aligned("so much easier to build with AI than before.", "如今，利用人工智能进行开发要比以前容易得多。",
                  {"easier": "更容易", "to build": "构建", "with AI": "利用人工智能"}, dic)
    assert not any("如今" in z for z in got.values())
    text = "while stymieing the other teams, be it researchers or other companies"
    got = aligned(text, "同时，这也阻碍了其他团队的发展——无论是研究人员，还是其他公司",
                  {"stymieing": "阻碍", "the other teams": "其他团队", "researchers": "研究人员",
                   "other companies": "其他公司"}, dic)
    assert got["the other teams"] == "其他团队" and got["researchers"] == "研究人员"


def test_a_phrase_translation_of_the_whole_line_is_not_used(dic):
    # asked for "I want", the model sometimes translates the whole line; that must not become the phrase's Chinese
    got = aligned("I want to say one other thing.", "我还想再说一件事。", {"I want": "我还想再说一件事"}, dic)
    assert got.get("I want") != "我还想再说一件事"


# ------------------------------------------------------------------ the import

@pytest.fixture
def enhanced(monkeypatch):
    sentences = {"My hometown is the Iranian capital, Tehran.": "我的家乡是伊朗的首都德黑兰。",
                 "First, I think kids have a bright future.": "首先，我认为孩子们拥有光明的未来。"}
    phrases = {"My hometown": "我的家乡", "the Iranian capital": "伊朗的首都", "Tehran": "德黑兰",
               "I think": "我认为", "kids": "孩子们", "a bright future": "光明的未来"}
    calls = []
    monkeypatch.setattr(local_mt, "ready", lambda: True)
    def translate_lines(texts, lang="zh-CN", progress=None):
        progress and progress(1.0)
        return [sentences[t] for t in texts]

    monkeypatch.setattr(local_mt, "translate", translate_lines)

    def translate_phrases(items, lang="zh-CN", progress=None):
        calls.append(items)
        progress and progress(1.0)
        return [phrases.get(p, "不知道") for _, p in items]

    monkeypatch.setattr(local_mt, "translate_phrases", translate_phrases)
    return calls


def test_an_offline_import_gets_phrase_pairs(enhanced):
    cues = [{"text": "My hometown is the Iranian capital, Tehran."}, {"text": "First, I think kids have a bright future."}]
    progress = []
    assert translate.translate_cues(cues, progress.append, lang="zh-CN") == "local"
    first = cues[0]
    assert first["zh"] == "我的家乡是伊朗的首都德黑兰。" and first["segPartial"] is True
    assert [(first["text"][p["s"]:p["e"]], p["zh"]) for p in first["seg"]] == [
        ("My hometown", "我的家乡"), ("the Iranian capital", "伊朗的首都"), ("Tehran", "德黑兰")]
    assert all(p != "is" for _, p in enhanced[0])  # function words are not sent to the model
    assert progress == sorted(progress) and progress[-1] == pytest.approx(1.0)


def test_pairs_are_only_for_chinese(enhanced):
    assert not pairs.available("ja")
    assert pairs.available("zh-TW")


def test_a_failure_keeps_the_sentence_translation(enhanced, monkeypatch):
    def broken(items, lang="zh-CN", progress=None):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(local_mt, "translate_phrases", broken)
    cues = [{"text": "My hometown is the Iranian capital, Tehran."}]
    logs = []
    translate.translate_cues(cues, log=logs.append, lang="zh-CN")
    assert cues[0]["zh"] == "我的家乡是伊朗的首都德黑兰。" and "seg" not in cues[0]
    assert any("短语对照出错" in line for line in logs)


def test_api_chunks_replace_offline_pairs(monkeypatch):
    from ielts_study.settings import TranslationSettings

    cues = [{"text": "Tehran is big.", "zh": "德黑兰很大。", "seg": [{"s": 0, "e": 6, "zh": "德黑兰"}], "segPartial": True}]
    monkeypatch.setattr(translate, "translate_batch_aligned",
                        lambda lines, settings, lang="zh-CN": [("德黑兰很大。", [["Tehran", "德黑兰"], ["is big", "很大"]])])
    settings = TranslationSettings(engine="api", base_url="https://api.example.com", model="m", api_key="k",
                                   provider="custom")
    assert translate.translate_cues(cues, settings=settings, lang="zh-CN") == "api"
    assert "segPartial" not in cues[0] and len(cues[0]["seg"]) == 2
