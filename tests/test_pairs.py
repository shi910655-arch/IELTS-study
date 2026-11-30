"""Offline phrase pairs: only phrases whose translation is found word for word in the line's translation get
Chinese; the import never fails over them; the API's chunks replace them."""
import pytest

from ielts_study import local_mt, pairs, translate
from ielts_study.annotate import nlp


def spans(text):
    return [(text[s:e], content) for s, e, content in pairs.phrases(nlp()(text))]


def test_lines_split_into_phrases_like_the_api():
    assert spans("My hometown is the Iranian capital, Tehran.") == [
        ("My hometown", True), ("is", False), ("the Iranian capital", True), ("Tehran", True)]
    got = dict(spans("I think kids have a bright future."))
    assert got["I think"] is True and got["a bright future"] is True
    assert "they're" in [p for p, _ in spans("When I teach them math, they're so young.")]  # contractions stay whole


def test_only_exact_single_matches_are_kept():
    zh = "我的家乡是伊朗的首都德黑兰。"
    found = [(0, 11, "My hometown", "我的家乡"),
             (15, 34, "the Iranian capital", "伊朗的首都。"),   # a full stop is not part of the phrase
             (36, 42, "Tehran", "德"),                         # one character: could match by chance
             (12, 14, "is", "是这样的")]                        # not in the line's translation
    assert [(p["s"], p["zh"]) for p in pairs.match(zh, found)] == [(0, "我的家乡"), (15, "伊朗的首都")]


@pytest.mark.parametrize("raw", ["这样的安排/设置", "下午好。我叫罗斯，您能告诉我您的全名吗？", "人们"])
def test_unsure_translations_are_dropped(raw):
    zh = "下午好，我叫罗斯，人们说人们会来，这样的安排/设置。"  # "人们" twice: which one is it?
    assert pairs.match(zh, [(0, 5, "Good afternoon", raw)]) == []


def test_two_phrases_never_share_characters():
    zh = "他们就会蓬勃发展，创造出更多的价值，收入也会增加"
    got = pairs.match(zh, [(0, 8, "creating", "创造"), (9, 19, "more value", "创造出更多的价值")])
    assert [p["zh"] for p in got] == ["创造出更多的价值"]  # the longer English phrase keeps them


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


def test_an_offline_import_gets_the_sure_pairs(enhanced):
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
