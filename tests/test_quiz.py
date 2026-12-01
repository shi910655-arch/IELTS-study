"""Reading questions: the built-in bank matches its passages, answers are marked like the exam, attempts are kept,
wrong answers reach the mistakes notebook, and questions written by the API are checked against the text."""
import json

import pytest

from ielts_study import graded, quiz, reading
from ielts_study.reading import split_sentences


@pytest.fixture
def articles(tmp_path, monkeypatch):
    monkeypatch.setattr(reading, "ARTICLES_DIR", tmp_path)
    return tmp_path


def save(articles_dir, **data):
    data.setdefault("id", reading.new_id())
    data.setdefault("title", "A passage")
    reading.save_article(data)
    return data


PASSAGE = ("Bees carry pollen from flower to flower. Without them many crops would fail.\n"
           "Farmers in Spain lost half their hives last winter. Pesticides are one cause.\n"
           "People can help by planting wild flowers. Even a window box makes a difference.")


def cues():
    return split_sentences(PASSAGE)


# ------------------------------------------------------------------ the built-in bank

@pytest.mark.parametrize("passage", graded.passages(), ids=lambda p: p["id"])
def test_every_built_in_passage_has_questions_that_match_it(passage):
    groups = quiz._bank()[passage["id"]]
    c = split_sentences(passage["text"])
    total = sum(len(g["items"]) for g in groups)
    assert total >= 9
    assert quiz.clean(groups, c) == groups  # every quote is in the passage, every answer is in range
    for g in groups:
        for item in g["items"]:
            if item.get("e"):
                assert quiz.find_sentence(c, item["e"]) is not None, item["e"]
        if g["type"] == "headings":
            assert sorted(i["p"] for i in g["items"]) == list(range(len(quiz.paragraphs(c))))
            assert len(g["headings"]) > len(g["items"])  # more headings than paragraphs, as in the exam
    if passage["level"].startswith("ielts"):
        answers = {item["a"] for g in groups if g["type"] == "tfng" for item in g["items"]}
        assert answers == set(quiz.TFNG)


# ------------------------------------------------------------------ marking

def built_in(articles_dir):
    p = next(x for x in graded.passages() if x["id"] == "ielts55-bicycle")
    return save(articles_dir, graded=p["id"], level=p["level"], cues=split_sentences(p["text"]))


def test_answers_are_marked_like_the_exam(articles):
    data = built_in(articles)
    numbered = list(quiz._numbered(quiz.groups_for(data)))
    answers = {}
    for n, g, item in numbered:
        if g["type"] == "tfng":
            answers[str(n)] = item["a"].lower()  # case does not matter
        elif g["type"] == "completion":
            answers[str(n)] = item["a"][-1].upper() + "."  # nor capitals and a full stop
        else:
            answers[str(n)] = str(item["a"])
    result = quiz.mark(data, answers)
    assert result["right"] == result["total"] == len(numbered)
    assert result["band"] == 9.0
    assert all(r.get("s") is not None for r in result["results"])  # each answer points at its sentence


def test_wrong_blank_and_over_the_limit_answers(articles):
    data = built_in(articles)
    numbered = {g["type"]: (n, item) for n, g, item in quiz._numbered(quiz.groups_for(data))}
    n_tf, _ = numbered["tfng"]
    n_gap, gap = numbered["completion"]
    result = quiz.mark(data, {str(n_tf): "MAYBE", str(n_gap): f"the {gap['a'][0]} wheel"})
    by_n = {r["n"]: r for r in result["results"]}
    assert not by_n[n_tf]["right"] and not by_n[n_gap]["right"]  # ONE WORD ONLY: three words are wrong
    assert result["right"] == 0 and result["band"] is not None and result["band"] < 4


def test_tfng_answers_need_the_exact_choice():
    group, item = {"type": "tfng"}, {"a": "NOT GIVEN"}
    assert quiz._right(group, item, "not given")
    assert not quiz._right(group, item, "FALSE")


def test_cet_passages_get_no_band(articles):
    p = next(x for x in graded.passages() if x["level"] == "cet4")
    data = save(articles, graded=p["id"], level="cet4", cues=split_sentences(p["text"]))
    assert quiz.mark(data, {})["band"] is None


def test_the_public_questions_hold_no_answers(articles):
    data = built_in(articles)
    shown = json.dumps(quiz.overview(data)["groups"])
    assert '"a"' not in shown and '"e"' not in shown


# ------------------------------------------------------------------ attempts and the mistakes notebook

def test_wrong_answers_wait_in_the_notebook_until_answered_right(articles):
    data = built_in(articles)
    first = quiz.save_attempt(data["id"], quiz.mark(data, {}))
    wrong = quiz.mistakes()
    assert len(wrong) == first["total"] and all(m["articleId"] == data["id"] for m in wrong)
    assert any(m["sentence"] for m in wrong)
    perfect = {str(n): (item["a"] if g["type"] == "tfng" else item["a"][0] if g["type"] == "completion" else str(item["a"]))
               for n, g, item in quiz._numbered(quiz.groups_for(data))}
    again = quiz.save_attempt(data["id"], quiz.mark(data, perfect))
    assert again["best"] == again["total"] and quiz.mistakes() == []
    assert quiz.summary(data) == {"right": again["total"], "total": again["total"]}
    assert quiz.overview(data)["attempt"]["right"] == again["total"]


def test_a_passage_not_yet_opened_shows_its_question_count():
    assert quiz.summary({"graded": "ielts65-habits"}) == {"total": 15}
    assert quiz.summary({"id": "a000000000000", "questionCount": 0}) is None


# ------------------------------------------------------------------ questions written by the API

def test_invented_quotes_and_bad_items_are_dropped():
    c = cues()
    groups = [
        {"type": "tfng", "items": [
            {"q": "Bees carry pollen.", "a": "TRUE", "e": "Bees carry pollen from flower to flower."},
            {"q": "Bees can talk.", "a": "TRUE", "e": "Bees are able to talk to each other."},   # not in the text
            {"q": "Spain banned pesticides.", "a": "PROBABLY", "e": "Pesticides are one cause."}]},  # no such answer
        {"type": "matching", "items": [
            {"q": "a loss of hives", "a": 1, "e": "lost half their hives last winter"},
            {"q": "a loss of hives", "a": 0, "e": "lost half their hives last winter"}]},  # wrong paragraph
        {"type": "completion", "limit": 2, "items": [
            {"q": "Even a window ____ helps.", "a": ["box"], "e": "Even a window box makes a difference."},
            {"q": "People can plant ____.", "a": ["roses"], "e": "People can help by planting wild flowers."}]},
        {"type": "choice", "items": [
            {"q": "What fails without bees?", "options": ["Crops", "Cars", "Rain"], "a": 0, "e": "many crops would fail"}]},
        {"type": "essay", "items": [{"q": "Discuss.", "e": "Bees carry pollen"}]},
    ]
    kept = quiz.clean(groups, c)
    assert [g["type"] for g in kept] == ["tfng", "matching", "completion"]
    assert [len(g["items"]) for g in kept] == [1, 1, 1]


def test_api_questions_are_saved_with_the_article(articles, monkeypatch):
    from ielts_study import translate

    text = "\n".join([PASSAGE] * 4)
    data = save(articles, cues=split_sentences(text))
    reply = [{"type": "tfng", "items": [
        {"q": "Bees carry pollen.", "a": "TRUE", "e": "Bees carry pollen from flower to flower."},
        {"q": "Bees prefer roses.", "a": "NOT GIVEN", "e": "People can help by planting wild flowers."},
        {"q": "No crops need bees.", "a": "FALSE", "e": "Without them many crops would fail."}]},
        {"type": "choice", "items": [
            {"q": "Where were hives lost?", "options": ["Spain", "Italy", "France", "Peru"], "a": 0,
             "e": "Farmers in Spain lost half their hives last winter."},
            {"q": "What makes a difference?", "options": ["A car", "A window box", "Rain", "Wind"], "a": 1,
             "e": "Even a window box makes a difference."},
            {"q": "One cause?", "options": ["Wind", "Rain", "Pesticides", "Snow"], "a": 2, "e": "Pesticides are one cause."}]}]
    seen = {}

    def chat(source, settings, instructions, **options):
        seen["source"] = source
        return json.dumps(reply)

    monkeypatch.setattr(translate, "chat", chat)
    quiz.generate(data, settings=None)
    stored = reading.load_article(data["id"])
    assert sum(len(g["items"]) for g in stored["questions"]) == 6
    assert seen["source"].startswith("A. Bees carry pollen")  # paragraphs are labelled for matching questions
    assert quiz.summary(reading.list_articles()[0]) == {"total": 6}


def test_too_few_usable_questions_is_an_error(articles, monkeypatch):
    from ielts_study import translate

    data = save(articles, cues=split_sentences("\n".join([PASSAGE] * 4)))
    monkeypatch.setattr(translate, "chat", lambda *a, **k: json.dumps([{"type": "tfng", "items": []}]))
    with pytest.raises(translate.TranslationError):
        quiz.generate(data, settings=None)
    assert "questions" not in reading.load_article(data["id"])


def test_a_short_article_gets_no_questions(articles):
    data = save(articles, cues=cues())
    with pytest.raises(ValueError):
        quiz.generate(data, settings=None)


# ------------------------------------------------------------------ the pages' requests

def test_quiz_requests(articles, monkeypatch, tmp_path):
    import threading
    from http.server import ThreadingHTTPServer
    from types import SimpleNamespace
    from urllib.request import Request, urlopen

    from ielts_study import plan, server

    monkeypatch.setattr(plan, "ACTIVITY_PATH", tmp_path / "activity.json")
    monkeypatch.setattr(server, "api_ready", lambda: False)
    data = built_in(articles)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(SimpleNamespace(dic=None, pipeline=None)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_port}"

    def call(path, body=None):
        req = Request(base + path, data=json.dumps(body).encode() if body is not None else None,
                      headers={"Origin": base, "Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read())
        except Exception as error:  # noqa: BLE001 - HTTPError carries the reply
            return error.code, json.loads(error.read())

    try:
        status, shown = call(f"/api/reading/{data['id']}/quiz")
        assert status == 200 and shown["builtIn"] and shown["attempt"] is None and shown["groups"]
        status, marked = call(f"/api/reading/{data['id']}/quiz", {"answers": {"1": "FALSE"}})
        assert status == 200 and marked["right"] == 1
        status, wrong = call("/api/reading/mistakes")
        assert status == 200 and len(wrong) == marked["total"] - 1
        status, listed = call("/api/reading")
        assert listed[0]["quiz"] == {"right": 1, "total": marked["total"]}
        status, _ = call(f"/api/reading/{data['id']}/questions", {})
        assert status == 400  # built-in passages already have questions
        assert json.loads((tmp_path / "activity.json").read_text())
    finally:
        httpd.shutdown()


def test_an_api_written_cet_passage_gets_no_ielts_band(articles):
    data = save(articles, level="cet6", ai=True, cues=split_sentences("\n".join([PASSAGE] * 4)),
                questions=[{"type": "tfng", "items": [
                    {"q": f"Statement {i}.", "a": "TRUE", "e": "Bees carry pollen from flower to flower."} for i in range(8)]}])
    assert quiz.mark(data, {})["band"] is None
    assert quiz.mark({**data, "level": None}, {})["band"] is not None  # a pasted article: IELTS by default


def test_retranslating_keeps_questions_written_meanwhile(articles, monkeypatch):
    from types import SimpleNamespace

    from ielts_study import meanings, pipeline, settings, translate

    data = save(articles, lang="zh-CN", cues=split_sentences(PASSAGE))
    written = [{"type": "tfng", "items": [{"q": "Bees carry pollen.", "a": "TRUE", "e": "Bees carry pollen"}]}]

    def translate_cues(cues, progress, **options):  # the API writes questions while the translation runs
        reading.save_article({**reading.load_article(data["id"]), "questions": written})
        return "local"

    monkeypatch.setattr(translate, "translate_cues", translate_cues)
    monkeypatch.setattr(meanings, "fill_notes", lambda *a, **k: None)
    monkeypatch.setattr(settings, "load_settings", lambda: SimpleNamespace(engine="local", model=""))
    monkeypatch.setattr(pipeline, "learner_language", lambda: "zh-CN")
    job = pipeline.Job(url="retranslate-article:x")
    job.video_id = data["id"]
    reading.run_retranslate_job(SimpleNamespace(_set=lambda job, stage, pct=0: None), job)
    assert job.error is None and reading.load_article(data["id"])["questions"] == written


def test_question_writing_is_counted_on_its_own_in_usage():
    from ielts_study import usage

    assert "questions" in usage.PURPOSES


def test_a_deleted_reading_mistake_leaves_the_notebook(articles):
    data = built_in(articles)
    quiz.save_attempt(data["id"], quiz.mark(data, {}))
    before = quiz.mistakes()
    assert quiz.dismiss(data["id"], before[0]["n"])
    assert len(quiz.mistakes()) == len(before) - 1
    assert not quiz.dismiss(data["id"], 999) and not quiz.dismiss("../x", 1)
    quiz.save_attempt(data["id"], quiz.mark(data, {}))  # a new attempt starts afresh
    assert len(quiz.mistakes()) == len(before)
