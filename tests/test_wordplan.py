"""单词计划: a fixed list of new words per day; a day passes when its words are learned and no reviews are due;
the next day starts on a later date (or early, on request); an unfinished day stays."""
import json
import time

import pytest

from ielts_study import placement, review, wordbook, wordplan

DAY = 86400
NOW = time.mktime((2026, 11, 30, 10, 0, 0, 0, 0, -1))
BOOK = [(f"word{i:03d}", 5000 + i) for i in range(200)]  # rarer than a 5.5 learner knows


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(wordbook, "state_path", lambda: tmp_path / "wordbook.json")
    monkeypatch.setattr(wordbook.config, "LIBRARY_DIR", tmp_path)
    monkeypatch.setattr(placement, "PROFILE_PATH", tmp_path / "profile.json", raising=False)
    monkeypatch.setattr(wordbook, "words", lambda dic, book_id: BOOK)
    wordbook.save_state({"book": "ielts"})
    return tmp_path


PROFILE = {"current": 5.5, "target": 7, "quotas": {"newWords": 5}}


def learn(vocab, words, now, grade="good"):
    for w in words:
        rec = next((r for r in vocab if r["en"] == w), None)
        if rec is None:
            rec = {"en": w, "status": "learning", "sources": ["ielts"]}
            vocab.append(rec)
        rec["srs"] = review.schedule(rec.get("srs"), grade, now)


def test_no_book_means_setup(tmp_path, monkeypatch):
    monkeypatch.setattr(wordbook, "state_path", lambda: tmp_path / "wordbook.json")
    s = wordplan.status(object(), [], PROFILE, now=NOW)
    assert s["ready"] is False and s["recommended"] == "ielts" and s["perDay"] == 5


def test_day_one_has_a_fixed_list(setup):
    s = wordplan.status(object(), [], PROFILE, now=NOW)
    assert s["ready"] and s["day"] == 1 and [w["en"] for w in s["words"]] == [f"word{i:03d}" for i in range(5)]
    assert wordplan.new_words(s) == [f"word{i:03d}" for i in range(5)]
    assert s["days"] == 40  # 200 words, 5 a day
    again = wordplan.status(object(), [], PROFILE, now=NOW + 3600)
    assert [w["en"] for w in again["words"]] == [w["en"] for w in s["words"]]  # the same list all day


def test_a_day_passes_and_the_next_starts_the_following_day(setup):
    vocab = []
    first = [w["en"] for w in wordplan.status(object(), vocab, PROFILE, now=NOW)["words"]]
    learn(vocab, first[:3], NOW)
    learn(vocab, first[3:4], NOW, grade="again")  # answered wrong: not learned yet
    s = wordplan.status(object(), vocab, PROFILE, now=NOW + 60)
    assert s["learned"] == 3 and not s["passed"] and wordplan.new_words(s) == [first[4]]
    learn(vocab, first[3:], NOW + 900)
    s = wordplan.status(object(), vocab, PROFILE, now=NOW + 1000)
    assert s["passed"] and s["day"] == 1  # passed, but day 2 waits for tomorrow
    tomorrow = wordplan.status(object(), vocab, PROFILE, now=NOW + DAY)
    assert tomorrow["day"] == 2 and not set(w["en"] for w in tomorrow["words"]) & set(first)


def test_an_unfinished_day_stays_however_long_it_takes(setup):
    vocab = []
    first = [w["en"] for w in wordplan.status(object(), vocab, PROFILE, now=NOW)["words"]]
    learn(vocab, first[:2], NOW)
    later = wordplan.status(object(), vocab, PROFILE, now=NOW + 5 * DAY)
    assert later["day"] == 1 and later["behind"] and [w["en"] for w in later["words"]] == first


def test_due_reviews_must_be_done_before_the_day_passes(setup):
    vocab = [{"en": "older", "status": "learning", "srs": {"due": NOW - 60, "reps": 2, "ivl": 3}}]
    first = [w["en"] for w in wordplan.status(object(), vocab, PROFILE, now=NOW)["words"]]
    learn(vocab, first, NOW)
    s = wordplan.status(object(), vocab, PROFILE, now=NOW + 60)
    assert s["learned"] == 5 and s["reviewsDue"] == 1 and not s["passed"]


def test_the_next_day_can_start_early_once_today_is_passed(setup):
    vocab = []
    first = [w["en"] for w in wordplan.status(object(), vocab, PROFILE, now=NOW)["words"]]
    assert wordplan.status(object(), vocab, PROFILE, now=NOW, advance=True)["day"] == 1  # not passed yet
    learn(vocab, first, NOW)
    s = wordplan.status(object(), vocab, PROFILE, now=NOW + 60, advance=True)
    assert s["day"] == 2 and s["started"] == wordplan.today_key(NOW)


def test_changing_the_daily_amount_resizes_an_untouched_day(setup):
    s = wordplan.status(object(), [], PROFILE, now=NOW)
    assert s["size"] == 5
    bigger = {**PROFILE, "quotas": {"newWords": 8}}
    assert wordplan.status(object(), [], bigger, now=NOW)["size"] == 8
    vocab = []
    learn(vocab, ["word000"], NOW)
    assert wordplan.status(object(), vocab, PROFILE, now=NOW)["size"] == 8  # begun: the day keeps its list


def test_known_words_count_as_learned(setup):
    vocab = []
    first = [w["en"] for w in wordplan.status(object(), vocab, PROFILE, now=NOW)["words"]]
    vocab += [{"en": w, "status": "known"} for w in first]
    assert wordplan.status(object(), vocab, PROFILE, now=NOW)["passed"]


def test_saved_words_stay_out_of_the_days(setup):
    vocab = [{"en": "serendipity", "status": "learning", "added": 1, "videoId": "youtube-x"}]
    s = wordplan.status(object(), vocab, PROFILE, now=NOW)
    assert "serendipity" not in [w["en"] for w in s["words"]]
    assert [r["en"] for r in wordplan.saved_new(vocab, s)] == ["serendipity"]


def test_the_book_choice_keeps_the_plan(setup):
    wordplan.status(object(), [], PROFILE, now=NOW)
    wordbook.save_state({"book": "ielts"})
    data = json.loads((setup / "wordbook.json").read_text())
    assert data["book"] == "ielts" and data["plan"]["day"] == 1


def test_a_new_book_starts_again_at_day_one(setup):
    vocab = []
    first = [w["en"] for w in wordplan.status(object(), vocab, PROFILE, now=NOW)["words"]]
    learn(vocab, first, NOW)
    wordplan.status(object(), vocab, PROFILE, now=NOW + DAY)  # day 2
    wordbook.save_state({"book": "toefl"})
    assert wordplan.status(object(), vocab, PROFILE, now=NOW + DAY)["day"] == 1


@pytest.mark.parametrize("value", [0, 41, "x"])
def test_the_daily_amount_is_checked(setup, value):
    with pytest.raises(ValueError):
        wordplan.choose({"perDay": value}, PROFILE)


@pytest.mark.parametrize("profile, lang, book", [
    ({"current": 3, "target": 6}, "zh-CN", "core"),
    ({"current": 4.5, "target": 5.5}, "zh-CN", "cet4"),
    ({"current": 4.5, "target": 5.5}, "ja", "core"),
    ({"current": 5.5, "target": 7}, "zh-CN", "ielts"),
])
def test_recommended_book(profile, lang, book):
    assert wordplan.recommended_book(profile, lang) == book
