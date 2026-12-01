"""Shadowing: sentence difficulty, the level that follows the band and the recent scores, and sentences to read again."""
import json
import time

import pytest

from ielts_study import speaking

DAY = 86400
RANKS = {"the": 1, "people": 80, "like": 60, "to": 2, "work": 150, "at": 5, "home": 200, "many": 90, "believe": 400,
         "that": 8, "is": 3, "better": 300, "considerable": 6000, "philosophy": 4200, "rewilding": 0, "has": 9,
         "gained": 2600, "attention": 1100, "an": 4, "alternative": 3100, "known": 700, "as": 6, "in": 7,
         "recent": 900, "decades": 3500}


def rank(w):
    return RANKS.get(w, 500)


@pytest.fixture
def speaking_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(speaking, "SPEAKING_DIR", tmp_path / "speaking")
    monkeypatch.setattr(speaking, "HISTORY_PATH", tmp_path / "speaking" / "history.json")
    monkeypatch.setattr(speaking, "STATE_PATH", tmp_path / "speaking" / "shadow.json")
    monkeypatch.setattr(speaking, "LIBRARY_DIR", tmp_path)
    from ielts_study import words
    monkeypatch.setattr(words, "load_sentences", lambda: [])  # never the real saved sentences
    return tmp_path


def shadow(text, score, at, **extra):
    return {"id": f"{text[:4]}{at}", "kind": "shadow", "text": text, "score": score, "at": at, **extra}


def write_history(path, items):
    (path / "speaking").mkdir(exist_ok=True)
    (path / "speaking" / "history.json").write_text(json.dumps(sorted(items, key=lambda h: -h["at"])), encoding="utf-8")


def test_difficulty_grows_with_length_and_rare_words():
    easy = speaking.difficulty("Many people like to work at home.", rank)
    hard = speaking.difficulty("In recent decades, an alternative philosophy known as rewilding has gained "
                               "considerable attention.", rank)
    assert easy < hard
    assert speaking.level_of(easy) == "easy" and speaking.level_of(hard) == "hard"
    # a name in the middle of a sentence is not a rare word
    named = speaking.difficulty("Many people like to work at Zarqawi today.", rank)
    assert named < speaking.difficulty("Many people like to work at zarqawi today.", lambda w: RANKS.get(w, 0))
    assert speaking.level_of(named) == "easy"


def test_tier_follows_the_band():
    assert [speaking.band_tier(b) for b in (None, 4.5, 5, 5.5, 6, 6.5, 7, 8)] == [1, 0, 1, 1, 2, 2, 3, 3]


def test_level_steps_up_and_down_with_recent_scores(speaking_dir):
    t0 = time.time()
    first = speaking.shadow_level(6.0, now=t0)
    assert first["tier"] == first["base"] == 2 and first["choice"] == "auto"
    write_history(speaking_dir, [shadow(f"s{i}", 0.9, t0 + i + 1) for i in range(speaking.STEP_AFTER)])
    up = speaking.shadow_level(6.0, now=t0 + 100)
    assert up["tier"] == 3 and up["moved"] == "up" and up["count"] == 0
    # the top tier stays; the same sentences don't count twice
    assert speaking.shadow_level(6.0, now=t0 + 200)["moved"] == ""
    write_history(speaking_dir, [shadow(f"s{i}", 0.4, t0 + 300 + i) for i in range(speaking.STEP_AFTER)])
    down = speaking.shadow_level(6.0, now=t0 + 400)
    assert down["tier"] == 2 and down["moved"] == "down"
    # a new band starts again from the band
    assert speaking.shadow_level(4.5, now=t0 + 500)["tier"] == 0


def test_level_choice_is_remembered(speaking_dir):
    assert speaking.shadow_level(6.0, choice="hard")["choice"] == "hard"
    assert speaking.shadow_level(6.0)["choice"] == "hard"
    assert speaking.shadow_level(6.0, choice="nonsense")["choice"] == "hard"
    assert speaking.shadow_level(6.0, choice="auto")["choice"] == "auto"


def test_pick_by_level_keeps_shares_and_fills_from_the_nearest_level():
    pool = [{"text": f"e{i}", "difficulty": "easy"} for i in range(10)] + \
           [{"text": f"m{i}", "difficulty": "mid"} for i in range(10)] + \
           [{"text": f"h{i}", "difficulty": "hard"} for i in range(2)]
    out = speaking.pick_by_level(pool, {"easy": 0.0, "mid": 0.4, "hard": 0.6}, 10)
    levels = [s["difficulty"] for s in out]
    assert len(out) == 10 and levels.count("hard") == 2 and levels.count("mid") == 8
    assert len(speaking.pick_by_level(pool[:3], {"mid": 1.0}, 10)) == 3


def test_retry_queue_brings_bad_sentences_back_the_next_day(speaking_dir):
    now = time.time()
    clip = {"vid": "v1", "media": "/media/v1/video.mp4", "start": 1.0, "end": 3.0, "wt": [[1.0, 1.5], [1.5, 3.0]]}
    write_history(speaking_dir, [
        shadow("Bad yesterday.", 0.5, now - DAY, source="video", item=clip),
        shadow("Bad then good.", 0.5, now - 2 * DAY, source="passage"),
        shadow("Bad then good.", 0.9, now - DAY, source="passage"),
        shadow("Bad then so-so.", 0.4, now - 3 * DAY, source="passage"),
        shadow("Bad then so-so.", 0.8, now - 2 * DAY, source="passage"),
        shadow("Fine.", 0.75, now - DAY, source="passage"),
        shadow("Bad today.", 0.3, now, source="passage"),
    ])
    due = speaking.retry_queue(now=now)
    assert [r["text"] for r in due] == ["Bad then so-so.", "Bad yesterday."]
    assert due[1]["media"] == clip["media"] and due[1]["wt"] == clip["wt"] and due[1]["retry"] is True
    assert due[0]["lastScore"] == 0.8
    assert len(speaking.retry_queue(now=now, due_only=False)) == 3


def test_shadow_item_keeps_only_safe_fields():
    item = speaking.shadow_item({"item": {"vid": "v1", "title": "T", "media": "/media/v1/video.mp4", "start": 1,
                                          "end": 2, "wt": [[1, 1.5], [1.5, 2]], "other": "x"}})
    assert item == {"vid": "v1", "title": "T", "media": "/media/v1/video.mp4", "start": 1.0, "end": 2.0,
                    "wt": [[1, 1.5], [1.5, 2]]}
    assert "media" not in speaking.shadow_item({"item": {"media": "https://evil.example/x.mp4", "start": 0, "end": 1}})
    assert "wt" not in speaking.shadow_item({"item": {"media": "/media/v/a.mp4", "start": 0, "end": 1, "wt": "x"}})
    assert speaking.shadow_item({"item": "nope"}) == {}


def test_sentences_put_due_retries_first(speaking_dir, monkeypatch):
    now = time.time()
    write_history(speaking_dir, [shadow("Read this again please.", 0.4, now - DAY, source="passage")])
    pool = [{"text": f"Sentence number {i} is here.", "source": "passage"} for i in range(30)]
    pool.append({"text": "Read this again please.", "source": "passage"})
    monkeypatch.setattr(speaking, "passage_sentences", lambda: list(pool))
    out = speaking.sentences("passage", dic=None, band=6.0)
    assert out["retry"] == 1 and out["sentences"][0]["text"] == "Read this again please."
    assert [s["text"] for s in out["sentences"]].count("Read this again please.") == 1
    assert len(out["sentences"]) == 21 and all("difficulty" in s for s in out["sentences"][1:])
    assert out["level"]["tier"] == 2
    assert speaking.sentences("video", band=6.0)["retry"] == 0


def test_word_times_must_match_the_words():
    assert speaking._word_times({"text": "a b", "wt": [[0, 1], [1, 2]]}) == {"wt": [[0, 1], [1, 2]]}
    assert speaking._word_times({"text": "a b c", "wt": [[0, 1], [1, 2]]}) == {}
    assert speaking._word_times({"text": "a b"}) == {}


def test_old_attempts_get_their_translation_and_audio_back(speaking_dir):
    """Attempts saved before 1 December kept only the text: the sentence is found again in the video."""
    now = time.time()
    video = speaking_dir / "bilibili-x"
    video.mkdir()
    (video / "video.mp4").write_bytes(b"x")
    cue = {"start": 5.0, "end": 7.5, "text": "Humans evolve on more of a linear slope.",
           "zh": "人类的进化过程更倾向于呈线性发展。", "wt": [[5.0, 5.4]] * 8}
    (video / "data.json").write_text(json.dumps({"id": "bilibili-x", "title": "TED", "video": "video.mp4",
                                                 "cues": [cue]}), encoding="utf-8")
    write_history(speaking_dir, [shadow(cue["text"], 0.65, now - DAY, source="video", item=None),
                                 shadow(cue["text"], 0.0, now - DAY + 60, source="video", item={})])
    item = speaking.retry_queue(now=now)[0]
    assert item["zh"] == cue["zh"] and item["title"] == "TED" and item["vid"] == "bilibili-x"
    assert item["media"] == "/media/bilibili-x/video.mp4" and item["start"] == 5.0 and item["wt"] == cue["wt"]
    assert item["lastScore"] == 0.0
    # counting skips the lookup
    assert speaking.retry_queue(now=now, details=False)[0].get("zh") is None
