"""学习计划: stages, the new-word quota, the activity log and today's plan."""
import time
from datetime import datetime, timedelta

import pytest

from ielts_study import goals, placement, plan

NOW = time.mktime((2026, 11, 24, 15, 0, 0, 0, 0, -1))


def day(offset):
    return (datetime.fromtimestamp(NOW).date() + timedelta(days=offset)).isoformat()


@pytest.fixture
def log_file(tmp_path, monkeypatch):
    monkeypatch.setattr(plan, "ACTIVITY_PATH", tmp_path / "activity.json")
    monkeypatch.setattr(plan, "LIBRARY_DIR", tmp_path)
    return tmp_path / "activity.json"


@pytest.mark.parametrize("band,stage", [(None, "improve"), (0, "starter"), (2.5, "starter"), (3, "basic"),
                                        (4.5, "basic"), (5, "improve"), (6, "improve"), (6.5, "sprint"), (9, "sprint")])
def test_stage_for_band(band, stage):
    assert plan.stage_for(band)["id"] == stage


def new_per_day(profile, now):
    return goals.new_words(profile, goals.stage(profile)[0], now)


def test_new_words_follow_the_stage_without_an_exam_date():
    q = new_per_day({"current": 4, "target": 5.5, "vocabSize": 2450}, NOW)
    assert q["count"] == 15 and q["gap"] == 1050 and q["daysLeft"] is None and q["daysAtThisPace"] == 70


def test_exam_date_raises_the_quota_but_not_past_the_cap():
    close = new_per_day({"current": 4, "target": 6, "vocabSize": 2200, "examDate": day(60)}, NOW)
    assert close["daysLeft"] == 60 and close["needed"] == 30 and close["count"] == 30
    rushed = new_per_day({"current": 4, "target": 7, "vocabSize": 2200, "examDate": day(10)}, NOW)
    assert rushed["needed"] == 380 and rushed["count"] == plan.MAX_NEW_PER_DAY
    relaxed = new_per_day({"current": 6.5, "target": 7, "vocabSize": 5800, "examDate": day(300)}, NOW)
    assert relaxed["count"] == 25  # the stage default when the date asks for less


def test_activity_log_streak_and_history(log_file):
    for offset in (-3, -2, -1):
        plan.log_activity("listen", 300, NOW + offset * 86400)
    assert plan.streak(plan.load_activity(), NOW) == 3  # today still empty: counts up to yesterday
    plan.log_activity("dictate", 1, NOW)
    plan.log_activity("dictate", 1, NOW)
    log = plan.load_activity()
    assert plan.streak(log, NOW) == 4 and log[day(0)]["dictate"] == 2
    h = plan.history(log, 5, NOW)
    assert [d["date"] for d in h] == [day(i) for i in range(-4, 1)]
    assert h[1]["listenMin"] == 5.0 and h[0]["listenMin"] == 0
    with pytest.raises(ValueError):
        plan.log_activity("sleep", 1, NOW)


def test_daily_plan_tasks(log_file):
    plan.log_activity("listen", 600, NOW)
    plan.log_activity("review", 3, NOW)
    plan.log_activity("new", 1, NOW)
    vocab = [{"en": "a", "srs": {"due": NOW - 60, "seen": NOW - 9 * 86400}},
             {"en": "b", "srs": {"due": NOW + 86400, "seen": NOW - 600}},  # learned today
             {"en": "c"}]
    p = plan.daily_plan({"current": 4, "target": 5.5, "vocabSize": 2450}, vocab, dictated_today=12, now=NOW)
    tasks = {t["id"]: t for t in p["tasks"]}
    assert p["stage"]["id"] == "basic"
    assert tasks["review"]["left"] == 1 and tasks["review"]["done"] == 2 and not tasks["review"]["complete"]
    assert tasks["new"]["done"] == 1 and tasks["new"]["goal"] == 15
    assert "定好词书" in tasks["new"]["note"]  # only 1 saved word left and no 词书 chosen
    assert tasks["listen"]["done"] == 10 and tasks["listen"]["goal"] == 15
    assert tasks["dictate"]["complete"] and tasks["dictate"]["done"] == 12


@pytest.fixture
def profile_file(tmp_path, monkeypatch, log_file):
    monkeypatch.setattr(placement, "LIBRARY_DIR", tmp_path)
    monkeypatch.setattr(placement, "PROFILE_PATH", tmp_path / "profile.json")
    return tmp_path / "profile.json"


def test_one_source_for_stage_amounts_and_marking(profile_file):
    placement.update_profile({"current": 4, "target": 5.5, "examDate": day(60)})
    g = goals.today(now=NOW)
    assert g["stage"]["id"] == "basic" and g["stageMode"] == "auto"
    assert g["reason"] == {"current": 4, "target": 5.5, "bandGap": 1.5, "daysLeft": 60, "examDate": day(60)}
    assert g["quota"] == {"newWords": 22, "listenMin": 15, "dictation": 10, "readMin": 10, "quiz": 1, "shadow": 10,
                          "speak": 1, "essays": 1} and g["overrides"] == {}  # 1300 words in 60 days
    assert g["markRange"] == {"lo": 2200, "hi": 4200, "perCue": 3, "current": 4, "target": 5.5}
    # a higher target: the new-word quota, the marking range and today's plan follow at once
    placement.update_profile({"target": 7})
    g = goals.today(now=NOW)
    assert g["quota"]["newWords"] == 40  # 3800 words in 60 days, capped
    assert g["markRange"]["hi"] == 7200
    tasks = {t["id"]: t for t in plan.daily_plan(placement.load_profile(), [], 0, now=NOW)["tasks"]}
    assert tasks["new"]["goal"] == goals.new_per_day(now=NOW) == 40


def test_manual_stage_and_quota_overrides(profile_file):
    placement.update_profile({"current": 4, "target": 5.5, "stage": "sprint", "quotas": {"listenMin": 45, "dictation": 0,
                                                                                          "readMin": "x", "bogus": 3}})
    g = goals.today(now=NOW)
    assert g["stage"]["id"] == "sprint" and g["stageMode"] == "manual" and g["autoStage"] == "basic"
    assert g["overrides"] == {"listenMin": 45}  # out of range and unknown items are dropped
    assert g["quota"] == {"newWords": 25, "listenMin": 45, "dictation": 20, "readMin": 20, "quiz": 1, "shadow": 20,
                          "speak": 2, "essays": 3}
    tasks = {t["id"]: t for t in plan.daily_plan(placement.load_profile(), [], 0, now=NOW)["tasks"]}
    assert tasks["listen"]["goal"] == 45 and tasks["new"]["goal"] == 25
    placement.update_profile({"stage": "nonsense", "quotas": {}})
    g = goals.today(now=NOW)
    assert g["stageMode"] == "auto" and g["quota"]["listenMin"] == 15


# ------------------------------------------------------------------ four skills and the week

def test_tasks_cover_the_four_skills(log_file):
    plan.log_activity("quiz", 1, NOW)
    plan.log_activity("shadow", 4, NOW)
    plan.log_activity("essay", 1, NOW - 86400)  # earlier this week (NOW is a Tuesday)
    p = plan.daily_plan({"current": 5.5, "target": 7}, [], dictated_today=0, now=NOW)
    tasks = {t["id"]: t for t in p["tasks"]}
    assert {t["skill"] for t in p["tasks"]} == {"listening", "reading", "speaking", "writing", "words"}
    assert tasks["quiz"]["complete"] and tasks["shadow"]["done"] == 4 and tasks["shadow"]["goal"] == 15
    assert tasks["essay"]["done"] == 1 and tasks["essay"]["goal"] == 2 and tasks["essay"]["unit"] == "篇"
    assert "grammar" not in tasks  # no grammar sentences to rewrite yet
    assert [s["id"] for s in p["skills"]] == ["listening", "reading", "speaking", "writing", "words"]


def test_an_amount_of_zero_takes_the_item_out(log_file):
    p = plan.daily_plan({"current": 1, "target": 5}, [], dictated_today=0, now=NOW)  # 入门: no Part 1-3 answer yet
    assert "speak" not in {t["id"] for t in p["tasks"]} and "shadow" in {t["id"] for t in p["tasks"]}
    assert goals.clean_overrides({"speak": 0, "listenMin": 0}) == {"speak": 0}  # only optional items can be 0


def test_grammar_rewrites_join_the_plan_when_due(log_file, monkeypatch):
    from ielts_study import grammar

    monkeypatch.setattr(grammar, "due", lambda now=None: [{"id": "g1"}, {"id": "g2"}])
    plan.log_activity("grammar", 1, NOW)
    tasks = {t["id"]: t for t in plan.daily_plan({"current": 5.5}, [], 0, now=NOW)["tasks"]}
    assert tasks["grammar"]["left"] == 2 and tasks["grammar"]["done"] == 1 and not tasks["grammar"]["complete"]


def test_the_week_counts_each_day_up_to_its_amount(log_file):
    amounts = {"newWords": 10, "listenMin": 10, "dictation": 0, "readMin": 10, "quiz": 1, "shadow": 10, "speak": 0,
               "essays": 2}
    plan.log_activity("listen", 3600, NOW - 86400)  # 60 minutes on Monday counts as Monday's 10
    plan.log_activity("read", 600, NOW)
    plan.log_activity("quiz", 1, NOW)
    plan.log_activity("essay", 1, NOW)
    week = {w["skill"]: w for w in plan.week_summary(plan.load_activity(), amounts, NOW)}
    assert week["listening"]["pct"] == 50 and week["listening"]["listenMin"] == 60   # 10 of 20 minutes over 2 days
    assert week["reading"]["pct"] == 50 and week["reading"]["quiz"] == 1           # (10 + 1) of (20 + 2)
    assert week["speaking"]["pct"] == 0 and week["writing"]["pct"] == 50
    p = plan.daily_plan({"current": 5.5}, [], 0, now=NOW)
    assert p["weakest"] == "speaking"


def test_minutes_and_counts_weigh_the_same_in_a_skill(log_file):
    amounts = {"newWords": 10, "listenMin": 20, "dictation": 10, "readMin": 10, "quiz": 1, "shadow": 10, "speak": 1,
               "essays": 1}
    monday = NOW - 86400
    plan.log_activity("listen", 20 * 60, monday)  # all of Monday's listening
    week = {w["skill"]: w for w in plan.week_summary(plan.load_activity(), amounts, monday)}
    assert week["listening"]["pct"] == 50  # (100% listening + 0% dictation) / 2, not 1200 / 1210 seconds


# ------------------------------------------------------------------ the four skills

@pytest.mark.parametrize("bands, overall", [([6, 6, 6.5, 6.5], 6.5), ([6, 6, 6, 6.5], 6.0), ([7, 7, 6.5, 6.5], 7.0),
                                            ([5.5, 6, 6, 6], 6.0), ([6.5, 6.5, 7, 7], 7.0), ([4, 5, 6, 7], 5.5)])
def test_overall_band_uses_the_ielts_rounding(bands, overall):
    assert goals.ielts_overall(bands) == overall


def test_skills_follow_the_overall_band_until_set(profile_file):
    placement.update_profile({"current": 5.5, "target": 7})
    view = goals.skill_view(placement.load_profile())
    assert [r["current"] for r in view["skills"]] == [5.5] * 4 and view["focus"] is None  # all equally behind
    p = placement.update_profile({"skills": {"writing": {"current": 5, "target": 6.5},
                                             "speaking": {"current": 5}, "bogus": {"current": 9}}})
    assert set(p["skills"]) == {"writing", "speaking"}
    assert p["current"] == 5.5 and p["target"] == 7.0  # (5.5 + 5.5 + 5 + 5) / 4 = 5.25 → 5.5; (7+7+7+6.5)/4 → 7
    view = goals.skill_view(p)
    rows = {r["id"]: r for r in view["skills"]}
    assert rows["writing"]["gap"] == 1.5 and rows["speaking"]["gap"] == 2.0 and view["focus"] == "speaking"
    assert rows["listening"]["own"] == {"current": False, "target": False}


def test_an_overall_band_chosen_by_hand_sets_all_four(profile_file):
    placement.update_profile({"current": 5.5, "target": 7, "skills": {"writing": {"current": 5, "target": 6}}})
    p = placement.update_profile({"target": 7.5})
    assert p["skills"] == {"writing": {"current": 5}}
    assert {r["target"] for r in goals.skill_view(p)["skills"]} == {7.5}


def test_clearing_a_skill_band_follows_the_overall_again(profile_file):
    placement.update_profile({"current": 6, "target": 7, "skills": {"reading": {"target": 8}}})
    p = placement.update_profile({"skills": {"reading": {"target": None}}})
    assert "reading" not in p["skills"]


def test_practice_estimates_average_the_last_three(monkeypatch):
    from ielts_study import quiz, reading, speaking, writing

    monkeypatch.setattr(reading, "list_articles", lambda: [{"id": "a1"}, {"id": "a2"}])
    monkeypatch.setattr(quiz, "load_attempt", lambda aid: {"a1": {"band": 6.0, "at": 1}, "a2": {"band": 7.0, "at": 2}}[aid])
    monkeypatch.setattr(writing, "history", lambda: [{"at": t, "overall": b} for t, b in ((1, 5), (2, 6), (3, 6), (4, 6.5))]
                        + [{"at": 5, "overall": None}])
    monkeypatch.setattr(speaking, "history", lambda kind=None, n=50: [{"at": 1, "result": {"overall": None}}])
    est = goals.practice_estimates()
    assert est["reading"] == {"band": 6.5, "count": 2, "source": "阅读题"}
    assert est["writing"]["band"] == 6.0 and est["writing"]["count"] == 3  # 6, 6, 6.5 → 6.17 → 6.0
    assert "speaking" not in est and "listening" not in est
