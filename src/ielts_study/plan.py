"""学习计划: what each stage recommends, today's tasks, and a log of what was studied each day.

STAGES is a fixed table (stage → playback presets and daily amounts); it keeps no state. Which stage applies
and the actual daily amounts are decided in goals.py from the learner's profile.
"""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timedelta

from .config import LIBRARY_DIR

ACTIVITY_PATH = LIBRARY_DIR / "activity.json"
_lock = threading.Lock()

# name, bands from, playback presets, daily amounts (essays: per week; speak 0 = no Part 1-3 answer yet)
STAGES = [
    {"id": "starter", "name": "入门", "from": 0, "speed": "0.75", "zh": True, "gloss": True,
     "newWords": 10, "listenMin": 10, "dictation": 5, "readMin": 5, "quiz": 1, "shadow": 5, "speak": 0, "essays": 1,
     "focus": "最常用的 2000 词；慢速听，中文和逐词释义全开，先听懂短句。"},
    {"id": "basic", "name": "基础", "from": 3, "speed": "0.9", "zh": True, "gloss": True,
     "newWords": 15, "listenMin": 15, "dictation": 10, "readMin": 10, "quiz": 1, "shadow": 10, "speak": 1, "essays": 1,
     "focus": "2000–4000 词；接近原速，靠短语对照理解整句，整句听写。"},
    {"id": "improve", "name": "提升", "from": 5, "speed": "1", "zh": True, "gloss": False,
     "newWords": 20, "listenMin": 20, "dictation": 15, "readMin": 15, "quiz": 1, "shadow": 15, "speak": 1, "essays": 2,
     "focus": "4000–6000 词和学术词；原速，先听一遍再看中文，练雅思听力和阅读的话题。"},
    {"id": "sprint", "name": "冲刺", "from": 6.5, "speed": "1", "zh": False, "gloss": False,
     "newWords": 25, "listenMin": 30, "dictation": 20, "readMin": 20, "quiz": 1, "shadow": 20, "speak": 2, "essays": 3,
     "focus": "6000 词以上；默认不看中文（按 C 再看），长难句、讲座和同义替换。"},
]
MAX_NEW_PER_DAY = 40
KINDS = ("listen", "read", "dictate", "review", "new", "quiz", "shadow", "speak", "essay", "grammar")


def stage_for(band: float | None) -> dict:
    band = 5.5 if band is None else band
    return [s for s in STAGES if band >= s["from"]][-1]


def today_key(now: float | None = None) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(time.time() if now is None else now))


# ------------------------------------------------------------------ activity log
def load_activity() -> dict:
    try:
        return json.loads(ACTIVITY_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def log_activity(kind: str, amount: float = 1, now: float | None = None) -> dict:
    """Add to today's counter: listen / read (seconds); dictate / review / new / quiz (reading questions) /
    shadow (sentences read after the recording) / speak (Part 1-3 answers) / essay / grammar (rewritten
    sentences) (counts)."""
    if kind not in KINDS:
        raise ValueError("unknown activity")
    with _lock:
        log = load_activity()
        day = log.setdefault(today_key(now), {})
        day[kind] = round(day.get(kind, 0) + amount, 1)
        if len(log) > 400:  # keep a bit more than a year
            for old in sorted(log)[:-400]:
                del log[old]
        LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
        tmp = ACTIVITY_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(log, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ACTIVITY_PATH)
        return day


def streak(log: dict, now: float | None = None) -> int:
    """Days in a row with any study, counting back from today (or from yesterday if today is still empty)."""
    day = datetime.fromtimestamp(time.time() if now is None else now).date()
    if not any(log.get(day.isoformat(), {}).values()):
        day -= timedelta(days=1)
    n = 0
    while any(log.get(day.isoformat(), {}).values()):
        n += 1
        day -= timedelta(days=1)
    return n


def history(log: dict, days: int = 30, now: float | None = None) -> list[dict]:
    end = datetime.fromtimestamp(time.time() if now is None else now).date()
    out = []
    for i in range(days - 1, -1, -1):
        d = (end - timedelta(days=i)).isoformat()
        a = log.get(d, {})
        out.append({"date": d, "listenMin": round(a.get("listen", 0) / 60, 1), "readMin": round(a.get("read", 0) / 60, 1),
                    "dictate": int(a.get("dictate", 0)), "review": int(a.get("review", 0)), "new": int(a.get("new", 0))})
    return out


# ------------------------------------------------------------------ today's plan
SKILLS = [("listening", "听力"), ("reading", "阅读"), ("speaking", "口语"), ("writing", "写作"), ("words", "单词")]


def _week_days(now: float) -> list[str]:
    """Monday of this week up to today, as log keys."""
    day = datetime.fromtimestamp(now).date()
    return [(day - timedelta(days=i)).isoformat() for i in range(day.weekday(), -1, -1)]


def week_summary(log: dict, amounts: dict, now: float) -> list[dict]:
    """How much of this week's plan each skill has done. Each item counts its daily amount (capped per day, so one
    long day does not make up for the others) over the days so far, essays the weekly number; a skill is the
    average of its items, so minutes and sentence counts weigh the same."""
    days = _week_days(now)
    daily = {"listening": [("listen", amounts["listenMin"] * 60), ("dictate", amounts["dictation"])],
             "reading": [("read", amounts["readMin"] * 60), ("quiz", amounts["quiz"])],
             "speaking": [("shadow", amounts["shadow"]), ("speak", amounts["speak"])],
             "words": [("new", amounts["newWords"])]}
    out = []
    for skill, label in SKILLS:
        shares = []
        if skill == "writing":
            if amounts["essays"]:
                shares.append(min(1.0, sum(log.get(d, {}).get("essay", 0) for d in days) / amounts["essays"]))
        else:
            for kind, goal in daily[skill]:
                if goal:
                    shares.append(sum(min(goal, log.get(d, {}).get(kind, 0)) for d in days) / (goal * len(days)))
        totals = {k: sum(log.get(d, {}).get(k, 0) for d in days) for k in KINDS}
        out.append({"skill": skill, "label": label, "pct": round(100 * sum(shares) / len(shares)) if shares else None,
                    "listenMin": round(totals["listen"] / 60), "readMin": round(totals["read"] / 60),
                    **{k: int(totals[k]) for k in ("dictate", "quiz", "shadow", "speak", "essay", "new", "review")}})
    return out


def word_task(vocab, profile, now, amounts, new_today, new_left_in_book, in_wordbook) -> dict:
    """单词: the current day of the word plan; without a plan, the old count of new words."""
    from . import wordbook, wordplan

    try:
        day = wordplan.status(wordbook._dic, vocab, profile, now=now) if wordbook._dic is not None else {}
    except Exception:  # noqa: BLE001 - the plan page must still open
        day = {}
    if day.get("ready"):
        return {"id": "new", "skill": "words", "label": "单词计划的新词", "href": "/review", "unit": "个",
                "done": day["learned"], "goal": max(1, day["size"]), "day": day["day"],
                "note": "前一天的新词还没学完，今天接着学" if day["behind"] else None}
    return {"id": "new", "skill": "words", "label": "学新词", "href": "/review", "unit": "个", "done": new_today,
            "goal": amounts["newWords"],
            "note": None if new_left_in_book >= amounts["newWords"] - new_today else
            "定好词书和每天的新词数，按天学" if in_wordbook is None else
            f"只剩 {new_left_in_book} 个新词，换一本词书或多收藏一些"}


def daily_plan(profile: dict, vocab: list[dict], dictated_today: int, now: float | None = None) -> dict:
    """Today's tasks by skill, with progress. The amounts come from goals.today(), like everywhere else."""
    from . import grammar
    from .goals import today as goals_today
    from .review import due_count, start_of_today

    now = time.time() if now is None else now
    goal = goals_today(profile, now)
    stage, amounts = goal["stage"], goal["quota"]
    log = load_activity()
    today = log.get(today_key(now), {})
    start = start_of_today(now)
    reviews_left = due_count(vocab, now, new_per_day=0)  # reviews only
    new_today = sum(1 for v in vocab if v.get("srs") and v["srs"].get("seen", 0) >= start
                    and v.get("status", "learning") == "learning")
    from .wordbook import new_left

    in_wordbook = new_left(vocab, profile)
    new_left_in_book = sum(1 for v in vocab if v.get("status", "learning") == "learning" and not v.get("srs")) + (in_wordbook or 0)
    essays_week = int(sum(log.get(d, {}).get("essay", 0) for d in _week_days(now)))
    grammar_left = len(grammar.due(now))
    tasks = [
        {"id": "listen", "skill": "listening", "label": "精听视频", "href": "/listening", "unit": "分钟",
         "done": round(today.get("listen", 0) / 60), "goal": amounts["listenMin"]},
        {"id": "dictate", "skill": "listening", "label": "听写", "href": "/listening", "unit": "句",
         "done": dictated_today, "goal": amounts["dictation"]},
        {"id": "read", "skill": "reading", "label": "精读文章", "href": "/reading", "unit": "分钟",
         "done": round(today.get("read", 0) / 60), "goal": amounts["readMin"]},
        {"id": "quiz", "skill": "reading", "label": "做阅读题", "href": "/reading", "unit": "套",
         "done": int(today.get("quiz", 0)), "goal": amounts["quiz"]},
        {"id": "shadow", "skill": "speaking", "label": "跟读", "href": "/speaking", "unit": "句",
         "done": int(today.get("shadow", 0)), "goal": amounts["shadow"]},
        {"id": "speak", "skill": "speaking", "label": "回答口语题", "href": "/speaking", "unit": "题",
         "done": int(today.get("speak", 0)), "goal": amounts["speak"]},
        {"id": "essay", "skill": "writing", "label": "本周写作文", "href": "/writing", "unit": "篇",
         "done": essays_week, "goal": amounts["essays"]},
        {"id": "grammar", "skill": "writing", "label": "改写语法错句", "href": "/mistakes#grammar", "unit": "句",
         "done": int(today.get("grammar", 0)), "goal": None, "left": grammar_left},
        {"id": "review", "skill": "words", "label": "复习到期的词", "href": "/review", "unit": "个",
         "done": int(today.get("review", 0)) - int(today.get("new", 0)), "goal": None, "left": reviews_left},
        word_task(vocab, profile, now, amounts, new_today, new_left_in_book, in_wordbook),
    ]
    # an amount set to 0 takes the item out; the rewrite task appears once there are grammar sentences to practise
    tasks = [t for t in tasks if t["goal"] != 0 and not (t["id"] == "grammar" and not t["left"] and not t["done"])]
    for t in tasks:
        t["complete"] = (t["left"] == 0) if t["goal"] is None else t["done"] >= t["goal"]
    week = week_summary(log, amounts, now)
    practised = [w for w in week if w["skill"] != "words" and w["pct"] is not None]
    weakest = min(practised, key=lambda w: w["pct"]) if len(practised) > 1 else None
    return {"stage": stage, "stages": STAGES, "goal": goal, "tasks": tasks, "streak": streak(log, now),
            "skills": [{"id": k, "label": v} for k, v in SKILLS], "week": week,
            "weakest": weakest["skill"] if weakest and weakest["pct"] < 100 else None,
            "examDate": profile.get("examDate"), "history": history(log, 30, now)}
