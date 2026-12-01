"""单词计划: the word book learned one day at a time.

Set up once: level (the 5-minute test on 我的目标, or a band chosen there), target band, a word book, and how many
new words a day (the newWords amount of goals.py, so every page agrees). Then:

* Day N has a fixed list of new words: the next ones of the book that are not learned or known yet.
* The day is passed when every word on it has been answered right once (or marked known) and no reviews are due.
* The next day starts on a later calendar day, once this one is passed. A day that is not finished stays the
  current day, however many days go by: nothing piles up. It can also be started early, once today is passed.

Words saved from videos and articles are not part of the days; they wait in their own list (review.py still
schedules them once they are first studied).

State, next to the chosen book in LIBRARY_DIR/wordbook.json:
    "plan": {"book", "day", "words": [...], "date": day started, "passed": date passed or null,
             "history": [{"day", "words", "passed"}]}
"""
from __future__ import annotations

import json
import math
import time

from . import config, goals, languages, wordbook, words as ledger

HISTORY = 400


def today_key(now: float | None = None) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(time.time() if now is None else now))


def _read() -> dict:
    try:
        data = json.loads(wordbook.state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    return data if isinstance(data, dict) else {}


def _write(data: dict) -> None:
    config.LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    path = wordbook.state_path()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def recommended_book(profile: dict, lang: str) -> str:
    """Basics first; then CET-4 for Chinese learners aiming at 5.5 or less; otherwise the IELTS list."""
    current, target = profile.get("current"), profile.get("target")
    if current is not None and current < 4:
        return "core"
    if target is not None and target <= 5.5:
        return "cet4" if languages.is_chinese(languages.stored(lang)) else "core"
    return "ielts"


def word_state(rec: dict | None) -> str:
    """new: not met yet; again: met but not answered right yet; learned: answered right once, or known."""
    if rec is None:
        return "new"
    if rec.get("status") == "known":
        return "learned"
    srs = rec.get("srs") or {}
    return "learned" if srs.get("reps", 0) >= 1 or srs.get("ivl", 0) >= 1 else ("again" if srs else "new")


def _next_words(dic, book: str, vocab: list[dict], profile: dict, count: int, skip: set[str] = frozenset()) -> list[str]:
    return [w for w, _ in wordbook.remaining(dic, book, vocab, profile) if w not in skip][:count]


def reviews_due(vocab: list[dict], plan_words: set[str], now: float) -> int:
    """Reviews due now, apart from today's own new words."""
    return sum(1 for r in vocab if r.get("status", "learning") == "learning" and r.get("srs")
               and r["srs"].get("due", 0) <= now and ledger.key(r["en"]) not in plan_words)


def status(dic, vocab: list[dict], profile: dict, lang: str = "zh-CN", now: float | None = None,
           advance: bool = False) -> dict:
    """Where the plan stands, moving to the next day when it is due. advance=True starts the next day now
    (allowed once the current one is passed)."""
    now = time.time() if now is None else now
    today = today_key(now)
    per_day = goals.new_per_day(profile, now)
    base = {"perDay": per_day, "current": profile.get("current"), "target": profile.get("target"),
            "tested": bool(profile.get("vocabSize")), "recommended": recommended_book(profile, lang),
            "books": [{k: b[k] for k in ("id", "bookTitle", "bookDesc", "bookLevel")} for b in wordbook.books_for(lang)]}
    with wordbook._lock:
        data = _read()
        book = data.get("book") if data.get("book") in wordbook.BOOK_IDS else None
        if not book or dic is None:
            return {**base, "ready": False}
        plan = data.get("plan") if isinstance(data.get("plan"), dict) else None
        changed = False
        if not plan or plan.get("book") != book:  # a new plan, or a different book: start at day 1 of it
            plan = {"book": book, "day": 1, "words": _next_words(dic, book, vocab, profile, per_day), "date": today,
                    "passed": None, "history": []}
            changed = True
        by_key = {ledger.key(r.get("en")): r for r in vocab}
        states = {w: word_state(by_key.get(w)) for w in plan["words"]}
        untouched = all(s == "new" for s in states.values())
        if untouched and len(plan["words"]) != per_day:  # the daily amount changed before the day was begun
            plan["words"] = _next_words(dic, book, vocab, profile, per_day)
            states = {w: "new" for w in plan["words"]}
            changed = True
        due = reviews_due(vocab, set(plan["words"]), now)
        passed = all(s == "learned" for s in states.values()) and due == 0
        if passed and not plan.get("passed"):
            plan["passed"] = today
            changed = True
        if plan.get("passed") and (plan["passed"] < today or advance):
            plan["history"] = (plan.get("history") or [])[-HISTORY:] + [
                {"day": plan["day"], "words": plan["words"], "passed": plan["passed"]}]
            taken = {w for h in plan["history"] for w in h["words"]}
            plan.update(day=plan["day"] + 1, date=today, passed=None,
                        words=_next_words(dic, book, vocab, profile, per_day, skip=taken))
            states = {w: word_state(by_key.get(w)) for w in plan["words"]}
            due = reviews_due(vocab, set(plan["words"]), now)
            passed = False
            changed = True
        if changed:
            data["plan"] = plan
            _write(data)
    left = len(wordbook.remaining(dic, book, vocab, profile))
    learned = sum(1 for s in states.values() if s == "learned")
    title = next(b["bookTitle"] for b in wordbook.BOOKS if b["id"] == book)
    return {
        **base, "ready": True, "book": book, "bookTitle": title, "day": plan["day"],
        "days": plan["day"] + math.ceil(max(0, left - (len(states) - learned)) / max(1, per_day)),
        "words": [{"en": w, "state": s} for w, s in states.items()], "size": len(states), "learned": learned,
        "reviewsDue": due, "passed": bool(plan.get("passed")), "started": plan["date"],
        "behind": plan["date"] < today and not plan.get("passed"),  # an earlier day not finished yet
        "bookLeft": left,
    }


def new_words(plan: dict) -> list[str]:
    """Today's words still to meet for the first time (they become cards in 单词复习)."""
    return [w["en"] for w in plan.get("words", []) if w["state"] == "new"] if plan.get("ready") else []


def saved_new(vocab: list[dict], plan: dict) -> list[dict]:
    """Words saved from videos and articles, not studied yet: their own list, outside the days."""
    mine = {w["en"] for w in plan.get("words", [])}
    return sorted((r for r in vocab if r.get("status", "learning") == "learning" and not r.get("srs")
                   and ledger.key(r["en"]) not in mine), key=lambda r: r.get("added", 0))


def choose(changes: dict, profile: dict) -> None:
    """Set the book and/or the daily number of new words (the latter as 我的目标's newWords amount)."""
    from . import placement

    if "book" in changes:
        wordbook.save_state({"book": changes["book"]})
    if "perDay" in changes:
        try:
            n = int(changes["perDay"])
        except (TypeError, ValueError):
            raise ValueError("每天新词数要是 1 到 40 之间的整数。") from None
        if not 1 <= n <= goals.QUOTA_KEYS["newWords"]:
            raise ValueError("每天新词数要是 1 到 40 之间的整数。")
        quotas = {**(profile.get("quotas") or {}), "newWords": n}
        placement.update_profile({"quotas": quotas})
