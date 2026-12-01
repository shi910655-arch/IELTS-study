"""我的目标: the one place that decides today's amounts and which words get marked.

The state lives in profile.json (see placement): current band and tested vocabulary, target band, exam date,
the stage ("auto", or a stage id chosen by hand) and per-item overrides of the daily amounts. plan.STAGES is
the table of what each stage recommends. Every page that shows or uses a daily amount or the marking range
gets it from today(), so the numbers agree everywhere.
"""
from __future__ import annotations

import math
import time
from datetime import date, datetime

from . import plan
from .placement import BAND_VOCAB, load_profile

# daily amounts that can be adjusted one by one, with the largest value accepted
QUOTA_KEYS = {"newWords": plan.MAX_NEW_PER_DAY, "listenMin": 240, "dictation": 200, "readMin": 240, "quiz": 10,
              "shadow": 200, "speak": 20, "essays": 14}  # essays: per week
STAGE_IDS = [s["id"] for s in plan.STAGES]
CAN_SKIP = {"quiz", "shadow", "speak", "essays"}  # 0 takes the item out of today's plan


def _days_left(profile: dict, now: float) -> int | None:
    if not profile.get("examDate"):
        return None
    try:
        exam = date.fromisoformat(profile["examDate"])
    except ValueError:
        return None
    return (exam - datetime.fromtimestamp(now).date()).days


def stage(profile: dict) -> tuple[dict, str]:
    """(the stage in use, "auto" or "manual"). Auto: from the current band, as the study plan always did."""
    chosen = profile.get("stage")
    if chosen in STAGE_IDS:
        return next(s for s in plan.STAGES if s["id"] == chosen), "manual"
    return plan.stage_for(profile.get("current")), "auto"


def new_words(profile: dict, stage_info: dict, now: float | None = None) -> dict:
    """Daily new words: the stage default, or what the exam date requires (capped at MAX_NEW_PER_DAY)."""
    now = time.time() if now is None else now
    current_vocab = profile.get("vocabSize")
    if current_vocab is None and profile.get("current") is not None:
        current_vocab = BAND_VOCAB.get(profile["current"])
    target = profile.get("target")
    gap = max(0, BAND_VOCAB[target] - current_vocab) if target is not None and current_vocab is not None else None
    days_left = _days_left(profile, now)
    count = stage_info["newWords"]
    if gap is not None and days_left is not None and days_left > 0:
        count = max(count, math.ceil(gap / days_left))
    return {"count": min(plan.MAX_NEW_PER_DAY, count), "gap": gap, "daysLeft": days_left,
            "needed": math.ceil(gap / days_left) if gap and days_left and days_left > 0 else None,
            "daysAtThisPace": math.ceil(gap / count) if gap else None}


def mark_range(profile: dict) -> dict:
    """Words worth marking lie between what you already know and a little beyond your target:
    lo = your vocabulary (tested, or typical for your current band), hi = typical for the target band + 20%."""
    current = profile.get("current")
    current = 5.5 if current is None else current
    target = profile.get("target")
    target = min(9, current + 1.5) if target is None else target
    lo = profile.get("vocabSize") or BAND_VOCAB.get(current, 3500)
    hi = max(BAND_VOCAB.get(target, lo) * 1.2, lo + 1500)
    return {"lo": lo, "hi": round(hi), "perCue": 3 if current < 5 else 2, "current": current, "target": target}


def clean_overrides(value) -> dict:
    """Keep only known items with a whole number in range; anything else means "use the recommendation"."""
    out = {}
    if not isinstance(value, dict):
        return out
    for key, top in QUOTA_KEYS.items():
        v = value.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and (0 if key in CAN_SKIP else 1) <= v <= top:
            out[key] = int(v)
    return out


def today(profile: dict | None = None, now: float | None = None) -> dict:
    """Everything a page needs about the goal: the stage and why, today's amounts, and the marking range."""
    profile = load_profile() if profile is None else profile
    now = time.time() if now is None else now
    used, mode = stage(profile)
    auto = plan.stage_for(profile.get("current"))
    words = new_words(profile, used, now)
    recommended = {"newWords": words["count"], **{k: used[k] for k in QUOTA_KEYS if k != "newWords"}}
    overrides = clean_overrides(profile.get("quotas"))
    current, target = profile.get("current"), profile.get("target")
    return {
        "stage": used, "stageMode": mode, "autoStage": auto["id"], "stages": plan.STAGES,
        "reason": {"current": current, "target": target,
                   "bandGap": round(target - current, 1) if current is not None and target is not None else None,
                   "daysLeft": words["daysLeft"], "examDate": profile.get("examDate")},
        "quota": {**recommended, **overrides}, "recommended": recommended, "overrides": overrides,
        "newWords": words, "markRange": mark_range(profile),
    }


def new_per_day(profile: dict | None = None, now: float | None = None) -> int:
    """Today's new-word limit, the same number on every page."""
    return today(profile, now)["quota"]["newWords"]


# ------------------------------------------------------------------ the four skills
# IELTS scores listening, reading, writing and speaking separately; the overall band is their average. Each skill
# may have its own current and target band (profile["skills"]); a skill without one follows the overall band.
SKILLS = [("listening", "听力", "/listening"), ("reading", "阅读", "/reading"), ("speaking", "口语", "/speaking"),
          ("writing", "写作", "/writing")]
SKILL_IDS = [s[0] for s in SKILLS]


def ielts_overall(bands: list[float]) -> float:
    """The official rounding: the mean to the nearest half band, .25 and .75 rounding up (6.25 → 6.5, 6.75 → 7)."""
    mean = sum(bands) / len(bands)
    return math.floor(mean * 2 + 0.5) / 2


def effective(profile: dict, field: str) -> dict[str, float | None]:
    """Each skill's current or target band: its own, else the overall one."""
    own = profile.get("skills") or {}
    out = {}
    for s in SKILL_IDS:
        value = (own.get(s) or {}).get(field)
        out[s] = value if value is not None else profile.get(field)
    return out


def _half(value: float) -> float:
    return math.floor(value * 2 + 0.5) / 2


def practice_estimates() -> dict[str, dict]:
    """A rough band per skill from recent practice (the last three scored tries): reading questions, and essays
    and speaking answers marked by the API. Listening has no band-scored practice."""
    from . import quiz, reading, speaking, writing

    out = {}
    tries = []
    for a in reading.list_articles():
        attempt = quiz.load_attempt(a["id"])
        if attempt and attempt.get("band") is not None:
            tries.append((attempt.get("at", 0), attempt["band"]))
    essays = [(e["at"], e["overall"]) for e in writing.history() if e.get("overall") is not None]
    answers = [(h.get("at", 0), (h.get("result") or {}).get("overall")) for h in speaking.history("test", 300)]
    for skill, scored, source in (("reading", tries, "阅读题"), ("writing", essays, "作文批改"),
                                  ("speaking", [x for x in answers if x[1] is not None], "口语模考")):
        last = [b for _, b in sorted(scored)[-3:]]
        if last:
            out[skill] = {"band": _half(sum(last) / len(last)), "count": len(last), "source": source}
    return out


def skill_view(profile: dict) -> dict:
    """The four skills for 我的目标: current, target, the gap, and an estimate from practice; the one with the
    largest gap first in `focus`."""
    current, target = effective(profile, "current"), effective(profile, "target")
    own = profile.get("skills") or {}
    estimates = practice_estimates()
    rows = []
    for skill, label, href in SKILLS:
        c, t = current[skill], target[skill]
        rows.append({"id": skill, "label": label, "href": href, "current": c, "target": t,
                     "gap": round(t - c, 1) if c is not None and t is not None else None,
                     "own": {k: (own.get(skill) or {}).get(k) is not None for k in ("current", "target")},
                     "estimate": estimates.get(skill)})
    gaps = sorted((r for r in rows if r["gap"] is not None and r["gap"] > 0), key=lambda r: -r["gap"])
    if len(gaps) > 1 and gaps[0]["gap"] == gaps[1]["gap"]:
        gaps = []  # no single skill is furthest behind
    known_c = [current[s] for s in SKILL_IDS if current[s] is not None]
    known_t = [target[s] for s in SKILL_IDS if target[s] is not None]
    return {"skills": rows,
            "overall": {"current": ielts_overall(known_c) if len(known_c) == 4 else profile.get("current"),
                        "target": ielts_overall(known_t) if len(known_t) == 4 else profile.get("target")},
            "focus": max(gaps, key=lambda r: r["gap"])["id"] if gaps else None}
