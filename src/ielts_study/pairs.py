"""Phrase-by-phrase Chinese from the offline model, only where it is sure (the enhanced model, Chinese only).

The API returns each line's phrases with their Chinese. Asked for that, the local model (local_mt.py) only
translates the whole line, so the phrases are found here instead:

1. spaCy splits the line into phrases: subject + verb group, preposition + noun phrase, and so on.
2. Each phrase with real content (a noun, adjective, number or a verb with its own meaning) is translated by the
   model with the whole line as context.
3. A phrase is kept only when that translation appears, word for word and once, in the model's translation of
   the whole line. The Chinese shown is then part of the sentence translation, so the two always agree.

Everything else stays blank: function words, and every phrase the line's translation does not contain. Such
cues carry "segPartial": the page shows the phrases it has and still shows the whole-line translation.
Measured on 80 held-out subtitle lines (scored by hand): about 97% of the phrases shown were right, and about
a third of the content phrases got Chinese. The rest of a line keeps the whole-sentence translation only.
"""
from __future__ import annotations

import re

from . import languages, local_mt

HAN = re.compile(r"[一-鿿]")
WEAK_VERBS = {"be", "have", "do", "get", "go", "make", "take", "let", "say", "will", "would", "can", "could",
              "should", "may", "might", "must", "shall"}
OBJECT_PRONOUNS = {"me", "you", "him", "her", "it", "us", "them"}
IDIOMS = {("you", "know"), ("i", "mean"), ("kind", "of"), ("sort", "of"), ("of", "course"), ("as", "well"),
          ("at", "least"), ("a", "lot"), ("in", "fact"), ("so", "that"), ("such", "as")}
ONE_PHRASE = re.compile(r"[一-鿿0-9A-Za-z·]+")  # "这样的安排/设置" is two answers, not one phrase


def available(lang: str) -> bool:
    return languages.is_chinese(lang) and local_mt.ready()


def _words(doc) -> list[tuple[int, int]]:
    """Token ranges that are one written word: contractions and hyphenated words stay whole ("they're")."""
    out: list[tuple[int, int]] = []
    for t in doc:
        if t.is_space:
            continue
        glued = out and t.i > 0 and not doc[t.i - 1].whitespace_ and not doc[t.i - 1].is_punct and not t.is_punct
        out.append((out.pop()[0], t.i) if glued else (t.i, t.i))
    return out


def phrases(doc) -> list[tuple[int, int, bool]]:
    """(start, end, has content) character spans of the phrases of a parsed line."""
    ws = _words(doc)
    low = [doc[a].lower_ for a, _ in ws]
    kind = []
    for a, b in ws:
        if doc[a].is_punct:
            kind.append("P")
        elif any(doc[k].pos_ in ("VERB", "AUX") for k in range(a, b + 1)) or doc[a].dep_ in ("neg", "prt"):
            kind.append("V")
        else:
            kind.append("O")
    noun_phrase = {}
    for nc in doc.noun_chunks:
        for k in range(nc.start, nc.end):
            noun_phrase[k] = nc.end - 1
    groups, i = [], 0
    while i < len(ws):
        if kind[i] == "P":
            i += 1
            continue
        start, t = i, doc[ws[i][0]]
        if i + 1 < len(ws) and (low[i], low[i + 1]) in IDIOMS:
            groups.append((start, i + 1))
            i += 2
            continue
        verb_ahead = i + 1 < len(ws) and kind[i + 1] == "V"
        if kind[i] == "V" or (t.pos_ == "PRON" and t.dep_ in ("nsubj", "nsubjpass") and verb_ahead) \
                or (t.lower_ == "to" and verb_ahead):
            j = i if kind[i] == "V" else i + 1
            while j + 1 < len(ws) and kind[j + 1] == "V":
                j += 1
            if j + 1 < len(ws) and low[j + 1] in OBJECT_PRONOUNS and kind[j + 1] == "O":
                j += 1
            groups.append((start, j))
            i = j + 1
            continue
        first = ws[i][0]
        if first in noun_phrase or (t.pos_ == "ADP" and i + 1 < len(ws) and ws[i + 1][0] in noun_phrase):
            last = noun_phrase[first] if first in noun_phrase else noun_phrase[ws[i + 1][0]]
            j = i
            while j + 1 < len(ws) and ws[j + 1][1] <= last:
                j += 1
            # "of" / "about" + another noun phrase belongs to it ("the importance of human judgment")
            if j + 2 < len(ws) and low[j + 1] in ("of", "about") and ws[j + 2][0] in noun_phrase \
                    and doc[ws[start][0]].pos_ != "PRON":
                last = noun_phrase[ws[j + 2][0]]
                j += 1
                while j + 1 < len(ws) and ws[j + 1][1] <= last:
                    j += 1
            groups.append((start, j))
            i = j + 1
            continue
        groups.append((start, i))
        i += 1
    out = []
    for a, b in groups:
        tokens = doc[ws[a][0]:ws[b][1] + 1]
        content = any(x.pos_ in ("NOUN", "PROPN", "ADJ", "NUM")
                      or (x.pos_ == "VERB" and x.lemma_.lower() not in WEAK_VERBS) for x in tokens)
        out.append((tokens[0].idx, tokens[-1].idx + len(tokens[-1].text), content))
    return out


def _tidy(text: str) -> str:
    text = text.strip().strip("“”\"'「」").rstrip("。.!！")
    return re.sub(r"…+$", "", text).strip()


def _leaked(raw: str, english: str) -> bool:
    """The model translated the whole context line instead of the phrase."""
    han = len(HAN.findall(raw))
    return han > 3 * len(english.split()) + 4 or bool(re.search(r"[，。？！；：]", raw.strip("。")))


def match(sentence_zh: str, found: list[tuple[int, int, str, str]]) -> list[dict]:
    """[{"s", "e", "zh"}] from (start, end, English, model's translation of the phrase in context)."""
    total = len(HAN.findall(sentence_zh))
    claimed = []
    for s, e, english, raw in found:
        zh = _tidy(raw)
        n = len(HAN.findall(zh))
        if _leaked(raw, english) or n < 2 or not ONE_PHRASE.fullmatch(zh):
            continue  # one character turns up anywhere by chance
        if sentence_zh.count(zh) != 1 or n > 0.6 * total:
            continue
        at = sentence_zh.index(zh)
        claimed.append({"s": s, "e": e, "zh": zh, "at": at, "end": at + len(zh)})
    claimed.sort(key=lambda c: -(c["e"] - c["s"]))  # the longer English phrase keeps characters both want
    kept = []
    for c in claimed:
        if all(c["end"] <= k["at"] or c["at"] >= k["end"] for k in kept):
            kept.append(c)
    return [{"s": c["s"], "e": c["e"], "zh": c["zh"]} for c in sorted(kept, key=lambda c: c["s"])]


def fill(cues: list[dict], lang: str, progress=None, log=lambda msg: None) -> int:
    """Give cues with a sentence translation their sure phrase pairs (seg + segPartial). Returns how many got some."""
    from .annotate import nlp

    work = [c for c in cues if c.get("zh") and not c.get("zhLow")]
    if not work:
        return 0
    log(f"本地模型对照短语：{len(work)} 句…")
    jobs = []  # (cue, start, end, English)
    for c, doc in zip(work, nlp().pipe([c["text"] for c in work], batch_size=64)):
        jobs += [(c, s, e, c["text"][s:e]) for s, e, content in phrases(doc) if content]
    raw = local_mt.translate_phrases([(c["text"], english) for c, _, _, english in jobs], lang, progress)
    by_cue: dict[int, list] = {}
    for (c, s, e, english), zh in zip(jobs, raw):
        by_cue.setdefault(id(c), []).append((s, e, english, zh))
    paired = 0
    for c in work:
        seg = match(c["zh"], by_cue.get(id(c), []))
        if seg:
            c["seg"], c["segPartial"] = seg, True
            paired += 1
    return paired
