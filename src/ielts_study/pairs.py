"""Phrase-by-phrase Chinese for offline translations (the enhanced model, Chinese only).

The API returns each line's phrases with their Chinese. The local model (local_mt.py) only translates whole lines,
so here:

1. spaCy splits the line into phrases: subject + verb group, preposition + noun phrase, and so on (phrases()).
2. Each phrase with real content (a noun, adjective, number or a verb with its own meaning) is translated by the
   model with the whole line as context.
3. phrase_align.py gives each phrase the part of the line translation that belongs to it, using those
   translations, the dictionary and a table of function words. A phrase it can't place stays blank.

Such cues carry "segPartial": the page shows the phrases' Chinese and still shows the whole-line translation.
Measured on 80 held-out lines: about 70% of the words get Chinese; 85 of 100 random phrases checked by hand were
right (see phrase_align.py).
"""
from __future__ import annotations

from . import languages, local_mt

WEAK_VERBS = {"be", "have", "do", "get", "go", "make", "take", "let", "say", "will", "would", "can", "could",
              "should", "may", "might", "must", "shall"}
# adverbs that say little on their own (they get no Chinese of their own); "frankly", "largely" do
PLAIN_ADVERBS = {"so", "very", "really", "just", "also", "too", "then", "now", "here", "there", "not", "n't", "even",
                 "only", "still", "already", "again", "ever", "never", "well", "actually", "basically", "literally",
                 "maybe", "perhaps", "how", "when", "where", "why", "as", "more", "most", "much", "less", "quite",
                 "pretty", "kind", "sort", "like", "right", "back", "out", "up", "down", "away", "yet", "else"}
OBJECT_PRONOUNS = {"me", "you", "him", "her", "it", "us", "them"}
IDIOMS = {("you", "know"), ("i", "mean"), ("kind", "of"), ("sort", "of"), ("of", "course"), ("as", "well"),
          ("at", "least"), ("a", "lot"), ("in", "fact"), ("so", "that"), ("such", "as")}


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
                      or (x.pos_ == "VERB" and x.lemma_.lower() not in WEAK_VERBS)
                      or (x.pos_ == "ADV" and x.lower_ not in PLAIN_ADVERBS) for x in tokens)
        out.append((tokens[0].idx, tokens[-1].idx + len(tokens[-1].text), content))
    return out


def _dictionary():
    """The server's dictionary (wordbook keeps it), or a new one outside the server."""
    from . import wordbook

    if wordbook._dic is not None:
        return wordbook._dic
    from .dictionary import Dictionary

    return Dictionary(log=lambda *a: None)


def fill(cues: list[dict], lang: str, progress=None, log=lambda msg: None) -> int:
    """Give cues with a sentence translation their phrase pairs (seg + segPartial). Returns how many got some."""
    from . import phrase_align
    from .annotate import nlp

    work = [c for c in cues if c.get("zh") and not c.get("zhLow")]
    if not work:
        return 0
    log(f"本地模型对照短语：{len(work)} 句…")
    lines = []  # (cue, [(start, end, has content)])
    for c, doc in zip(work, nlp().pipe([c["text"] for c in work], batch_size=64)):
        lines.append((c, phrases(doc)))
    jobs = [(c["text"], c["text"][s:e]) for c, found in lines for s, e, content in found if content]
    raw = iter(local_mt.translate_phrases(jobs, lang, progress))
    dic = _dictionary()
    paired = 0
    for c, found in lines:
        with_ctx = [(s, e, content, next(raw) if content else None) for s, e, content in found]
        seg = phrase_align.align(c["text"], c["zh"], with_ctx, dic)
        if seg:
            c["seg"], c["segPartial"] = seg, True
            paired += 1
    return paired
