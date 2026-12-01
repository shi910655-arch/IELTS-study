"""Phrase-by-phrase Chinese for an offline translation, worked out in code (no extra model).

The API returns each line's phrases with their Chinese; the offline model (local_mt.py) only translates whole
lines. Here every phrase of the English line is given the part of the model's line translation that belongs to it,
so the Chinese under the phrases always agrees with the whole-line translation:

1. Anchors: where a phrase's candidates appear in the line translation. Candidates are the model's in-context
   translation of the phrase (exact, or the runs of characters it shares with the line), the ECDICT senses of its
   words, a table of function words (but → 但/但是…), and English kept as it is (names, numbers).
2. Spans: the strongest anchors are placed first, never two phrases on the same characters. A string found more
   than once goes where it keeps the English order; a second anchor of a phrase joins the first when nothing of
   another phrase lies between.
3. Gaps: a run of leftover characters goes to the one English phrase between its neighbours when they share a
   meaningful character, to a neighbour that so far only matched a pronoun ("they are thriving" = 他们|就会蓬勃发展),
   or a verb complement to the verb before it (创造|出). When it is unclear, the run stays out: the whole-line
   translation is shown under the line anyway.
4. A piece never ends or starts inside a two-character word (a small lexicon from the dictionary's senses).

Measured on 80 held-out subtitle lines whose API phrase pairs served as a reference: about 70% of the English
words (82% of the content phrases) get Chinese, against 15% (28%) with exact matches only. Checked by hand on 100
random phrases, 85 were right; most of the rest had a character too many or too few (人工智能|提供, 记|耳光).
"""
from __future__ import annotations

import re
import threading
from functools import lru_cache

HAN = re.compile(r"[一-鿿]")
PUNCT = set("，。？！；：、—…“”‘’「」『』（）()《》,.?!;:\"' ")
ARTICLES = {"a", "an", "the"}

# function words: the Chinese they usually become (a match must still be found in the line translation)
FUNCTION = {
    "but": ["但是", "但", "可是", "不过", "然而"], "and": ["而且", "并且", "以及", "和", "与", "还", "也", "并", "又"],
    "or": ["或者", "或是", "还是", "或"], "so": ["所以", "因此", "那么", "这么", "如此", "非常"],
    "because": ["因为", "由于"], "if": ["如果", "要是", "假如", "是否"], "when": ["当", "时候", "时", "的时候"],
    "while": ["同时", "而", "当"], "although": ["虽然", "尽管"], "though": ["虽然", "尽管", "不过"],
    "then": ["然后", "接着", "那么", "那"], "also": ["也", "还", "同时"], "just": ["只是", "就", "只", "刚刚", "刚"],
    "not": ["不", "没有", "没"], "n't": ["不", "没有", "没"], "no": ["没有", "不", "没"], "very": ["非常", "很"],
    "really": ["真的", "确实", "真正", "非常", "很"], "now": ["现在", "如今"], "here": ["这里", "这儿"],
    "there": ["那里", "那儿"], "this": ["这个", "这", "此"], "that": ["那个", "那", "这"],
    "these": ["这些"], "those": ["那些"], "what": ["什么", "所"], "how": ["如何", "怎么", "怎样", "多么"],
    "why": ["为什么", "为何"], "who": ["谁"], "where": ["哪里", "在哪"], "which": ["哪个", "哪"],
    "i": ["我"], "me": ["我"], "my": ["我的", "我"], "we": ["我们", "咱们"], "us": ["我们"], "our": ["我们的", "我们"],
    "you": ["你们", "您", "你"], "your": ["你的", "您的", "你们的", "你"], "he": ["他"], "him": ["他"],
    "his": ["他的", "他"], "she": ["她"], "her": ["她的", "她"], "they": ["他们", "她们", "它们", "人们"],
    "them": ["他们", "她们", "它们"], "their": ["他们的", "她们的", "它们的"], "it": ["它", "这"], "its": ["它的"],
    "everyone": ["每个人", "大家", "所有人"], "everything": ["一切", "所有"], "something": ["某些", "一些", "东西"],
    "all": ["所有", "全部", "都", "一切"], "some": ["一些", "有些", "某些"], "many": ["许多", "很多"],
    "more": ["更多", "更"], "most": ["最", "大多数"], "only": ["只有", "只", "仅"], "even": ["甚至", "即使"],
    "with": ["与", "和", "用", "带着"], "without": ["没有", "不用", "无需"], "for": ["为了", "对于", "为"],
    "about": ["关于", "大约", "有关"], "from": ["从", "来自"], "to": ["到", "向", "给"], "in": ["在", "里"],
    "on": ["在", "上"], "at": ["在"], "by": ["通过", "由", "被"], "like": ["就像", "像", "比如", "喜欢"],
    "as": ["作为", "因为", "当"], "than": ["比"], "before": ["之前", "以前"], "after": ["之后", "以后"],
    "well": ["好吧", "嗯", "好"], "yeah": ["是的", "对", "嗯"], "yes": ["是的", "对"], "okay": ["好的", "好"],
    "can": ["可以", "能够", "能", "会"], "could": ["可以", "能够", "能", "可能"], "will": ["将会", "将", "会"],
    "would": ["会", "将"], "should": ["应该", "应当"], "must": ["必须"], "may": ["可能", "也许"],
    "might": ["可能", "也许"], "is": ["是"], "are": ["是"], "was": ["是"], "were": ["是"], "be": ["是", "成为"],
    "have": ["有", "已经"], "has": ["有", "已经"], "had": ["有", "已经"], "do": ["做"], "get": ["得到", "获得"],
    "kind of": ["有点", "有些", "某种"], "sort of": ["有点", "有些"], "you know": ["你知道", "要知道"],
    "i mean": ["我是说", "我的意思是"], "of course": ["当然"], "a lot": ["很多", "许多"],
}
FILLER_EN = {"you know", "i mean", "like", "kind of", "sort of", "well", "so", "um", "uh", "yeah", "okay", "right",
             "a lot", "really", "just", "actually", "basically", "literally", "oh", "ah", "boy", "one", "the one",
             "thing", "the thing", "things", "stuff"}
VAGUE = {"进行", "使得", "具有", "做出", "作出", "加以", "给予", "予以"}  # senses of many verbs: they place nothing
COMPLEMENT = set("了着过出到起上下完好成得")  # after a verb: belongs to the phrase on the left
WEAK_ANCHOR = {"在", "是", "有", "上", "里", "和", "也", "还", "就", "又", "并", "这", "那", "会", "能", "的", "给", "到",
               "向", "为", "比", "被", "由", "用", "好", "对", "嗯", "只", "很", "更", "最", "都", "不", "没", "所", "而"}


def han(s: str) -> int:
    return len(HAN.findall(s))


def tidy(raw: str) -> str:
    text = (raw or "").strip().strip("“”\"'「」").rstrip("。.!！")
    return re.sub(r"…+$", "", text).strip()


def leaked(raw: str, english: str) -> bool:
    return han(raw) > 3 * len(english.split()) + 4 or bool(re.search(r"[，。？！；：]", (raw or "").strip("。")))


_SENSE_SPLIT = re.compile(r"[；;，,、/\n]")
_POS = re.compile(r"^\s*(?:[a-z]+\.\s*)+")
_BRACKETS = re.compile(r"[（(\[【<].*?[）)\]】>]")


@lru_cache(maxsize=50_000)
def senses(word: str, dic) -> tuple[str, ...]:
    """Chinese senses of a word from ECDICT (and of its base form): short, Han only."""
    out: list[str] = []
    for w in dict.fromkeys([word, dic.base_form(word)]):
        row = dic._row(w)
        if not row or not row[2]:
            continue
        for line in row[2].split("\\n") if "\\n" in row[2] else row[2].split("\n"):
            line = _BRACKETS.sub("", _POS.sub("", line))
            for part in _SENSE_SPLIT.split(line):
                part = re.sub(r"[^一-鿿]", "", part)
                if 1 <= len(part) <= 6:
                    out.append(part)
                    if len(part) >= 3 and part.endswith(("的", "地")):
                        out.append(part[:-1])
    return tuple(dict.fromkeys(out))


_lexicon: set[str] = set()
_lexicon_lock = threading.Lock()


def lexicon(dic) -> set[str]:
    """Two-character Chinese words from the senses of the 30,000 most common English words."""
    with _lexicon_lock:
        if not _lexicon:
            _build_lexicon(dic)
    return _lexicon


def _build_lexicon(dic) -> None:
    with dic._lock:
        rows = dic._con.execute("select translation from words where rank > 0 and rank <= 30000").fetchall()
    for (tr,) in rows:
        for part in _SENSE_SPLIT.split(_BRACKETS.sub("", (tr or "").replace("\\n", "\n"))):
            part = re.sub(r"[^一-鿿]", "", _POS.sub("", part))
            if len(part) == 2:
                _lexicon.add(part)
            elif len(part) in (3, 4):  # its two ends ("面部表情": 面部, 表情), never a particle (球队|的)
                _lexicon.update(x for x in (part[:2], part[-2:]) if not set(x) & set("的地得了着过之"))


def inside_word(zh: str, at: int, dic) -> bool:
    """The single character at `at` is part of a two-character word."""
    words = lexicon(dic)
    return (at > 0 and zh[at - 1:at + 1] in words) or (at + 1 < len(zh) and zh[at:at + 2] in words)


def _occurrences(text: str, sub: str) -> list[int]:
    out, at = [], text.find(sub)
    while at >= 0:
        out.append(at)
        at = text.find(sub, at + 1)
    return out


# runs that say nothing about which phrase they belong to
FILLER = {"他们", "我们", "你们", "她们", "它们", "这个", "那个", "这些", "那些", "一个", "一些", "一种", "可以", "已经",
          "就会", "将会", "的是", "是一", "我的", "你的", "他的", "她的", "这样", "那样", "什么", "自己"}


def _shared_runs(a: str, b: str) -> list[tuple[int, int]]:
    """(length, start in b) of the maximal runs of 2+ Han characters that a and b share, longest first."""
    runs = {}
    for i in range(len(a)):
        for j in range(len(b)):
            if (i and j and a[i - 1] == b[j - 1]):
                continue  # not the start of a maximal run
            k = 0
            while i + k < len(a) and j + k < len(b) and a[i + k] == b[j + k] and HAN.match(a[i + k]):
                k += 1
            if k >= 2:
                runs[j] = max(runs.get(j, 0), k)
    return sorted(((k, j) for j, k in runs.items()), reverse=True)


def anchors(text: str, zh: str, phrases, dic) -> list[tuple[float, int, int, int, str]]:
    """(score, phrase index, start, end, kind) for every place a phrase's candidates show up in zh."""
    out = []
    for i, (s, e, content, ctx) in enumerate(phrases):
        english = text[s:e]
        low = english.lower()
        # 1. the phrase's own in-context translation
        c = tidy(ctx)
        words_n = len(english.split())
        if c and han(c) >= 0.7 * han(zh) and words_n < 0.6 * len(text.split()) and han(c) > 2:
            c = ""  # the model translated the whole line
        if c and not leaked(ctx, english):
            hc = han(c)
            places = _occurrences(zh, c) if hc >= 1 else []
            if places and (hc >= 2 or len(places) == 1):
                for at in places:
                    out.append((3.0 + hc / (len(places)), i, at, at + len(c), "ctx"))
            elif hc >= 2:
                for k, at in _shared_runs(c, zh):
                    run = zh[at:at + k]
                    if run in FILLER or run in VAGUE or k / hc < 0.25:
                        continue
                    many = len(_occurrences(zh, run))
                    out.append((0.8 + 1.5 * k / hc + 0.2 * k - 0.4 * (many - 1), i, at, at + k, "ctx~"))
        # 2. function words and two-word expressions
        if low in FUNCTION:
            for cand in FUNCTION[low]:
                for at in _occurrences(zh, cand):
                    # a lone 是 / 在 / 和 is everywhere: too weak to place a phrase by itself (score under 0.6)
                    out.append((0.6 + 0.3 * len(cand) - (0.4 if cand in WEAK_ANCHOR else 0), i, at, at + len(cand), "fn"))
        # 3. dictionary senses of each word
        words = re.findall(r"[A-Za-z]+(?:'[a-z]+)?", english)
        for w in words:
            lw = w.lower()
            if lw in ARTICLES:
                continue
            if len(words) > 1 and lw in FUNCTION:
                for cand in FUNCTION[lw]:
                    if cand in WEAK_ANCHOR:
                        continue
                    for at in _occurrences(zh, cand):
                        out.append((0.5 + 0.2 * len(cand), i, at, at + len(cand), "fn"))
            if (lw in FUNCTION and lw not in ("like", "well", "get", "kind")) or lw in FILLER_EN:
                continue  # "actually" lists 现在 among its senses
            for cand in senses(lw, dic):
                if (len(cand) == 1 and cand in WEAK_ANCHOR) or cand in VAGUE:
                    continue
                places = _occurrences(zh, cand)
                if not places:
                    continue
                for at in places:
                    if len(cand) == 1 and inside_word(zh, at, dic):
                        continue
                    out.append((1.0 + 0.5 * len(cand) - 0.3 * (len(places) - 1), i, at, at + len(cand), "dict"))
        # English left as it is in the Chinese (names, numbers, acronyms)
        for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9.\-]*", english):
            if len(w) >= 2 and w.lower() not in ARTICLES:
                for m in re.finditer(re.escape(w), zh, re.I):
                    out.append((2.5, i, m.start(), m.end(), "same"))
    return out


def clauses(zh: str) -> list[int]:
    """The clause number of each character (punctuation separates clauses)."""
    n, out = 0, []
    for ch in zh:
        if ch in "，。？！；：—…":
            n += 1
            out.append(-1)
        else:
            out.append(n)
    return out


def align(text: str, zh: str, phrases, dic) -> list[dict]:
    """[{"s", "e", "zh"}] for the phrases that got Chinese. `phrases`: (start, end, has content, the model's
    in-context translation or None) for each phrase of `text` (pairs.phrases), in order; `dic`: the Dictionary."""
    owner = [-1] * len(zh)
    cl = clauses(zh)
    spans: dict[int, list[int]] = {}

    def free(a, b, i):
        return all(owner[k] in (-1, i) for k in range(a, b))

    sure = set()  # characters an exact match of the phrase's own translation placed

    def take(a, b, i):
        for k in range(a, b):
            if zh[k] not in PUNCT:
                owner[k] = i
        lo, hi = spans.get(i, [a, b])
        spans[i] = [min(lo, a), max(hi, b)]

    found = anchors(text, zh, phrases, dic)
    found.sort(key=lambda x: (-(x[0] - (0.5 if len(_occurrences(zh, zh[x[2]:x[3]])) > 1 else 0)), x[1]))
    second = []  # more anchors of a phrase already placed: joined once every phrase has its first place
    for score, i, a, b, kind in found:
        if score < 0.6 or not free(a, b, i):
            continue
        if i in spans:
            second.append((score, i, a, b, kind))
            continue
        else:
            # an anchor must keep the English order with the phrases already placed, unless it is strong
            ambiguous = len(_occurrences(zh, zh[a:b])) > 1
            order_ok = True
            for j, (lo, hi) in spans.items():
                if (j < i and lo >= b and cl[lo] == cl[a]) or (j > i and hi <= a and cl[hi - 1] == cl[a]):
                    order_ok = False
            if not order_ok and (ambiguous or score < 1.5):
                continue
            take(a, b, i)
            if kind == "ctx":
                sure.update(range(a, b))

    for score, i, a, b, kind in second:  # join only when nothing of another phrase lies between
        lo, hi = spans[i]
        na, nb = min(lo, a), max(hi, b)
        if not free(na, nb, i) or cl[a] != cl[lo] or nb - na > 4 * len(text[phrases[i][0]:phrases[i][1]].split()) + 6:
            continue
        take(na, nb, i)

    # phrases with a meaning of their own that only found a pronoun or a function word so far: they may grow
    content_anchor = {i for score, i, a, b, kind in found if kind != "fn" and i in spans and owner[a] == i}
    open_ = {i for i in spans if phrases[i][2] and i not in content_anchor}

    def nearest(k, step, same_clause):
        k += step
        while 0 <= k < len(zh):
            if zh[k] in PUNCT:
                if same_clause and zh[k] in "，。？！；：—…":
                    return -1
                k += step
                continue
            if owner[k] != -1:
                return owner[k]
            k += step
        return -1

    def related(i, run):
        """The run shares a character with the phrase's own translation, or two in a row with a sense of its words."""
        s_, e_, _, ctx = phrases[i]
        own = tidy(ctx) if ctx and not leaked(ctx, text[s_:e_]) else ""
        if any(ch in own and ch not in WEAK_ANCHOR and HAN.match(ch) for ch in run):
            return True
        pairs_ = {run[k:k + 2] for k in range(len(run) - 1)}
        return any(p in sense for w in re.findall(r"[A-Za-z]+", text[s_:e_]) for sense in senses(w.lower(), dic)
                   for p in pairs_)

    k = 0
    while k < len(zh):
        if owner[k] != -1 or zh[k] in PUNCT:
            k += 1
            continue
        a = k
        while k < len(zh) and owner[k] == -1 and zh[k] not in PUNCT:
            k += 1
        b = k
        run = zh[a:b]
        left, right = nearest(a, -1, True), nearest(b - 1, 1, True)
        lx, rx = nearest(a, -1, False), nearest(b - 1, 1, False)
        lo_i = lx if lx != -1 else -1
        hi_i = rx if rx != -1 else len(phrases)
        if left == -1 and right == -1 and (lx == -1 or rx == -1):
            continue  # a clause of its own at the edge of the line ("如今，"): no English of its own

        def size(i):
            return 3 * len(text[phrases[i][0]:phrases[i][1]].split()) + 4

        def fits(i):
            lo, hi = spans[i]
            return max(hi, b) - min(lo, a) <= size(i)

        # English phrases between the two neighbours that have nothing yet (fillers never take a run)
        between = [i for i in range(lo_i + 1, hi_i) if lo_i < hi_i and i not in spans and phrases[i][2]
                   and text[phrases[i][0]:phrases[i][1]].lower() not in FILLER_EN]
        if len(between) == 1:
            if b - a <= size(between[0]) and len(run) >= 2 and related(between[0], run):
                take(a, b, between[0])
            continue
        if between:
            continue  # several phrases could own it: the whole-line translation still shows it
        # otherwise a neighbour with its own meaning grows into the run, when that is clear
        if left != -1 and run[0] in COMPLEMENT and phrases[left][2] and fits(left):
            take(a, b, left)  # 创造|出, 发展|得很好
        elif left in open_ and fits(left) and related(left, run):
            take(a, b, left)
        elif right in open_ and fits(right) and related(right, run):
            take(a, b, right)
        elif len(run) == 2 and right != -1 and phrases[right][2] and right not in open_ and fits(right) \
                and run[-1] == "的":
            take(a, b, right)  # 更多|的|价值: a modifier joins the noun after it

    words = lexicon(dic)
    for i in list(spans):
        idx = [k for k in range(len(zh)) if owner[k] == i]
        if not idx:
            continue
        first, last = idx[0], idx[-1]
        if last + 1 < len(zh) and owner[last + 1] != i and zh[last:last + 2] in words and len(idx) > 1 \
                and zh[last - 1:last + 1] not in words and last not in sure:
            owner[last] = -1  # "负责招聘工|程师": 工 belongs to the next word
        if first > 0 and owner[first - 1] != i and zh[first - 1:first + 1] in words and len(idx) > 1 \
                and zh[first:first + 2] not in words and first not in sure:
            owner[first] = -1

    out = []
    for i, (lo, hi) in sorted(spans.items()):
        piece = "".join(ch for k, ch in enumerate(zh[lo:hi], lo) if owner[k] == i)
        piece = piece.strip("".join(PUNCT)).lstrip("的地得")
        if piece and han(piece) + len(re.findall(r"[A-Za-z0-9]", piece)) > 0:
            out.append({"s": phrases[i][0], "e": phrases[i][1], "zh": piece})
    return out
