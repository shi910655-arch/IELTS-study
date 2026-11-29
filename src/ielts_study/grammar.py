"""Offline grammar checks for learners' English (no API, every computer).

spaCy parses each sentence; hand-written rules then look for the errors Chinese-speaking IELTS candidates make
most often (agreement, singular/plural, verb forms, tense in if/when clauses, doubled conjunctions, double
comparatives, a/an, fixed word combinations). Every rule is narrow on purpose: telling a learner that correct
English is wrong does more harm than missing a mistake, so a rule only fires when the parse leaves no doubt.
Each finding carries its error type and a written explanation, in Chinese or English.

grammar_range() counts the sentence structures an essay uses (passives, relative clauses, conditionals...), for
the "range" half of Grammatical Range and Accuracy.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import sqlite3
import threading
import time
from functools import lru_cache

from . import annotate, languages
from .config import LIBRARY_DIR

TYPES = {
    "agreement": ("主谓一致", "Subject–verb agreement"),
    "number": ("名词单复数", "Singular and plural"),
    "verb": ("动词形式", "Verb forms"),
    "tense": ("时态", "Tense"),
    "conjunction": ("连词", "Linking words"),
    "comparison": ("比较级", "Comparatives"),
    "article": ("冠词", "Articles"),
    "collocation": ("固定搭配", "Word combinations"),
    "repeat": ("重复用词", "Repeated words"),
}

# ------------------------------------------------------------------ word forms

IRREGULAR = """arise arose arisen|awake awoke awoken|be was been|bear bore borne|beat beat beaten|become became become
begin began begun|bend bent bent|bet bet bet|bite bit bitten|bleed bled bled|blow blew blown|break broke broken
breed bred bred|bring brought brought|build built built|buy bought bought|catch caught caught|choose chose chosen
come came come|cost cost cost|cut cut cut|deal dealt dealt|dig dug dug|do did done|draw drew drawn|drink drank drunk
drive drove driven|eat ate eaten|fall fell fallen|feed fed fed|feel felt felt|fight fought fought|find found found
flee fled fled|fly flew flown|forbid forbade forbidden|forget forgot forgotten|forgive forgave forgiven
freeze froze frozen|get got got|give gave given|go went gone|grow grew grown|hang hung hung|have had had|hear heard heard
hide hid hidden|hit hit hit|hold held held|hurt hurt hurt|keep kept kept|know knew known|lead led led|leave left left
lend lent lent|let let let|lose lost lost|make made made|mean meant meant|meet met met|mistake mistook mistaken
overcome overcame overcome|pay paid paid|put put put|quit quit quit|read read read|ride rode ridden|ring rang rung
rise rose risen|run ran run|say said said|see saw seen|seek sought sought|sell sold sold|send sent sent|set set set
shake shook shaken|shoot shot shot|show showed shown|shrink shrank shrunk|shut shut shut|sing sang sung|sink sank sunk
sit sat sat|sleep slept slept|slide slid slid|speak spoke spoken|spend spent spent|spread spread spread
stand stood stood|steal stole stolen|stick stuck stuck|strike struck struck|swear swore sworn|sweep swept swept
swim swam swum|swing swung swung|take took taken|teach taught taught|tear tore torn|tell told told
think thought thought|throw threw thrown|understand understood understood|undergo underwent undergone
undertake undertook undertaken|wake woke woken|wear wore worn|win won won|withdraw withdrew withdrawn|write wrote written"""
_IRR = [line.split() for line in re.split(r"[|\n]", IRREGULAR)]
PAST = {b: p for b, p, _ in _IRR}
PARTICIPLE = {b: pp for b, _, pp in _IRR}
PAST_BASE = {p: b for b, p, _ in _IRR}
# past forms that are never the participle ("have went"): -> base
PAST_ONLY = {p: b for b, p, pp in _IRR if p != pp and p not in PARTICIPLE and b != "be" and p != "fell"}
# of those, verbs that take an object, so "was took" must be a passive with the wrong form
TRANSITIVE_PAST = {"took", "wrote", "ate", "gave", "broke", "chose", "stole", "drove", "spoke", "threw", "drew", "saw",
                   "did", "knew", "forgot", "hid", "shook", "tore", "wore", "forbade", "forgave", "mistook", "undertook",
                   "withdrew", "bit", "blew", "froze", "rode", "sang", "shrank", "strike"}
DOUBLE = {"prefer", "occur", "refer", "admit", "commit", "permit", "control", "regret", "transfer", "travel", "submit",
          "begin", "forget", "equip", "omit", "upset", "patrol", "compel", "expel", "propel", "excel"}
VOWELS = "aeiou"


_db = {"con": None}
_db_lock = threading.Lock()


@lru_cache(maxsize=50_000)
def _entry(word: str) -> str | None:
    """ECDICT's exchange field for a word ('' when it has none), None when the word isn't in the dictionary, or
    '?' when the dictionary isn't installed yet (then every word counts as known)."""
    from .dictionary import DB_PATH

    with _db_lock:
        if _db["con"] is None:
            if not DB_PATH.exists():
                return "?"
            _db["con"] = sqlite3.connect(DB_PATH, check_same_thread=False)
        row = _db["con"].execute("select exchange from words where word = ?", (word,)).fetchone()
    return None if row is None else (row[0] or "")


# common misspellings that ECDICT happens to list as words
MISSPELT = {"alot", "thy", "dont", "doesnt", "didnt", "cant", "wont", "isnt", "im", "ive", "thier", "wich", "becouse",
            "nowdays", "nt", "u", "ur", "wanna", "gonna", "alright"}


def known(word: str) -> bool:
    """A real English word (misspellings like "developped" aren't in the dictionary, so no rule guesses at them)."""
    if word.lower() in MISSPELT:
        return False
    return not word.isalpha() or _entry(word.lower()) is not None or _entry(word) is not None


def _exchange(base: str, code: str) -> str | None:
    """A form from ECDICT: 3 (third person), p (past), d (participle), i (-ing), s (plural)."""
    entry = _entry(base) or ""
    for part in entry.split("/"):
        if part.startswith(code + ":"):
            form = part[len(code) + 1:]
            return form if form.isalpha() else None
    return None


def _double(base: str) -> bool:
    if base in DOUBLE:
        return True
    return (len(base) <= 4 and len(base) >= 3 and base[-1] not in VOWELS + "wxy" and base[-2] in VOWELS
            and base[-3] not in VOWELS and sum(c in VOWELS for c in base) == 1)


def third_person(base: str) -> str:
    special = {"be": "is", "have": "has", "do": "does", "go": "goes"}
    if base in special:
        return special[base]
    if _exchange(base, "3"):
        return _exchange(base, "3")
    if re.search(r"(s|x|z|ch|sh|o)$", base):
        return base + "es"
    if re.search(r"[^aeiou]y$", base):
        return base[:-1] + "ies"
    return base + "s"


def past(base: str) -> str:
    if base in PAST:
        return PAST[base]
    if _exchange(base, "p"):
        return _exchange(base, "p")
    if base.endswith("e"):
        return base + "d"
    if re.search(r"[^aeiou]y$", base):
        return base[:-1] + "ied"
    return base + (base[-1] if _double(base) else "") + "ed"


def participle(base: str) -> str:
    return PARTICIPLE.get(base) or _exchange(base, "d") or past(base)


def gerund(base: str) -> str:
    if _exchange(base, "i"):
        return _exchange(base, "i")
    if base.endswith("ie"):
        return base[:-2] + "ying"
    if base.endswith("e") and not base.endswith(("ee", "ye", "oe")) and base != "be":
        return base[:-1] + "ing"
    return base + (base[-1] if _double(base) else "") + "ing"


IRREGULAR_PLURAL = {"child": "children", "person": "people", "man": "men", "woman": "women", "foot": "feet",
                    "tooth": "teeth", "mouse": "mice", "analysis": "analyses", "crisis": "crises", "thesis": "theses",
                    "phenomenon": "phenomena", "criterion": "criteria", "life": "lives", "wife": "wives",
                    "knife": "knives", "leaf": "leaves", "half": "halves", "shelf": "shelves", "wolf": "wolves",
                    "thief": "thieves", "hero": "heroes", "potato": "potatoes", "tomato": "tomatoes", "costumer": "costumers"}


def plural(noun: str) -> str:
    if noun in IRREGULAR_PLURAL:
        return IRREGULAR_PLURAL[noun]
    if _exchange(noun, "s"):
        return _exchange(noun, "s")
    if re.search(r"(s|x|z|ch|sh)$", noun):
        return noun + "es"
    if re.search(r"[^aeiou]y$", noun):
        return noun[:-1] + "ies"
    return noun + "s"


# nouns that end in -s but are singular, and nouns whose singular and plural are the same
SINGULAR_S = {"news", "means", "series", "species", "mathematics", "maths", "physics", "economics", "politics",
              "athletics", "gymnastics", "ethics", "statistics", "crossroads", "headquarters", "measles", "billiards",
              "diabetes", "aerobics", "electronics", "linguistics", "logistics", "genetics", "lens", "bus", "gas",
              "basis", "analysis", "crisis", "thesis", "emphasis", "glasses", "trousers", "jeans", "scissors",
              "clothes", "goods", "savings", "earnings", "surroundings", "belongings", "congratulations", "thanks",
              "premises", "outskirts", "remains", "arms", "riches", "data", "media", "criteria", "phenomena"}
INVARIANT = {"sheep", "fish", "deer", "aircraft", "offspring", "species", "series", "means", "salmon", "moose",
             "percent", "cent", "dozen", "hundred", "thousand", "million", "billion", "trillion", "yen", "yuan",
             "per", "staff", "police", "cattle", "people", "personnel", "headquarters", "swine", "bass", "trout", "carp", "cod"}
ALWAYS_PLURAL = {"people", "police", "cattle", "children", "men", "women", "feet", "teeth", "mice", "geese"}


def _is_plural(n) -> bool:
    low = _lower(n)
    if low in SINGULAR_S:
        return False
    return low in ALWAYS_PLURAL or (n.tag_ == "NNS" and n.lemma_.lower() != low)


# never countable: "an information", "informations", "many advice"
UNCOUNTABLE = {"information", "advice", "furniture", "equipment", "homework", "luggage", "baggage", "evidence",
               "feedback", "machinery", "scenery", "garbage", "rubbish", "jewellery", "jewelry", "knowledge",
               "traffic", "progress", "software", "music", "pollution", "money", "news", "permission", "weather",
               "research", "vocabulary", "health", "behaviour", "behavior", "transportation", "accommodation",
               "clothing", "mail", "stuff", "wealth", "violence", "poverty", "electricity", "employment",
               "unemployment", "leisure", "fun", "safety", "luck", "happiness", "nutrition"}
# "a research" and "researches" are both wrong; a few uncountables are fine with "a": "a knowledge of", "a good health"
NO_ARTICLE = UNCOUNTABLE - {"knowledge", "health", "vocabulary", "behaviour", "behavior", "violence", "wealth",
                            "employment", "fun", "leisure", "poverty", "luck", "safety"}
NO_PLURAL = UNCOUNTABLE - {"vocabulary", "behaviour", "behavior", "research", "mail", "weather", "music", "health"}

PLURAL_PRON = {"we", "they", "you", "these", "those"}
SINGULAR_PRON = {"he", "she", "it", "this", "everyone", "everybody", "someone", "somebody", "anyone",
                 "anybody", "nobody", "everything", "something", "anything", "nothing", "each", "one"}
# subjects whose number comes from the "of" phrase, or is ambiguous
FOLLOW_OF = {"lot", "lots", "majority", "minority", "rest", "half", "most", "all", "some", "none", "plenty", "kind",
             "type", "sort", "variety", "range", "number", "percentage", "proportion", "part", "bit", "couple",
             "group", "set", "total", "average", "quarter", "third", "amount", "fraction", "share", "either",
             "neither", "any", "remainder", "pair", "series", "handful", "deal", "mass", "host", "body"}
COLLECTIVE = {"family", "government", "team", "staff", "audience", "crew", "public", "committee", "class", "company",
              "group", "couple", "jury", "council", "army", "board", "management", "population", "youth", "faculty",
              "department", "military", "club", "band", "generation", "community", "society", "media", "data",
              "police", "cattle", "personnel", "majority", "minority", "who", "what", "which", "that"}
BE_FORMS = {"am", "is", "are", "was", "were"}
MODALS = {"can", "could", "will", "would", "shall", "should", "may", "might", "must", "'ll"}
NUMBER_WORDS = {"two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "twenty",
                "thirty", "forty", "fifty", "hundreds", "thousands", "millions"}
PLURAL_DETS = {"many", "several", "few", "various", "numerous", "both", "multiple", "countless", "these", "those", "all",
               "most"}
# "all day", "most time": with these nouns all/most is fine in the singular
NOT_AFTER_ALL = {"day", "night", "week", "year", "month", "morning", "afternoon", "evening", "summer", "winter", "time",
                 "life", "kind", "sort", "type", "way", "world", "country", "family", "class", "school", "city", "body",
                 "team", "part", "nature", "humanity", "mankind", "society", "the", "of", "this", "that"}
# certainly countable nouns: without a/the or a plural, "It is good idea" is wrong
COUNTABLE = {"idea", "thing", "problem", "question", "person", "job", "city", "country", "example", "decision",
             "choice", "situation", "mistake", "step", "method", "solution", "opportunity", "factor", "issue",
             "advantage", "disadvantage", "benefit", "result", "goal", "habit", "friend", "teacher", "student", "book",
             "house", "company", "car", "computer", "phone", "smartphone", "machine", "tool", "course", "exam", "test",
             "university", "school", "project", "plan", "dream", "chance", "reason", "way", "answer", "argument",
             "point", "lesson", "movie", "film", "song", "game", "hobby", "trip", "journey", "language"}
# for all/most/these/those + singular: the article list plus nouns that are countable in nearly every use
PLURAL_ONLY_AFTER_ALL = COUNTABLE | {"moment", "animal", "member", "parent", "child", "worker", "employee", "citizen",
                                     "product", "advertisement", "subject", "statement", "detail", "fact", "concept",
                                     "activity", "place", "area", "region", "building", "road", "street", "word",
                                     "sentence", "paragraph", "essay", "article", "page", "event"}
NOT_ARTICLE_AFTER = {"reason", "chance", "school", "university", "language", "course", "way"}  # "good reason", "at school"
# verbs followed by "to do"; "want go" is missing its "to"
TO_VERBS = {"want", "need", "decide", "plan", "hope", "try", "agree", "refuse", "expect", "manage", "fail", "seem",
            "tend", "wish", "promise", "afford", "intend", "learn", "choose", "prepare"}
NOUN_TOO = {"work", "help", "love", "rest", "sleep", "practice", "change", "support", "care", "food", "water", "fun",
            "time", "money", "peace", "harm", "damage", "use", "access", "control", "experience", "study", "visit",
            "travel", "progress", "research", "answer", "attention", "advice", "information", "well"}
# verbs never followed by "to do" (enjoy swimming, not enjoy to swim)
GERUND_VERBS = {"enjoy", "avoid", "finish", "mind", "consider", "suggest", "practise", "practice", "imagine", "risk",
                "deny", "admit", "miss", "postpone", "delay", "quit", "appreciate", "recommend", "dislike", "resist",
                "keep"}
# "I am agree": a be-verb before these can only be a mistake
STATIVE = {"agree", "disagree", "think", "believe", "want", "know", "prefer", "understand", "depend", "suppose",
           "realize", "realise", "recognize", "remember", "enjoy", "dislike", "hate", "deserve", "own", "belong"}
STATIVE_NOUNLIKE = {"support", "hope", "need", "worry", "care", "doubt", "oppose"}
OBJECT_PRON = {"me": "I", "him": "he", "her": "she", "us": "we", "them": "they", "you": "you"}
TIME_NOUNS = {"year", "week", "month", "night", "summer", "winter", "spring", "autumn", "weekend", "time", "monday",
              "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "semester", "term", "century",
              "decade", "morning", "evening"}
AN_CONSONANT = re.compile(r"^(uni(?!nt|mp|ns|nh|nd|ns)|use|usu|uti|ure|uro|eu|ewe|one\b|once|ubiq|ukr|uk\b|u-)", re.I)
AN_VOWEL = re.compile(r"^(hour|honest|honou?r|heir|herb)", re.I)


# ------------------------------------------------------------------ explanations

def _why(rule: str, **v) -> tuple[str, str]:
    t = {
        "sva_plural": ("主语 {subj} 是复数，谓语动词要用复数形式：{better}。",
                       "The subject “{subj}” is plural, so the verb is “{better}”."),
        "sva_singular": ("主语 {subj} 是第三人称单数，谓语动词要用单数形式：{better}。",
                         "The subject “{subj}” is singular, so the verb is “{better}”."),
        "sva_number_of": ("the number of 后面的名词虽然是复数，但真正的主语是 number（数量），谓语用单数：{better}。",
                          "In “the number of …” the subject is “number”, which is singular: “{better}”."),
        "sva_relative": ("定语从句里的 {pron} 指代前面的 {subj}，动词要和 {subj} 保持一致：{better}。",
                         "“{pron}” refers back to “{subj}”, so the verb agrees with it: “{better}”."),
        "sva_bare": ("{subj} 是可数名词单数，前面没有冠词，和动词 {verb} 也对不上。这里应该用复数 {plural}（或者改成 the {singular} {verb3}）。",
                     "“{subj}” is a singular countable noun with no article, and it doesn't match “{verb}”. Use the plural “{plural}” (or “the {singular} {verb3}”)."),
        "its": ("its 是“它的”；表示 it is / it has 要写 it's。", "“Its” means “belonging to it”; for “it is” write “it's”."),
        "missing_article": ("{noun} 是可数名词，单数时前面要加 a / an / the：{better}（或者用复数 {plural}）。",
                            "“{noun}” is countable, so in the singular it needs “a/an/the”: “{better}” (or the plural “{plural}”)."),
        "missing_to": ("{verb} 后面接动词时要用 to do：{better}。", "After “{verb}”, use “to” before the verb: “{better}”."),
        "sva_i": ("主语是 I，谓语不用第三人称单数：{better}。", "With “I”, use “{better}”."),
        "there_be": ("there be 句型里，be 动词和后面的名词 {noun} 保持一致：{better}。",
                     "In “there is/are”, the verb agrees with the noun that follows (“{noun}”): “{better}”."),
        "there_have": ("表示“某处有……”用 there is / there are，不用 there have。",
                       "To say something exists, use “there is/are”, not “there have”."),
        "many_singular": ("{det} 后面接可数名词复数：{better}。", "After “{det}”, a countable noun is plural: “{better}”."),
        "many_uncountable": ("{noun} 是不可数名词，不能和 {det} 连用，可以说 {better}。",
                             "“{noun}” is uncountable, so it doesn't go with “{det}”: “{better}”."),
        "number_singular": ("数词 {det} 后面的名词要用复数：{better}。", "After a number, the noun is plural: “{better}”."),
        "one_of": ("one of the … 后面接名词复数：{better}。", "“One of the …” takes a plural noun: “{better}”."),
        "every_plural": ("{det} 后面接名词单数：{better}。", "“{det}” takes a singular noun: “{better}”."),
        "a_plural": ("a / an 只能接单数名词，复数名词前去掉冠词或改成单数：{better}。",
                     "“a/an” goes only with a singular noun: “{better}”."),
        "this_plural": ("{det} 修饰单数名词，复数名词前要用 {better_det}。",
                        "“{det}” goes with a singular noun; with a plural one use “{better_det}”."),
        "uncountable_plural": ("{noun} 是不可数名词，没有复数形式。", "“{noun}” is uncountable and has no plural."),
        "uncountable_a": ("{noun} 是不可数名词，前面不加 a / an；要表示“一条”可以说 a piece of {noun}。",
                          "“{noun}” is uncountable, so it takes no “a/an” (you can say “a piece of {noun}”)."),
        "a_an": ("{word} 以{sound}音开头，前面用 {better}。", "“{word}” begins with a {sound_en} sound, so use “{better}”."),
        "be_stative": ("{verb} 本身就是动词，前面不再加 be 动词：{better}。",
                       "“{verb}” is already the verb, so it doesn't need “am/is/are”: “{better}”."),
        "modal_base": ("情态动词 {modal} 后面接动词原形：{better}。", "After “{modal}”, use the base form: “{better}”."),
        "modal_to": ("情态动词 {modal} 后面直接接动词原形，不加 to。", "“{modal}” is followed directly by a verb, without “to”."),
        "do_base": ("助动词 {aux} 已经表示了时态和人称，后面的动词用原形：{better}。",
                    "“{aux}” already shows the tense, so the verb after it is in the base form: “{better}”."),
        "to_base": ("不定式 to 后面接动词原形：{better}。", "After “to”, use the base form: “{better}”."),
        "have_participle": ("完成时 have / has / had 后面接过去分词：{better}。",
                            "After “have/has/had”, use the past participle: “{better}”."),
        "passive_participle": ("被动语态是 be + 过去分词：{better}。", "The passive is “be” + past participle: “{better}”."),
        "gerund_after": ("{verb} 后面接动名词（-ing），不接 to do：{better}。",
                         "“{verb}” is followed by an -ing form, not “to” + verb: “{better}”."),
        "look_forward": ("look forward to 里的 to 是介词，后面接动名词：{better}。",
                         "In “look forward to”, “to” is a preposition, so it takes an -ing form: “{better}”."),
        "make_to": ("{verb} sb do sth 里不定式不带 to。", "After “{verb} someone”, the verb comes without “to”."),
        "suggest_to": ("suggest 后面不接 sb to do，要用 suggest that sb (should) do。",
                       "“Suggest” doesn't take “someone to do”; use “suggest that someone (should) do”."),
        "if_will": ("在 {conj} 引导的条件或时间状语从句里，用一般现在时表示将来：{better}。",
                    "In a clause beginning with “{conj}”, use the present tense for the future: “{better}”."),
        "perfect_past": ("句中有明确的过去时间（{time}），用一般过去时，不用现在完成时：{better}。",
                         "With a finished past time (“{time}”), use the past simple: “{better}”."),
        "although_but": ("although / though 和 but 不能在同一个句子里同时用，二者保留一个。",
                         "Use either “although” or “but” in one sentence, not both."),
        "because_so": ("because 和 so 不能在同一个句子里同时用，二者保留一个。",
                       "Use either “because” or “so” in one sentence, not both."),
        "despite_of": ("despite 后面不加 of（或者说 in spite of）。", "“Despite” takes no “of” (or say “in spite of”)."),
        "double_comparative": ("{word} 已经是比较级或最高级，前面不再加 {extra}。",
                               "“{word}” is already comparative/superlative, so it doesn't need “{extra}”."),
        "collocation": ("{why}", "{why_en}"),
        "repeat": ("{word} 重复了。", "“{word}” is repeated."),
    }[rule]
    return t[0].format(**v), t[1].format(**v)


COLLOCATIONS = {
    # verb lemma + preposition that should not be there
    ("discuss", "about"): ("discuss 是及物动词，直接接宾语，不加 about。", "“Discuss” takes a direct object, without “about”."),
    ("emphasize", "on"): ("emphasize 直接接宾语，不加 on。", "“Emphasize” takes a direct object, without “on”."),
    ("emphasise", "on"): ("emphasise 直接接宾语，不加 on。", "“Emphasise” takes a direct object, without “on”."),
    ("mention", "about"): ("mention 直接接宾语，不加 about。", "“Mention” takes a direct object, without “about”."),
    ("lack", "of"): ("lack 作动词时直接接宾语（lack money）；lack of 用于名词（a lack of money）。",
                     "As a verb, “lack” takes a direct object (“lack money”); “lack of” is the noun."),
    ("contact", "with"): ("contact 作动词时直接接宾语，不加 with。", "As a verb, “contact” takes a direct object, without “with”."),
    ("return", "back"): ("return 本身就有“回”的意思，不加 back。", "“Return” already means “go back”, so “back” is not needed."),
    ("enter", "into"): ("enter 表示进入某地方时直接接宾语，不加 into。", "“Enter” a place takes a direct object, without “into”."),
    ("approach", "to"): ("approach 作动词时直接接宾语，不加 to。", "As a verb, “approach” takes a direct object, without “to”."),
    ("reach", "to"): ("reach 表示到达时直接接宾语，不加 to。", "“Reach” a place takes a direct object, without “to”."),
    ("marry", "with"): ("marry 直接接宾语，或者说 be married to。", "“Marry” takes a direct object, or say “be married to”."),
}
WRONG_PREP = {
    # word + wrong preposition -> right preposition
    ("interested", "on"): "in", ("interested", "about"): "in", ("interested", "for"): "in", ("interested", "at"): "in",
    ("responsible", "of"): "for", ("aware", "about"): "of", ("depend", "of"): "on", ("depend", "from"): "on",
    ("consist", "from"): "of", ("consist", "by"): "of", ("married", "with"): "to", ("attention", "on"): "to",
    ("attention", "at"): "to", ("good", "in"): None, ("arrive", "to"): "in/at", ("famous", "of"): "for",
    ("similar", "with"): "to", ("different", "with"): "from", ("succeed", "to"): None, ("listen", "at"): "to",
}
PHRASES = [
    # (regex on the text, replacement, Chinese, English)
    (r"\baccording to (?:me|my (?:opinion|view|point of view))\b", "in my opinion",
     "according to 后面接信息来源（according to the report），表达自己的观点用 in my opinion。",
     "“According to” introduces a source; for your own view say “in my opinion”."),
    (r"\bin my point of view\b", "from my point of view", "固定说法是 from my point of view。", "The phrase is “from my point of view”."),
    (r"\bin the other hand\b", "on the other hand", "固定说法是 on the other hand。", "The phrase is “on the other hand”."),
    (r"\bin nowadays\b", "nowadays", "nowadays 是副词，前面不加 in。", "“Nowadays” is an adverb and takes no “in”."),
    (r"\bin the internet\b", "on the internet", "“在网上”是 on the internet。", "We say “on the internet”."),
    (r"\bnow a ?days\b|\bnowa days\b", "nowadays", "nowadays 是一个词。", "“Nowadays” is one word."),
    (r"\balot\b", "a lot", "a lot 是两个词。", "“A lot” is two words."),
    (r"\bthe most of\b", "most of", "表示“大多数”用 most of，不加 the。", "“Most of” takes no “the”."),
]


# ------------------------------------------------------------------ the checker

def _issue(sent, start: int, end: int, replacement: str, kind: str, rule: str, **v) -> dict:
    zh, en = _why(rule, **v)
    return {"start": start, "end": end, "better": replacement, "type": kind, "rule": rule, "why": zh, "whyEn": en}


def _span(first, last=None) -> tuple[int, int]:
    last = last or first
    return first.idx, last.idx + len(last.text)


def _delete(tok) -> tuple[int, int]:
    """The token and the space after it (or, at the end of a phrase, the space before it)."""
    if tok.whitespace_:
        return tok.idx, tok.idx + len(tok.text_with_ws)
    if tok.i > 0 and tok.nbor(-1).whitespace_:
        return tok.idx - 1, tok.idx + len(tok.text)
    return tok.idx, tok.idx + len(tok.text)


def _match_case(original: str, better: str) -> str:
    if original[:1].isupper() and better[:1].islower():
        return better[:1].upper() + better[1:]
    return better


def _lower(tok) -> str:
    return tok.text.lower().replace("’", "'")


def _subject_number(subj) -> str | None:
    """'plural', 'singular', 'i' or None (unknown)."""
    low = _lower(subj)
    if any(c.dep_ == "conj" for c in subj.children):
        joined_by_and = any(c.dep_ == "cc" and c.lower_ == "and" for c in subj.children)
        return "plural" if joined_by_and and subj.pos_ in ("NOUN", "PROPN", "PRON") else None
    if low == "i":
        return "i"
    if low in PLURAL_PRON:
        return "plural"
    if low in SINGULAR_PRON:
        return "singular" if subj.tag_ in ("PRP", "DT", "NN", "CD") else None
    if _is_plural(subj) and low not in FOLLOW_OF and low not in COLLECTIVE:
        if any(c.dep_ == "nummod" for c in subj.children) or (low not in ALWAYS_PLURAL and "0:" not in (_entry(low) or "")):
            return None  # "twenty years is", or a misspelling the dictionary happens to list
        return "plural"
    if low in COLLECTIVE or low in FOLLOW_OF or low in SINGULAR_S or low in INVARIANT:
        return None
    if subj.tag_ == "NN" and subj.pos_ == "NOUN" and low.isalpha():
        return "singular"
    if subj.pos_ == "ADJ" and subj.tag_ == "JJ" and any(c.dep_ == "poss" for c in subj.children) and _exchange(low, "s"):
        return "singular"  # "my major are": a noun the tagger took for an adjective
    if subj.tag_ == "VBG" and subj.dep_ == "nsubj" and (subj.i == subj.sent.start or subj.nbor(-1).is_punct):
        return "singular"
    return None


def _agreement(sent) -> list[dict]:
    out = []
    for v in sent:
        if v.tag_ not in ("VBZ", "VBP") and _lower(v) != "was":
            continue
        if _lower(v) in ("'s", "'re", "'m", "ai", "ca"):
            continue
        head = v.head if v.dep_ in ("aux", "auxpass") else v
        if v.dep_ in ("aux", "auxpass") and any(c.dep_ in ("aux", "auxpass") and c.i < v.i for c in head.children):
            continue  # not the finite verb
        subs = [c for c in head.children if c.dep_ in ("nsubj", "nsubjpass", "csubj") and c.i < v.i]
        if len(subs) != 1 or any(c.dep_ == "expl" for c in head.children):
            continue
        subj = subs[0]
        between = sent[subj.i - sent.start: v.i - sent.start]
        if any(t.text in ('"', "“", "”", "(") for t in between) or any(t.lower_ == "and" for t in between):
            continue  # a quotation, or "A doing X and B doing Y appear": the parse can't be trusted
        if v.text[:1].isupper() and v.i != sent.start:
            continue  # a title: "Success Attracts Success"
        left = [x for x in sent[max(subj.i - 3, sent.start) - sent.start: subj.i - sent.start]]
        if any(x.tag_ == "VBG" for x in left) or (subj.i > sent.start and subj.nbor(-1).lower_ in ("who", "that", "which")):
            continue  # "Remembering facts is", "Understanding the concepts is": the subject is the -ing phrase
        if not known(subj.text) or not known(head.text):
            continue
        if any(c.tag_ == "MD" for c in head.children):
            continue  # "Everybody would, in the end, benefit": the modal is the finite verb
        if any(x.pos_ in ("NOUN", "PRON", "PROPN") and x.i != subj.i and (x.dep_ in ("nsubj", "compound", "appos")
               or (x.dep_ == "pobj" and x.head.lower_ != "of")) for x in between):
            continue  # another noun between subject and verb: "education from the information instructors impart"
        rule, extra = None, {}
        if _lower(subj) in ("who", "that", "which") and head.dep_ == "relcl":
            ante = head.head
            if subj.i > sent.start and subj.nbor(-1).text == ",":
                continue  # ", which ..." can refer to the whole clause
            if ante.dep_ == "pobj" or any(c.dep_ == "prep" for c in ante.children if c.i < subj.i) or not known(ante.text):
                continue  # "trees in our garden that produce": which noun it refers to is a guess
            number = _subject_number(ante) if ante.pos_ in ("NOUN", "PROPN", "PRON") else None
            rule, extra = "sva_relative", {"pron": subj.text, "subj": ante.text}
        elif _lower(subj) == "number" and any(c.lower_ == "the" for c in subj.children) and any(
                c.lower_ == "of" for c in subj.children):
            number, rule, extra = "singular", "sva_number_of", {}
        else:
            number = _subject_number(subj)
            extra = {"subj": subj.text}
        if number is None:
            continue
        low = _lower(v)
        lemma = v.lemma_.lower()
        if low == "was":
            if number != "plural":
                continue
            better = "were"
        elif v.tag_ == "VBZ" and number in ("plural", "i"):
            if lemma not in PAST and not low.endswith("s"):
                continue
            better = {"is": "are", "has": "have", "does": "do", "doesn't": "don't"}.get(low, lemma)
            if number == "i":
                better = {"is": "am", "are": "am"}.get(low, better)
        elif v.tag_ == "VBP" and number == "singular":
            if low in ("am",) and _lower(subj) != "i":
                better = "is"
            elif low.endswith("n't"):
                better = {"don't": "doesn't", "aren't": "isn't", "haven't": "hasn't"}.get(low)
                if not better:
                    continue
            else:
                if low != lemma and low not in ("are", "am"):
                    continue
                better = {"are": "is", "am": "is"}.get(low) or third_person(lemma)
        else:
            continue
        if rule is None:
            rule = "sva_i" if number == "i" else ("sva_plural" if number == "plural" else "sva_singular")
        counted = any(c.dep_ == "nummod" and c.lower_ not in ("one", "1") for c in subj.children)
        if rule == "sva_singular" and subj.tag_ == "NN" and _lower(subj) not in UNCOUNTABLE and v.i - subj.i <= 3 \
                and _lower(subj) not in SINGULAR_PRON and (_exchange(_lower(subj), "s") or counted) \
                and not any(c.dep_ in ("det", "poss") and _lower(c) not in ("some", "many", "most", "all", "these",
                                                                              "those", "few", "several", "both", "such")
                            for c in subj.children) and not any(c.dep_ == "compound" for c in subj.children):
            # "scientist assume": a bare singular noun needs an article, so the writer most likely meant a plural
            nouns = plural(_lower(subj))
            better = text_between = sent.doc.text[subj.idx + len(subj.text): v.idx]
            replacement = _match_case(subj.text, nouns) + text_between + v.text
            out.append(_issue(sent, subj.idx, v.idx + len(v.text), replacement, "agreement", "sva_bare",
                              subj=subj.text, plural=nouns, verb=v.text, singular=_lower(subj),
                              verb3=third_person(lemma) if low == lemma else better))
            continue
        start, end = _span(v)
        out.append(_issue(sent, start, end, _match_case(v.text, better), "agreement", rule, better=better, **extra))
    return out


def _there_be(sent) -> list[dict]:
    out = []
    for t in sent:
        if _lower(t) != "there" or t.dep_ != "expl" or t.i + 1 >= sent.end:
            continue
        v = t.nbor(1)
        low = _lower(v)
        if low in ("have", "has", "had") and (v.i + 1 < sent.end and v.nbor(1).lower_ not in ("been", "to", "got")):
            nouns = [c for c in v.children if c.dep_ in ("dobj", "attr")]
            if not nouns:
                continue
            n = nouns[0]
            many = n.tag_ == "NNS" or any(c.lower_ in PLURAL_DETS for c in n.children)
            better = ("were" if many else "was") if low == "had" else ("are" if many else "is")
            out.append(_issue(sent, *_span(t, v), _match_case(t.text, f"there {better}"), "verb", "there_have"))
            continue
        if low not in BE_FORMS:
            continue
        attrs = [c for c in v.children if c.dep_ in ("attr", "nsubj")]
        if len(attrs) != 1 or any(c.dep_ == "conj" for c in attrs[0].children):
            continue
        n = attrs[0]
        nlow = _lower(n)
        if nlow in FOLLOW_OF or nlow in SINGULAR_S or (nlow in INVARIANT and nlow not in ALWAYS_PLURAL) \
                or n.tag_ not in ("NN", "NNS"):
            continue
        dets = {c.lower_ for c in n.children if c.dep_ in ("det", "nummod", "amod")}
        if _is_plural(n) and low in ("is", "was"):
            better = "are" if low == "is" else "were"
        elif n.tag_ == "NN" and dets & {"a", "an", "one", "this", "that"} and low in ("are", "were"):
            better = "is" if low == "are" else "was"
        else:
            continue
        out.append(_issue(sent, *_span(v), better, "agreement", "there_be", noun=n.text, better=better))
    return out


def _number(sent) -> list[dict]:
    out = []
    for n in sent:
        low = _lower(n)
        if n.pos_ != "NOUN" or n.dep_ == "compound" or low in INVARIANT or not low.isalpha():
            continue
        kids = list(n.children)
        has_conj = any(c.dep_ == "conj" for c in kids)
        dets = [c for c in kids if c.dep_ in ("det", "amod", "nummod", "predet") and c.i < n.i]
        det_words = {_lower(c) for c in dets}
        if n.tag_ == "NN":
            if has_conj or "a" in det_words or "an" in det_words:
                continue
            if n.i + 1 < sent.end and n.nbor(1).text in ("-", "–"):
                continue
            plural_det = next((c for c in dets if _lower(c) in PLURAL_DETS and c.dep_ in ("amod", "det", "predet")), None)
            if plural_det is not None and not all(x.pos_ in ("ADJ", "ADV") for x in sent[plural_det.i + 1 - sent.start: n.i - sent.start]):
                plural_det = None  # "these systems function": a misparse
            if plural_det is not None and _lower(plural_det) in ("all", "most", "these", "those") and (
                    low in NOT_AFTER_ALL or low not in PLURAL_ONLY_AFTER_ALL
                    or (plural_det.i + 1 < sent.end and plural_det.nbor(1).lower_ in ("of", "the", "this", "that", "my", "our", "your", "their", "his", "her"))):
                plural_det = None
            if plural_det is not None and (low in FOLLOW_OF or _exchange(low, "s") is None):
                plural_det = None  # "many number of", or no plural in the dictionary
            if plural_det and not (_lower(plural_det) == "few" and plural_det.i > 0 and plural_det.nbor(-1).lower_ == "a"
                                   and False):
                d = _lower(plural_det)
                if low in UNCOUNTABLE or (low == "time" and d == "many"):
                    if d not in ("many", "few"):
                        continue
                    better = {"many": "much", "few": "little"}[d]
                    out.append(_issue(sent, *_span(plural_det), _match_case(plural_det.text, better),
                                      "number", "many_uncountable", det=plural_det.text, noun=n.text,
                                      better=f"{better} {n.text}"))
                else:
                    out.append(_issue(sent, *_span(n), plural(low), "number", "many_singular", det=plural_det.text,
                                      better=f"{plural_det.text} {plural(low)}"))
                continue
            num = next((c for c in dets if c.dep_ == "nummod"), None)
            if num and _exchange(low, "s") and len(low) > 2 and (_lower(num) in NUMBER_WORDS or (num.text.isdigit() and 2 <= int(num.text) < 1000)) \
                    and low not in UNCOUNTABLE and not any(c.dep_ == "nummod" and c is not num for c in kids) \
                    and num.i == n.i - 1 and n.dep_ not in ("npadvmod",) and not (n.i + 1 < sent.end and n.nbor(1).lower_ in ("old", "long")):
                out.append(_issue(sent, *_span(n), plural(low), "number", "number_singular", det=num.text,
                                  better=f"{num.text} {plural(low)}"))
                continue
            # "one of the best student"
            if n.dep_ == "pobj" and n.head.lower_ == "of" and n.head.head.lower_ == "one" and n.head.i == n.head.head.i + 1 \
                    and any(_lower(c) in ("the", "my", "his", "her", "our", "their", "your", "its") for c in kids) \
                    and low not in UNCOUNTABLE and not has_conj:
                out.append(_issue(sent, *_span(n), plural(low), "number", "one_of", better=f"one of the … {plural(low)}"))
                continue
        elif n.tag_ == "NNS":
            lemma = n.lemma_.lower()
            if lemma == low or low in SINGULAR_S:
                continue
            if lemma in NO_PLURAL:
                out.append(_issue(sent, *_span(n), _match_case(n.text, lemma), "number", "uncountable_plural", noun=lemma))
                continue
            if any(c.dep_ == "nummod" for c in kids) or any(_lower(c) in ("few", "lot", "couple", "number", "dozen") for c in kids):
                continue
            for d in dets:
                dl = _lower(d)
                if d.dep_ != "det":
                    continue
                if dl in ("every", "each") and not has_conj and d.i == n.i - 1:
                    out.append(_issue(sent, *_span(n), lemma, "number", "every_plural", det=d.text,
                                      better=f"{d.text} {lemma}"))
                elif dl in ("a", "an") and not has_conj and all(
                        t.pos_ in ("ADJ", "ADV") and t.lower_ not in ("many", "few", "lot", "great", "good", "couple", "dozen")
                        for t in sent[d.i + 1 - sent.start: n.i - sent.start]) and not (d.i > sent.start and d.nbor(-1).lower_ == "now"):
                    out.append(_issue(sent, *_span(n), lemma, "number", "a_plural", better=f"{d.text} … {lemma}"))
                elif dl in ("this", "that") and d.i == n.i - 1:
                    better_det = "these" if dl == "this" else "those"
                    out.append(_issue(sent, *_span(d), _match_case(d.text, better_det), "number", "this_plural",
                                      det=d.text, better_det=better_det))
                break
    return out


def _articles(sent) -> list[dict]:
    out = []
    for t in sent:
        low = _lower(t)
        if low not in ("a", "an") or t.i + 1 >= sent.end:
            continue
        nxt = t.nbor(1)
        word = nxt.text
        if not word.isalpha() or word.isupper() or nxt.pos_ not in ("NOUN", "ADJ", "ADV", "PROPN", "NUM"):
            continue
        vowel_sound = (word[0].lower() in VOWELS and not AN_CONSONANT.match(word)) or bool(AN_VOWEL.match(word))
        if low == "a" and vowel_sound and t.dep_ == "det":
            out.append(_issue(sent, *_span(t), _match_case(t.text, "an"), "article", "a_an", word=word, sound="元",
                              sound_en="vowel", better="an"))
        elif low == "an" and not vowel_sound and t.dep_ == "det":
            out.append(_issue(sent, *_span(t), _match_case(t.text, "a"), "article", "a_an", word=word, sound="辅",
                              sound_en="consonant", better="a"))
        noun = t.head
        if t.dep_ == "det" and noun.tag_ == "NN" and _lower(noun) in NO_ARTICLE and noun.dep_ != "compound" \
                and not any(c.dep_ == "compound" for c in noun.children) \
                and all(x.pos_ in ("ADJ", "ADV") for x in sent[t.i + 1 - sent.start: noun.i - sent.start]):
            out.append(_issue(sent, *_delete(t), "", "article", "uncountable_a", noun=noun.text))
    return out


def _next_word(tok, skip=("not", "n't", "never", "also", "still", "really", "even", "always", "just", "already", "only")):
    i = tok.i + 1
    doc = tok.doc
    while i < len(doc) and doc[i].lower_ in skip:
        i += 1
    return doc[i] if i < len(doc) else None


def _verbs(sent) -> list[dict]:
    out = []
    for t in sent:
        low = _lower(t)
        nxt = _next_word(t)
        if nxt is None or nxt.i >= sent.end:
            continue
        nlow = _lower(nxt)
        # I am agree / he is not agree
        if low in ("am", "is", "are", "was", "were") and nxt.i == t.i + 1 or (
                low in ("am", "is", "are", "was", "were") and nxt.i == t.i + 2 and t.nbor(1).lower_ in ("not", "n't")):
            negated = nxt.i == t.i + 2
            subj = next((c for c in nxt.children if c.dep_ in ("nsubj", "nsubjpass")), None) or next(
                (c for c in t.head.children if c.dep_ in ("nsubj", "nsubjpass")), None) or (
                t.nbor(-1) if t.i > sent.start and t.nbor(-1).tag_ in ("PRP", "NN", "NNS", "NNP") else None)
            if nlow in STATIVE | STATIVE_NOUNLIKE and nlow == nxt.lemma_.lower() and subj is not None and (
                    nlow in STATIVE or subj.tag_ == "PRP") and nxt.i + 1 < sent.end and nxt.nbor(1).lower_ not in ("of", "for"):
                person3 = low in ("is", "was") or (low == "is")
                pastt = low in ("was", "were")
                if negated:
                    aux = "did" if pastt else ("does" if person3 else "do")
                    better = f"{aux} not {nlow}"
                else:
                    better = past(nlow) if pastt else (third_person(nlow) if person3 else nlow)
                out.append(_issue(sent, *_span(t, nxt), better, "verb", "be_stative", verb=nlow, better=better))
                continue
        # can speaks / will went / should to go
        if low in MODALS and t.tag_ == "MD":
            if nlow == "to" and nxt.i == t.i + 1 and low != "ought":
                out.append(_issue(sent, *_delete(nxt), "", "verb", "modal_to", modal=t.text))
                continue
            if nxt.pos_ in ("VERB", "AUX") and (nxt.tag_ in ("VBZ", "VBD") or nlow in PAST_ONLY or nlow in PAST_BASE) \
                    and nlow not in ("have", "be", "read", "put", "cut", "set", "let", "hit", "cost", "shut", "hurt",
                                     "quit", "spread", "bet", "come", "become", "run", "overcome") and nxt.lemma_.lower() != nlow:
                base = PAST_BASE.get(nlow) or nxt.lemma_.lower()
                out.append(_issue(sent, *_span(nxt), base, "verb", "modal_base", modal=t.text, better=f"{t.text} {base}"))
                continue
        # didn't went / does not likes
        if t.lemma_.lower() == "do" and t.dep_ == "aux" and t.tag_ in ("VBD", "VBZ", "VBP") and nxt.pos_ == "VERB" and nxt.i == t.head.i:
            if (nxt.tag_ in ("VBD", "VBZ", "VBN") and nlow != nxt.lemma_.lower()) or nlow in PAST_ONLY:
                base = PAST_ONLY.get(nlow) or nxt.lemma_.lower()
                if base not in ("read", "put", "cut", "set", "let", "hit", "cost", "shut", "hurt", "quit"):
                    aux = t.text + ("n't" if t.i + 1 < sent.end and t.nbor(1).lower_ == "n't" else "")
                    out.append(_issue(sent, *_span(nxt), base, "verb", "do_base", aux=aux, better=f"{aux} {base}"))
                    continue
        # want to went
        if low == "to" and t.tag_ == "TO" and nxt.i == t.i + 1 and (nlow in PAST_ONLY or (
                nxt.tag_ == "VBZ" and nxt.pos_ == "VERB" and nxt.lemma_.lower() != nlow)):
            base = PAST_ONLY.get(nlow) or nxt.lemma_.lower()
            out.append(_issue(sent, *_span(nxt), base, "verb", "to_base", better=f"to {base}"))
            continue
        # have went / has took
        if low in ("have", "has", "had", "having", "'ve") and nlow in PAST_ONLY and t.dep_ in ("aux", "ROOT") and \
                (t.dep_ == "aux" or nxt.head.i == t.i or nxt.dep_ in ("dobj", "ROOT")):
            pp = PARTICIPLE[PAST_ONLY[nlow]]
            out.append(_issue(sent, *_span(nxt), pp, "verb", "have_participle", better=f"{t.text} {pp}"))
            continue
        # was took / is wrote
        if low in BE_FORMS | {"be", "been", "being"} and nlow in TRANSITIVE_PAST and nxt.i <= t.i + 2:
            pp = PARTICIPLE.get(PAST_ONLY.get(nlow) or PAST_BASE.get(nlow, ""), "")
            if pp and pp != nlow:
                out.append(_issue(sent, *_span(nxt), pp, "verb", "passive_participle", better=f"{t.text} {pp}"))
                continue
        # enjoy to swim
        if t.pos_ == "VERB" and t.lemma_.lower() in GERUND_VERBS and t.tag_ != "VBN" and t.i + 2 < sent.end \
                and t.nbor(1).lower_ == "to" and t.nbor(2).tag_ == "VB" and not any(c.dep_ == "auxpass" for c in t.children):
            ing = gerund(t.nbor(2).lower_)
            out.append(_issue(sent, *_span(t.nbor(1), t.nbor(2)), ing, "verb", "gerund_after", verb=t.lemma_,
                              better=f"{t.text} {ing}"))
            continue
        # look forward to hear
        if t.lemma_.lower() == "look" and t.i + 3 < sent.end and t.nbor(1).lower_ == "forward" and t.nbor(2).lower_ == "to" \
                and t.nbor(3).tag_ == "VB" and t.nbor(3).lower_ not in ("the", "your"):
            ing = gerund(t.nbor(3).lower_)
            out.append(_issue(sent, *_span(t.nbor(3)), ing, "verb", "look_forward", better=f"look forward to {ing}"))
            continue
        # made him to work / let me to know
        if t.pos_ == "VERB" and t.lemma_.lower() in ("make", "let") and t.i + 3 < sent.end \
                and t.nbor(1).lower_ in OBJECT_PRON and t.nbor(2).lower_ == "to" and t.nbor(3).tag_ == "VB" \
                and not any(c.dep_ == "auxpass" for c in t.children):
            out.append(_issue(sent, *_delete(t.nbor(2)), "", "verb", "make_to", verb=t.lemma_))
            continue
        # suggested me to apply
        if t.pos_ == "VERB" and t.lemma_.lower() == "suggest" and t.i + 3 < sent.end \
                and t.nbor(1).lower_ in OBJECT_PRON and t.nbor(2).lower_ == "to" and t.nbor(3).tag_ == "VB":
            better = f"that {OBJECT_PRON[t.nbor(1).lower_]} {t.nbor(3).text}"
            out.append(_issue(sent, *_span(t.nbor(1), t.nbor(3)), better, "verb", "suggest_to"))
            continue
    return out


def _tense(sent) -> list[dict]:
    out = []
    for t in sent:
        low = _lower(t)
        # If it will rain -> If it rains
        if low in ("will", "'ll") and t.tag_ == "MD" and t.dep_ == "aux":
            verb = t.head
            if verb.dep_ != "advcl" or verb.tag_ != "VB":
                continue
            conj = next((c for c in verb.children if c.dep_ in ("mark", "advmod") and c.lower_ in
                         ("if", "unless", "when", "once", "until", "till", "before", "after", "whenever") and c.i < t.i), None)
            if conj is None or (conj.lower_ == "if" and verb.lemma_ == "be" and False):
                continue
            if any(c.lower_ in ("you",) for c in verb.children if c.dep_ == "nsubj") and conj.lower_ == "if" and \
                    verb.lemma_.lower() in ("excuse", "allow", "permit", "bear"):
                continue
            subj = next((c for c in verb.children if c.dep_ in ("nsubj", "nsubjpass")), None)
            if subj is None:
                continue
            number = _subject_number(subj)
            if number is None and _lower(subj) in COLLECTIVE and subj.tag_ == "NN" and _lower(subj) not in ("who", "what", "which", "that"):
                number = "singular"  # "if the company allows": singular is right in British and American English
            if number is None:
                continue
            negated = any(c.dep_ == "neg" for c in verb.children)
            lemma = verb.lemma_.lower()
            between = [x for x in sent[t.i + 1 - sent.start: verb.i - sent.start]]
            if any(x.dep_ not in ("neg", "advmod") for x in between):
                continue
            if lemma == "be":
                form = {"i": "am", "plural": "are", "singular": "is"}[number]
                better = f"{form} not" if negated else form
            elif negated:
                better = ("does not " if number == "singular" else "do not ") + verb.text
            else:
                adverbs = " ".join(x.text for x in between)
                form = third_person(lemma) if number == "singular" else lemma
                better = (adverbs + " " if adverbs else "") + form
            out.append(_issue(sent, *_span(t, verb), better, "tense", "if_will", conj=conj.text, better=better))
            continue
        # I have seen him yesterday -> I saw him yesterday
        if low in ("have", "has", "'ve") and t.dep_ == "aux" and t.head.tag_ == "VBN":
            verb = t.head
            if any(c.dep_ == "aux" and c.i < t.i for c in verb.children):
                continue
            time = None
            for c in verb.subtree:
                cl = c.lower_
                if c.dep_ in ("npadvmod", "advmod") and c.head.i == verb.i and cl in ("yesterday", "ago"):
                    time = c
                elif cl == "last" and c.head.lower_ in TIME_NOUNS and c.head.dep_ == "npadvmod" and c.head.head.i == verb.i:
                    time = c.head
                elif cl == "in" and c.head.i == verb.i and any(re.fullmatch(r"(19|20)\d\d", g.text) for g in c.children):
                    time = next(g for g in c.children if re.fullmatch(r"(19|20)\d\d", g.text))
                if time is not None:
                    break
            if time is None or any(c.lower_ in ("since", "for", "recently", "already", "ever", "never", "just", "yet")
                                    for c in verb.children):
                continue
            between = list(sent[t.i + 1 - sent.start: verb.i - sent.start])
            if any(x.dep_ not in ("neg", "advmod") for x in between):
                continue
            lemma = verb.lemma_.lower()
            negated = any(x.dep_ == "neg" for x in between)
            if lemma == "be":
                subj = next((c for c in verb.children if c.dep_ == "nsubj"), None)
                number = _subject_number(subj) if subj is not None else None
                if number is None:
                    continue
                better = "were" if number == "plural" else "was"
                if negated:
                    better += " not"
            elif negated:
                better = f"did not {lemma}"
            else:
                better = past(lemma)
            time_text = time.text if time.lower_ != "ago" else " ".join(x.text for x in time.subtree)
            if time.lower_ == "year" or time.lower_ in TIME_NOUNS:
                time_text = "last " + time.text
            out.append(_issue(sent, *_span(t, verb), better, "tense", "perfect_past", time=time_text, better=better))
    return out


def _conjunctions(sent) -> list[dict]:
    out = []
    words = [t for t in sent if not t.is_space]
    if not words:
        return out
    first = words[0] if words[0].lower_ not in ("and", "but") else (words[1] if len(words) > 1 else words[0])
    lead = first.lower_
    if lead == "even" and first.i + 1 < sent.end and first.nbor(1).lower_ == "though":
        lead = "although"
    if lead in ("although", "though", "because"):
        target = "but" if lead != "because" else "so"
        comma = next((t for t in sent if t.text == "," and t.i > first.i), None)
        if comma is not None and comma.i + 1 < sent.end:
            after = comma.nbor(1)
            if after.lower_ == target and not (target == "so" and after.i + 1 < sent.end
                                               and after.nbor(1).pos_ in ("ADJ", "ADV", "DET") and after.nbor(1).lower_ != "we"):
                if target == "so" and after.i + 1 < sent.end and after.nbor(1).lower_ in ("that", "far", "much", "many", "long"):
                    return out
                out.append(_issue(sent, *_delete(after), "", "conjunction",
                                  "although_but" if target == "but" else "because_so"))
    for t in sent:
        if t.lower_ == "despite" and t.i + 1 < sent.end and t.nbor(1).lower_ == "of":
            out.append(_issue(sent, *_delete(t.nbor(1)), "", "conjunction", "despite_of"))
    return out


def _comparisons(sent) -> list[dict]:
    out = []
    for t in sent:
        if t.lower_ not in ("more", "most") or t.i + 1 >= sent.end:
            continue
        nxt = t.nbor(1)
        nlow = nxt.lower_
        if t.lower_ == "more" and (nxt.tag_ in ("JJR", "RBR") and nlow not in ("more", "less", "fewer", "rather", "further", "later", "other", "earlier", "longer")
                                    and (nlow.endswith("er") or nlow in ("better", "worse"))):
            if nxt.i + 1 < sent.end and nxt.nbor(1).pos_ == "NOUN" and nlow not in ("better", "worse"):
                continue  # "more older people": more of them
            out.append(_issue(sent, *_delete(t), "", "comparison", "double_comparative", word=nxt.text, extra=t.text))
        elif t.lower_ == "most" and nxt.tag_ == "JJS" and (nlow.endswith("est") or nlow in ("best", "worst")):
            out.append(_issue(sent, *_delete(t), "", "comparison", "double_comparative", word=nxt.text, extra=t.text))
    return out


def _collocations(sent) -> list[dict]:
    out = []
    for t in sent:
        if t.i + 1 >= sent.end:
            continue
        nxt = t.nbor(1)
        lemma, nlow = t.lemma_.lower(), nxt.lower_
        if t.pos_ == "VERB" and (lemma, nlow) in COLLOCATIONS and nxt.dep_ in ("prep", "advmod", "prt", "pcomp"):
            if lemma == "reach" and nlow == "to":
                continue
            if lemma == "approach" and nlow == "to":
                continue
            if lemma == "enter" and nlow == "into" and nxt.i + 1 < sent.end and nxt.nbor(1).lower_ in ("force", "an", "a", "negotiations", "agreement"):
                continue
            zh, en = COLLOCATIONS[(lemma, nlow)]
            out.append(_issue(sent, *_delete(nxt), "", "collocation", "collocation", why=zh, why_en=en))
            continue
        key = (t.lower_, nlow) if (t.lower_, nlow) in WRONG_PREP else (lemma, nlow)
        if key in WRONG_PREP and WRONG_PREP[key] and nxt.dep_ in ("prep", "agent") and nxt.head.i == t.i:
            if key[0] == "attention" and not (t.i > 0 and t.nbor(-1).lemma_ in ("pay", "more", "much", "little", "no", "close")):
                continue
            if key[0] == "arrive" and t.pos_ != "VERB":
                continue
            right = WRONG_PREP[key]
            out.append(_issue(sent, *_span(nxt), right, "collocation", "collocation",
                              why=f"固定搭配是 {key[0]} {right}。", why_en=f"The usual combination is “{key[0]} {right}”."))
            continue
        if t.pos_ == "VERB" and lemma == "listen" and nxt.pos_ in ("NOUN", "PROPN", "DET") and nxt.dep_ in ("dobj", "det", "compound") \
                and nlow not in ("carefully", "up", "out", "closely", "again", "here"):
            out.append(_issue(sent, *_span(t), f"{t.text} to", "collocation", "collocation",
                              why="listen 后面接宾语要加 to：listen to music。", why_en="“Listen” takes “to” before its object."))
            continue
        if t.pos_ == "VERB" and lemma == "explain" and nlow in ("me", "him", "her", "us", "them") and nxt.tag_ == "PRP" and nxt.i + 1 < sent.end \
                and nxt.nbor(1).pos_ in ("DET", "NOUN", "PRON", "SCONJ") and nxt.nbor(1).lower_ != "to":
            out.append(_issue(sent, *_span(nxt), f"to {nlow}", "collocation", "collocation",
                              why="explain 不能直接接人作宾语，要说 explain sth to sb。",
                              why_en="“Explain” doesn't take the person directly: “explain something to someone”."))
        if t.lower_ == "everyday" and t.pos_ != "ADJ" and (nxt.pos_ not in ("NOUN", "ADJ") or nxt.is_punct):
            out.append(_issue(sent, *_span(t), "every day", "collocation", "collocation",
                              why="everyday 是形容词（everyday life）；表示“每天”要分开写 every day。",
                              why_en="“Everyday” is an adjective (“everyday life”); “every day” means each day."))
    text = sent.text
    for pattern, better, zh, en in PHRASES:
        for m in re.finditer(pattern, text, re.I):
            start = sent.start_char + m.start()
            out.append({"start": start, "end": sent.start_char + m.end(), "better": _match_case(m.group(0), better),
                        "type": "collocation", "rule": "collocation", "why": zh, "whyEn": en, "trusted": True})
    return out


def _repeats(sent) -> list[dict]:
    out = []
    for t in sent:
        if t.i + 1 < sent.end and t.is_alpha and t.lower_ == t.nbor(1).lower_ and t.lower_ not in ("had", "that", "very", "so", "no", "bye", "ha", "knock", "far", "more", "really", "again", "many", "long", "is"):
            out.append(_issue(sent, *_delete(t.nbor(1)), "", "repeat", "repeat", word=t.text))
    return out


STRICT = False  # tests set this so a broken rule fails loudly
def _more(sent) -> list[dict]:
    out = []
    for t in sent:
        low = _lower(t)
        nxt = t.nbor(1) if t.i + 1 < sent.end else None
        # its important -> it's important
        if low == "its" and nxt is not None and (
                nxt.lower_ in ("a", "an", "the", "not", "been", "very", "so", "really", "time", "because", "also", "just", "always")
                or (nxt.pos_ == "ADJ" and (nxt.i + 1 >= sent.end or nxt.nbor(1).is_punct or nxt.nbor(1).lower_ in ("to", "that", "for", "when", "if", "because")))):
            out.append(_issue(sent, *_span(t), _match_case(t.text, "it's"), "verb", "its"))
        # It is good idea -> a good idea
        if t.pos_ == "NOUN" and t.tag_ == "NN" and low in COUNTABLE and t.dep_ in ("attr", "dobj") and not any(
                c.dep_ in ("det", "poss", "nummod", "compound", "conj") for c in t.children) and t.head.lemma_.lower() in ("be", "have", "make", "get", "find", "give", "need", "want", "buy", "choose", "become"):
            adjs = [c for c in t.children if c.dep_ == "amod" and c.i == t.i - 1 and c.tag_ == "JJ"
                    and c.lower_ not in ("more", "less", "much", "enough", "other", "such", "same", "few", "many", "most", "own", "whole", "next", "last", "only")]
            if adjs and low not in NOT_ARTICLE_AFTER and not (t.i + 1 < sent.end and t.nbor(1).lower_ in ("of", "to", "for")) \
                    and t.i > sent.start and t.nbor(-1).pos_ == "ADJ" and (t.i - 1 == sent.start or t.nbor(-2).pos_ not in ("DET", "PRON", "NUM", "ADJ", "NOUN", "PROPN", "ADP", "ADV", "CCONJ", "PUNCT")):
                first = adjs[0]
                art = "an" if (first.text[0].lower() in VOWELS and not AN_CONSONANT.match(first.text)) or AN_VOWEL.match(first.text) else "a"
                out.append(_issue(sent, *_span(first), f"{art} {first.text}", "article", "missing_article", noun=t.text,
                                  better=f"{art} {first.text} {t.text}", plural=plural(low)))
        # in Monday -> on Monday; on 2010 -> in 2010
        if low == "in" and nxt is not None and nxt.lower_ in ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday") \
                and not (nxt.i + 1 < sent.end and nxt.nbor(1).lower_ in ("s",)):
            out.append(_issue(sent, *_span(t), _match_case(t.text, "on"), "collocation", "collocation",
                              why="具体某一天（星期几、日期）前用 on：on Monday。", why_en="Use “on” with days and dates: “on Monday”."))
        if low == "on" and nxt is not None and re.fullmatch(r"(1[5-9]|20)\d\d", nxt.text) and t.head.pos_ in ("VERB", "AUX", "NOUN") \
                and not (nxt.i + 1 < sent.end and nxt.nbor(1).text in ("-", "–", "/")):
            out.append(_issue(sent, *_span(t), _match_case(t.text, "in"), "collocation", "collocation",
                              why="年份前用 in：in 2010。", why_en="Use “in” with years: “in 2010”."))
        # want go -> want to go
        if t.pos_ == "VERB" and t.lemma_.lower() in TO_VERBS and nxt is not None and nxt.tag_ == "VB" and nxt.pos_ == "VERB" \
                and nxt.lower_ not in NOUN_TOO and _exchange(nxt.lower_, "i") and (_exchange(nxt.lower_, "s") is None or (
                    nxt.i + 1 < sent.end and nxt.nbor(1).pos_ in ("DET", "PRON") and nxt.nbor(1).lower_ not in ("that", "which", "who"))) \
                and not (t.i > sent.start and t.nbor(-1).lower_ in ("to", "will", "would", "can", "could", "should", "might", "may", "must")
                         and t.lemma_.lower() == "help") and nxt.lower_ not in ("be",) or (
                t.pos_ == "VERB" and t.lemma_.lower() in TO_VERBS and nxt is not None and nxt.lower_ == "be" and nxt.tag_ == "VB"):
            out.append(_issue(sent, *_span(t), f"{t.text} to", "verb", "missing_to", verb=t.lemma_, better=f"{t.text} to {nxt.text}"))
        # to much -> too much
        if low == "to" and nxt is not None and nxt.lower_ == "much" and (
                nxt.i + 1 >= sent.end or nxt.nbor(1).pos_ in ("NOUN", "ADJ", "PUNCT")) and not (
                nxt.i + 1 < sent.end and nxt.nbor(1).lower_ in ("more", "less", "better", "worse", "of")):
            out.append(_issue(sent, *_span(t), _match_case(t.text, "too"), "collocation", "collocation",
                              why="表示“太多”是 too much。", why_en="“Too much” means more than is wanted."))
    return out


RULES = (_more, _agreement, _there_be, _number, _articles, _verbs, _tense, _conjunctions, _comparisons, _collocations, _repeats)


# rules about spelling rather than grammar: a speech recogniser chooses the spelling, and repeats are just speech
SPELLING_RULES = {"repeat", "its", "a_an"}
SPELLING_PATTERNS = ("alot", "now a", "everyday")


def check(text: str, lang: str = "zh-CN", spoken: bool = False) -> list[dict]:
    """Findings in reading order. Each: start/end (offsets in text), original, better (the replacement; "" means
    delete), type, typeName, rule, why, sentence (its offsets). Explanations are in Chinese when lang is Chinese
    (Simplified; the server converts to Traditional), otherwise English. spoken=True is for recognised speech."""
    if not text.strip():
        return []
    doc = annotate.nlp()(text[:20_000])
    found: list[dict] = []
    for sent in doc.sents:
        here = []
        for rule in RULES:
            try:
                here.extend(rule(sent))
            except Exception:  # noqa: BLE001 - a rule that trips over an odd parse must not stop the others
                if STRICT:
                    raise
                continue
        for item in here:
            item["sentence"] = [sent.start_char, sent.end_char]
        found.extend(here)
    found.sort(key=lambda f: (f["start"], -(f["end"] - f["start"])))
    chinese = languages.is_chinese(lang)
    out, last_end = [], -1
    for f in found:
        if f["start"] < last_end:  # overlapping findings: keep the first
            continue
        words = re.findall(r"[A-Za-z]+", ("" if f.pop("trusted", False) else text[f["start"]:f["end"]]) + " " + f["better"])
        if not all(known(w) for w in words):  # a misspelt word: its tag is a guess, so is any rule built on it
            continue
        last_end = f["end"]
        f["original"] = text[f["start"]:f["end"]]
        if f["original"] == f["better"]:
            continue
        if not chinese:
            f["why"] = f["whyEn"]
        f["typeName"] = TYPES[f["type"]][0 if chinese else 1]
        f.pop("whyEn", None)
        if spoken and (f["rule"] in SPELLING_RULES or f["original"].lower().startswith(SPELLING_PATTERNS)):
            continue
        out.append(f)
    return out


def corrected(text: str, findings: list[dict]) -> str:
    """The text with every finding applied."""
    for f in sorted(findings, key=lambda f: -f["start"]):
        text = text[:f["start"]] + f["better"] + text[f["end"]:]
    return re.sub(r" {2,}", " ", text)


# ------------------------------------------------------------------ range of structures

STRUCTURES = {
    "passive": ("被动语态", "Passive voice", "The data were collected in 2020."),
    "relative": ("定语从句", "Relative clauses", "People who work remotely…"),
    "conditional": ("条件句", "Conditionals", "If the government invested more…"),
    "concession": ("让步或对比从句", "Contrast clauses", "Although / While / Whereas…"),
    "noun_clause": ("名词性从句", "Noun clauses", "It is clear that… / What matters is…"),
    "participle": ("分词短语", "Participle phrases", "Compared with 2010, … / Having finished…"),
    "perfect": ("完成时", "Perfect tenses", "has increased / had risen"),
    "modal_perfect": ("情态动词完成式", "Modal perfects", "could have been avoided"),
    "inversion": ("倒装或强调句", "Inversion and cleft sentences", "Not only does… / It is … that…"),
}


def grammar_range(text: str, lang: str = "zh-CN") -> dict:
    """Which sentence structures the text uses, how often, and the share of sentences with a subordinate clause."""
    doc = annotate.nlp()(text[:20_000])
    counts = {k: 0 for k in STRUCTURES}
    sentences = complex_ = 0
    for sent in doc.sents:
        if not any(t.is_alpha for t in sent):
            continue
        sentences += 1
        found = set()
        words = [t for t in sent if not t.is_punct and not t.is_space]
        for t in sent:
            if t.dep_ == "auxpass":
                found.add("passive")
            if t.dep_ in ("relcl", "acl") and t.pos_ in ("VERB", "AUX") and t.tag_ != "VBN" and t.tag_ != "VBG" and t.tag_ != "TO":
                found.add("relative")
            if t.dep_ == "relcl":
                found.add("relative")
            if t.dep_ == "mark" and t.lower_ in ("if", "unless") and t.head.dep_ == "advcl":
                found.add("conditional")
            if t.dep_ == "mark" and t.lower_ in ("although", "though", "whereas", "while"):
                found.add("concession")
            if t.dep_ in ("ccomp", "csubj") and t.pos_ in ("VERB", "AUX") and any(
                    c.dep_ in ("mark", "nsubj", "dobj", "attr") and c.lower_ in ("that", "what", "whether", "how", "why", "if") for c in t.children):
                found.add("noun_clause")
            if t.dep_ == "advcl" and t.tag_ in ("VBG", "VBN") and not any(c.dep_ in ("mark", "aux", "auxpass", "nsubj") for c in t.children):
                found.add("participle")
            if t.lemma_ == "have" and t.dep_ == "aux" and t.head.tag_ == "VBN" and not any(c.tag_ == "MD" for c in t.head.children):
                found.add("perfect")
            if t.lemma_ == "have" and t.dep_ == "aux" and t.head.tag_ == "VBN" and any(c.tag_ == "MD" for c in t.head.children):
                found.add("modal_perfect")
        if len(words) > 2 and words[0].lower_ in ("not", "never", "rarely", "seldom", "only", "hardly", "little") and any(
                t.dep_ == "aux" and t.i < words[0].head.i and t.i > words[0].i for t in sent):
            found.add("inversion")
        if len(words) > 2 and words[0].lower_ == "had" and words[0].dep_ == "aux" and words[0].head.dep_ == "advcl":
            found.add("inversion")
            found.add("conditional")
        if len(words) > 3 and words[0].lower_ == "it" and words[1].lemma_ == "be" and any(t.lower_ == "that" and t.dep_ in ("mark", "nsubj", "dobj") for t in sent) and \
                words[2].pos_ in ("PROPN", "NOUN", "PRON", "ADP"):
            found.add("inversion")
        for k in found:
            counts[k] += 1
        if any(t.dep_ in ("advcl", "relcl", "ccomp", "csubj", "acl") for t in sent):
            complex_ += 1
    chinese = languages.is_chinese(lang)
    items = [{"key": k, "name": v[0] if chinese else v[1], "example": v[2], "count": counts[k]} for k, v in STRUCTURES.items()]
    return {"sentences": sentences, "complex": complex_, "complexShare": round(complex_ / sentences, 2) if sentences else 0,
            "words": sum(1 for t in doc if t.is_alpha), "structures": items,
            "used": sum(1 for i in items if i["count"]), "missing": [i["name"] for i in items if not i["count"]]}


# ------------------------------------------------------------------ the learner's grammar mistakes

BOOK_PATH = LIBRARY_DIR / "grammar.json"
_book_lock = threading.Lock()
MAX_CARDS = 500
MAX_SESSIONS = 200


def _read_book() -> dict:
    try:
        data = json.loads(BOOK_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_book(book: dict) -> None:
    BOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = BOOK_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(book, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(BOOK_PATH)


def sentence_cards(text: str, findings: list[dict]) -> list[dict]:
    """One card per sentence that has findings: the sentence, its corrected version and what was wrong."""
    by_sentence: dict[tuple, list[dict]] = {}
    for f in findings:
        by_sentence.setdefault(tuple(f["sentence"]), []).append(f)
    cards = []
    for (start, end), items in by_sentence.items():
        sentence = text[start:end].strip()
        if not 3 <= len(sentence.split()) <= 60:
            continue
        local = [{**f, "start": f["start"] - start - (len(text[start:end]) - len(text[start:end].lstrip())),
                  "end": f["end"] - start - (len(text[start:end]) - len(text[start:end].lstrip()))} for f in items]
        cards.append({"id": hashlib.sha1(sentence.encode()).hexdigest()[:12], "sentence": sentence,
                      "corrected": corrected(sentence, local),
                      "fixes": [{"original": f["original"], "better": f["better"], "type": f["type"],
                                 "typeName": f["typeName"], "why": f["why"]} for f in items]})
    return cards


def record(text: str, findings: list[dict], source: str, words: int | None = None) -> None:
    """Remember an essay's or answer's findings: a session for the statistics, and its sentences as cards to
    practise. A sentence already in the book keeps its review progress."""
    now = int(time.time())
    with _book_lock:
        book = _read_book()
        sessions = book.get("sessions", [])
        counts: dict[str, int] = {}
        for f in findings:
            counts[f["type"]] = counts.get(f["type"], 0) + 1
        sessions.append({"at": now, "source": source, "words": words or len(re.findall(r"[A-Za-z']+", text)),
                         "counts": counts})
        book["sessions"] = sessions[-MAX_SESSIONS:]
        cards = {c["id"]: c for c in book.get("cards", [])}
        for card in sentence_cards(text, findings):
            if card["id"] not in cards:
                cards[card["id"]] = {**card, "source": source, "at": now}
        book["cards"] = sorted(cards.values(), key=lambda c: -c["at"])[:MAX_CARDS]
        _write_book(book)


def statistics(lang: str = "zh-CN") -> dict:
    """Errors by type: how many in the last three essays/answers against the three before (per 100 words)."""
    book = _read_book()
    sessions = book.get("sessions", [])
    chinese = languages.is_chinese(lang)

    def rate(group):
        words = sum(s.get("words") or 0 for s in group)
        totals: dict[str, int] = {}
        for s in group:
            for k, v in s.get("counts", {}).items():
                totals[k] = totals.get(k, 0) + v
        return totals, words

    recent, recent_words = rate(sessions[-3:])
    before, before_words = rate(sessions[-6:-3])
    overall, _ = rate(sessions)
    types = []
    for k, n in sorted(overall.items(), key=lambda kv: -kv[1]):
        if k not in TYPES:
            continue
        now_rate = recent.get(k, 0) / recent_words * 100 if recent_words else 0
        old_rate = before.get(k, 0) / before_words * 100 if before_words else None
        trend = None if old_rate is None else ("down" if now_rate < old_rate * 0.8 else "up" if now_rate > old_rate * 1.25 else "same")
        types.append({"type": k, "name": TYPES[k][0 if chinese else 1], "total": n, "recent": recent.get(k, 0),
                      "per100": round(now_rate, 1), "trend": trend})
    return {"sessions": len(sessions), "types": types}


def _normal(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower().replace("’", "'"))


def due(now: float | None = None) -> list[dict]:
    now = time.time() if now is None else now
    return [c for c in _read_book().get("cards", []) if (c.get("srs") or {}).get("due", 0) <= now]


def answer(card_id: str, typed: str, lang: str = "zh-CN") -> dict | None:
    """Check a rewrite of a card's sentence. Right when it is close to the correction and none of the original
    mistakes are left; the card is then scheduled like a word in review (SM-2), and comes back soon when wrong."""
    from . import review

    with _book_lock:
        book = _read_book()
        card = next((c for c in book.get("cards", []) if c["id"] == card_id), None)
        if card is None:
            return None
        rewrite, target = _normal(typed), _normal(card["corrected"])
        close = difflib.SequenceMatcher(None, rewrite, target).ratio() >= 0.85
        still = [f for f in check(typed, lang) if f["type"] in {x["type"] for x in card["fixes"]}]
        right = bool(rewrite) and close and not still
        card["srs"] = review.schedule(card.get("srs"), "good" if right else "again", time.time())
        card["tries"] = card.get("tries", 0) + 1
        _write_book(book)
    return {"right": right, "corrected": card["corrected"], "left": [f["original"] for f in still],
            "next": card["srs"]["due"]}


def delete_card(card_id: str) -> bool:
    with _book_lock:
        book = _read_book()
        cards = [c for c in book.get("cards", []) if c["id"] != card_id]
        if len(cards) == len(book.get("cards", [])):
            return False
        book["cards"] = cards
        _write_book(book)
    return True


def overview(lang: str = "zh-CN") -> dict:
    cards = _read_book().get("cards", [])
    return {"due": due(), "total": len(cards), "stats": statistics(lang)}
