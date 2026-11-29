"""Offline grammar checks (grammar.py): each rule finds its error, leaves correct English alone, and the
mistakes become practice cards and statistics."""
import json
import time
from types import SimpleNamespace

import pytest

from ielts_study import grammar


@pytest.fixture(autouse=True)
def strict(monkeypatch):
    monkeypatch.setattr(grammar, "STRICT", True)  # a rule that raises fails the test instead of going quiet


def fixes(text, **options):
    return [(f["original"].strip(), f["better"]) for f in grammar.check(text, **options)]


@pytest.mark.parametrize("text, expected", [
    ("Nowadays, more and more people chooses to live in big cities.", ("chooses", "choose")),
    ("The number of students have increased dramatically since 2010.", ("have", "has")),
    ("People who lives in the countryside are healthier.", ("lives", "live")),
    ("Everyone have a phone.", ("have", "has")),
    ("Recently scientist have found a new method.", ("scientist have", "scientists have")),
    ("There is many people in the park.", ("is", "are")),
    ("There have many people in the park.", ("There have", "There are")),
    ("There are many advantage of studying abroad.", ("advantage", "advantages")),
    ("He has three child.", ("child", "children")),
    ("He is one of the best student.", ("student", "students")),
    ("Every students must attend.", ("students", "student")),
    ("This problems are serious.", ("This", "These")),
    ("The informations are useful.", ("informations", "information")),
    ("It is a useful information.", ("a", "")),
    ("It was a interesting day.", ("a", "an")),
    ("It is good idea.", ("good", "a good")),
    ("I am agree with this statement.", ("am agree", "agree")),
    ("I am not agree with this.", ("am not agree", "do not agree")),
    ("She can speaks English.", ("speaks", "speak")),
    ("He didn't went home.", ("went", "go")),
    ("I want to went home.", ("went", "go")),
    ("I want go home.", ("want", "want to")),
    ("The letter was wrote by him.", ("wrote", "written")),
    ("I enjoy to swim.", ("to swim", "swimming")),
    ("I look forward to hear from you.", ("hear", "hearing")),
    ("They made him to work late.", ("to", "")),
    ("He suggested me to apply.", ("me to apply", "that I apply")),
    ("If I will have time, I will visit my grandparents.", ("will have", "have")),
    ("When I will grow up, I will be a doctor.", ("will grow", "grow")),
    ("I have seen him yesterday.", ("have seen", "saw")),
    ("I have visited Paris two years ago.", ("have visited", "visited")),
    ("Although the price is high, but many people still buy it.", ("but", "")),
    ("Because it rained, so we stayed home.", ("so", "")),
    ("Despite of the rain, we went.", ("of", "")),
    ("People who live in the countryside are more healthier.", ("more", "")),
    ("We discussed about the plan.", ("about", "")),
    ("I listen music every day.", ("listen", "listen to")),
    ("I study English everyday.", ("everyday", "every day")),
    ("In my point of view, it is wrong.", ("In my point of view", "From my point of view")),
    ("I have alot of homework.", ("alot", "a lot")),
    ("Its important to study.", ("Its", "It's")),
    ("I will see you in Monday.", ("in", "on")),
    ("I want find a job.", ("want", "want to")),
    ("My major are computer science.", ("are", "is")),
    ("If a company will allow remote work, staff are happier.", ("will allow", "allows")),
    ("If a company will allow remote work, its staff are often happier. I am agree that it helps.", ("am agree", "agree")),
])
def test_each_rule_finds_its_error(text, expected):
    assert expected in fixes(text)


@pytest.mark.parametrize("text", [
    "Not only does regular exercise improve physical health, but it also reduces stress.",
    "Had the government invested earlier, the crisis could have been avoided.",
    "Those who work remotely often report higher levels of job satisfaction.",
    "Data on the three countries were collected between 2000 and 2020.",
    "Honestly, I'm not really into sports, but I do enjoy hiking at weekends.",
    "Remembering facts is not only about storage.",
    "Twenty years is too short a time to prove the problem.",
    "Brain studies show activity shifts towards structures deeper in the brain that control automatic actions.",
    "Everybody would, in the end, benefit from their experience.",
    "I need help with my essay.",
    "It has its own rules.",
    "They have good reason to worry.",
    "I gave it to much more people.",
    "If you know whether he will come, tell me.",
    "I don't know if he will come.",
    "A student who tutors learns to explain ideas clearly.",
    "Most scientists say these bass play a significant role.",
    "We consume the most wood in the region.",
    "The busiest time is between 8 am and 9 am.",
    "The woman explains her reality.",
    "So I think we can not live if they did not developped.",  # misspelt words are left alone
])
def test_correct_english_is_left_alone(text):
    assert fixes(text) == []


def test_offsets_point_at_the_text_and_corrections_apply():
    text = "My friends is kind. I has a car.\nThe number of cars have grown."
    found = grammar.check(text)
    assert [text[f["start"]:f["end"]] for f in found] == [f["original"] for f in found]
    assert grammar.corrected(text, found) == "My friends are kind. I have a car.\nThe number of cars has grown."
    assert all(f["why"] and f["typeName"] == grammar.TYPES[f["type"]][0] for f in found)


def test_explanations_follow_the_language():
    [f] = grammar.check("Everyone have a phone.", lang="en")
    assert f["typeName"] == "Subject–verb agreement" and "singular" in f["why"]


def test_speech_skips_spelling_rules():
    text = "I I think its a good idea and I study everyday."
    assert {"repeat", "its"} & {f["rule"] for f in grammar.check(text)}
    assert not {"repeat", "its"} & {f["rule"] for f in grammar.check(text, spoken=True)}


def test_grammar_range_counts_structures():
    r = grammar.grammar_range("The data were collected in 2020. People who work remotely are happier. "
                              "If the government invested more, crime would fall. Although it is cheap, few buy it.")
    used = {s["key"] for s in r["structures"] if s["count"]}
    assert {"passive", "relative", "conditional", "concession"} <= used
    assert r["sentences"] == 4 and r["complexShare"] == 0.75


def test_mistakes_become_cards_and_statistics():
    essay = "I am agree with this statement. The number of students have increased. This is fine."
    grammar.record(essay, grammar.check(essay), "writing")
    book = grammar.overview()
    assert book["total"] == 2 and len(book["due"]) == 2
    assert {c["corrected"] for c in book["due"]} == {"I agree with this statement.", "The number of students has increased."}
    types = {t["type"]: t["total"] for t in book["stats"]["types"]}
    assert types == {"verb": 1, "agreement": 1}
    grammar.record(essay, grammar.check(essay), "writing")  # the same sentences again: no duplicates
    assert grammar.overview()["total"] == 2 and grammar.statistics()["sessions"] == 2


def test_a_card_is_right_only_when_the_mistake_is_gone():
    essay = "The number of students have increased since 2010."
    grammar.record(essay, grammar.check(essay), "writing")
    [card] = grammar.due()
    wrong = grammar.answer(card["id"], "The number of students have increased since 2010.")
    assert wrong["right"] is False and wrong["left"] == ["have"] and wrong["next"] - time.time() < 3600
    right = grammar.answer(card["id"], "the number of students has increased since 2010")
    assert right["right"] is True and right["next"] - time.time() > 12 * 3600
    assert grammar.due() == []
    assert grammar.delete_card(card["id"]) and grammar.overview()["total"] == 0


def test_essay_without_api_gets_the_local_check(tmp_path, monkeypatch):
    from ielts_study import server, writing

    monkeypatch.setattr(writing, "WRITING_DIR", tmp_path / "writing")
    monkeypatch.setattr(server, "load_settings", lambda: SimpleNamespace(engine="local"))
    monkeypatch.setattr(server.i18n, "load", lambda accept=None: {"ui": "zh-CN", "native": "zh-CN", "zh": "zh-CN"})
    import threading
    from http.server import ThreadingHTTPServer
    from urllib.request import Request, urlopen

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(SimpleNamespace(dic=None, pipeline=None)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{httpd.server_port}"
        essay = ("Nowadays more and more people chooses to live in big cities. " * 3 +
                 "In my opinion, the government should spend more money on public transport because it helps everyone. " * 3)
        body = json.dumps({"taskId": "", "kind": "task2", "prompt": "Discuss.", "essay": essay}).encode()
        req = Request(base + "/api/writing/mark", data=body, method="POST",
                      headers={"Content-Type": "application/json", "Origin": base})
        with urlopen(req, timeout=20) as r:
            entry = json.loads(r.read())
        assert entry["result"]["local"] is True and entry["result"]["overall"] is None
        assert ("chooses", "choose") in {(f["original"], f["better"]) for f in entry["result"]["grammar"]}
        assert entry["result"]["range"]["sentences"] == 6
        with urlopen(base + "/api/grammar", timeout=5) as r:
            assert json.loads(r.read())["total"] == 1
    finally:
        httpd.shutdown()
