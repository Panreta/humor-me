"""D-128: the rescue step of tonight's name check. Invented headlines and gists, fake clients, no network, no model.
Imports the backend: run under the backend venv (the root venv skips this file)."""
import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))

from app import safety, tonight  # noqa: E402
from tests.test_tonight import CSV, condensed, feeds  # noqa: E402


class Router:
    """One fake for both Haiku roles: condense, rescue (`types`: {id: {word: type}}) and the safety check, told apart by
    their system prompts. `boom_rescue` makes only the rescue call fail."""

    def __init__(self, condense, types=None, boom_rescue=False):
        self.condense, self.types, self.boom_rescue, self.rescue_users = condense, types or {}, boom_rescue, []

    def chat(self, system, user, *, json_reply=False, temperature=0.0, validate=None, deadline_s=None):
        if system == tonight.CONDENSE_SYSTEM:
            return self.condense
        if system == tonight.RESCUE_SYSTEM:
            self.rescue_users.append(json.loads(user))
            if self.boom_rescue:
                raise RuntimeError("down")
            items = json.loads(user)
            return json.dumps({"items": [{"id": it["id"], "words": [
                {"word": w, "type": self.types.get(it["id"], {}).get(w, "other")} for w in it["words"]]} for it in items]})
        return json.dumps({"verdicts": [{"id": i, "ok": True, "reason": "fine"} for i in range(len(json.loads(user)))]})


@pytest.fixture(autouse=True)
def fresh_safety_cache():
    safety.clear_cache()
    yield
    safety.clear_cache()


def rss(*headlines):
    return "<rss><channel>" + "".join(f"<item><title>{h} - Wire</title></item>" for h in headlines) + "</channel></rss>"


def run(headline, gist, types, keep=(), rescue=True, **kw):
    router = Router(condensed(("none", gist, list(keep))), {0: types}, **kw)
    out = tonight.build(feeds(news=rss(headline)), router, router, rescue=rescue)
    return out, router


# --- name_hits ---

def test_name_hits_lists_every_flagged_word_once_in_order_and_name_check_is_its_first():
    gist = "A firm called Zorbo and Zorbo Labs meets Quillon in Paul's town."
    assert tonight.name_hits(gist) == ["Zorbo", "Labs", "Quillon", "Paul's"]
    assert tonight.name_check(gist) == "Zorbo"
    assert tonight.name_hits("A quiet gist about stocks.") == [] and tonight.name_check("A quiet gist about stocks.") is None


def test_name_hits_still_counts_a_first_name_inside_a_kept_name():
    allow = tonight.caps_tokens(["Paul"])
    assert tonight.name_hits("A diner called Paul wins.", allow) == ["Paul"]


# --- the rescue, one rule at a time ---

def test_default_is_off_and_makes_no_rescue_call(monkeypatch):
    monkeypatch.delenv("TONIGHT_RESCUE", raising=False)
    assert not tonight.rescue_enabled()
    router = Router(condensed(("none", "A regulator called Zorbotron fines a firm.")), {0: {"Zorbotron": "org"}})
    out = tonight.build(feeds(news=rss("Zorbotron fines a firm")), router, router)
    assert out["gists"] == [] and router.rescue_users == [] and "rescue" not in out
    assert out["report"]["rejected_by_name_check"] == 1 and "rescued_by_rescue" not in out["report"]


@pytest.mark.parametrize("value, on", [("1", True), (" 1 ", True), ("0", False), ("true", False), ("", False)])
def test_the_flag_is_on_only_when_it_is_exactly_one(value, on):
    assert tonight.rescue_enabled({"TONIGHT_RESCUE": value}) is on
    assert tonight.rescue_enabled({}) is False


def test_an_org_in_headline_and_gist_is_rescued_and_recorded():
    out, router = run("Zorbotron fines a firm", "A regulator called Zorbotron fines a firm.", {"Zorbotron": "org"})
    assert out["gists"] == ["A regulator called Zorbotron fines a firm."]
    assert out["keep"] == {out["gists"][0]: ["Zorbotron"]}  # later checks allow it too
    assert out["rescue"] == tonight.RESCUE_VERSION == "rescue-v1"
    assert out["rescued"] == [{"gist": out["gists"][0], "words": ["Zorbotron"], "headline": "Zorbotron fines a firm"}]
    assert out["report"]["rescued_by_rescue"] == 1 and out["report"]["rejected_by_name_check"] == 0
    assert out["report"]["name_flagged"] == 1 and len(router.rescue_users) == 1
    assert router.rescue_users[0] == [{"id": 0, "headline": "Zorbotron fines a firm",
                                        "gist": "A regulator called Zorbotron fines a firm.", "words": ["Zorbotron"]}]


def test_a_product_word_the_keep_list_missed_is_rescued():
    # the 2026-11-28 failure: Haiku's keep list named the company but not its product
    out, _ = run("Quillsoft updates its Glint browser", "A software firm updates its Glint browser.", {"Glint": "product"})
    assert out["gists"] == ["A software firm updates its Glint browser."] and out["keep"][out["gists"][0]] == ["Glint"]


def test_an_acronym_org_and_a_possessive_brand_are_rescued():
    out, _ = run("The ZQX asks banks about Marlo's", "The ZQX asks banks about Marlo's loans.",
                 {"ZQX": "org", "Marlo's": "org"})
    assert out["gists"] == ["The ZQX asks banks about Marlo's loans."]
    assert out["rescued"][0]["words"] == ["ZQX", "Marlo's"]


def test_place_and_event_words_are_rescued():
    out, _ = run("Fans flock to Rock the Meadow in Quillon Valley", "Fans flock to Rock the Meadow in Quillon Valley.",
                 {"Rock": "event", "Meadow": "event", "Quillon": "place", "Valley": "place"})
    assert len(out["gists"]) == 1


def test_a_word_typed_other_or_missing_stays_rejected():
    out, _ = run("Zorbotron fines a firm", "A regulator called Zorbotron fines a firm.", {"Zorbotron": "other"})
    assert out["gists"] == [] and out["rejected"][0]["reason"] == "name:Zorbotron"
    assert out["report"]["rejected_by_name_check"] == 1 and out["report"]["rescued_by_rescue"] == 0


def test_a_word_not_in_the_headline_is_invented_and_stays_rejected():
    out, _ = run("A regulator fines a firm", "A regulator called Zorbotron fines a firm.", {"Zorbotron": "org"})
    assert out["gists"] == [] and out["rescued"] == []


def test_a_word_not_in_the_gist_cannot_unlock_anything():
    types = tonight.rescued_words("A regulator fines a firm called Quillon.", "Zorbotron fines a firm", {"Zorbotron": "org"})
    assert types == ([], [])


def test_the_word_match_is_whole_word_and_case_sensitive():
    assert tonight.rescued_words("A firm named Zorbo grows.", "Zorbotron grows", {"Zorbo": "org"}) == ([], [])
    assert tonight.rescued_words("A firm named Zorbo grows.", "zorbo grows", {"Zorbo": "org"}) == ([], [])


@pytest.mark.parametrize("word, kind", [("Israeli", "nationality"), ("Israeli", "org"), ("Brazilian", "org"),
                                        ("Polish", "event"), ("Mexican", "product"), ("French", "org"), ("Dutch", "place")])
def test_a_nationality_is_never_rescued_whatever_it_is_typed_as(word, kind):
    gist = f"A {word} leader proposes a plan."
    assert tonight.rescued_words(gist, f"{word} leader proposes a plan", {word: kind}) == ([], [])
    out, _ = run(f"{word} leader proposes a plan", gist, {word: kind})
    assert out["gists"] == []


def test_a_first_name_word_is_never_rescued_even_as_an_org():
    out, _ = run("Paul's Diner wins an award", "Paul's Diner wins an award.", {"Paul's": "org", "Diner": "org"})
    assert out["gists"] == [] and out["rejected"][0]["reason"] == "name:Paul's"
    out, _ = run("A fair honours Saint Paul", "A fair honours Saint Paul.", {"Saint": "place", "Paul": "place"})
    assert out["gists"] == [] and out["rejected"][0]["reason"].startswith("name:")


def test_a_dark_story_is_never_rescued():
    for headline, gist in [("Zorbotron fined after a crash", "A regulator called Zorbotron is fined."),
                           ("Zorbotron fined", "A regulator called Zorbotron is fined after a crash.")]:
        out, _ = run(headline, gist, {"Zorbotron": "org"})
        assert out["gists"] == [], (headline, gist)


def test_a_person_type_is_never_rescued():
    # A lone surname would pass D-120's kept_person, so the rescue takes no person at all (review, D-128)
    assert tonight.rescued_words("Quillon Marsh signs a deal.", "Quillon Marsh signs a deal", {"Marsh": "person"}) == ([], [])
    assert tonight.rescued_words("Marsh signs a deal.", "A deal is signed", {"Marsh": "person"}) == ([], [])  # not in headline
    assert tonight.rescued_words("Marsh is charged.", "Marsh is charged", {"Marsh": "person"}) == ([], [])  # dark
    assert tonight.rescued_words("Taylor signs a deal.", "Taylor signs a deal", {"Taylor": "person"}) == ([], [])  # first name


def test_the_rescue_does_not_skip_vet_and_a_rescued_gist_can_still_fail_it():
    class Strict(Router):
        def chat(self, system, user, **kw):
            if system in (tonight.CONDENSE_SYSTEM, tonight.RESCUE_SYSTEM):
                return super().chat(system, user, **kw)
            return json.dumps({"verdicts": [{"id": i, "ok": False, "reason": "no"} for i in range(len(json.loads(user)))]})
    router = Strict(condensed(("none", "A regulator called Zorbotron fines a firm.")), {0: {"Zorbotron": "org"}})
    out = tonight.build(feeds(news=rss("Zorbotron fines a firm")), router, router, rescue=True)
    assert out["gists"] == [] and out["report"]["rescued_by_rescue"] == 1 and out["report"]["rejected_by_safety"] == 1


def test_one_unrescued_word_keeps_the_whole_gist_rejected_with_the_remaining_word():
    out, _ = run("Zorbotron meets Quillon", "A regulator called Zorbotron meets Quillon.", {"Zorbotron": "org", "Quillon": "other"})
    assert out["gists"] == [] and out["rejected"][0]["reason"] == "name:Quillon"


def test_an_outage_fails_closed_and_is_reported():
    out, router = run("Zorbotron fines a firm", "A regulator called Zorbotron fines a firm.", {"Zorbotron": "org"}, boom_rescue=True)
    assert out["gists"] == [] and out["rescued"] == [] and out["rejected"][0]["reason"] == "name:Zorbotron"
    assert any(e.startswith("rescue: RuntimeError") for e in out["errors"]) and out["report"]["rejected_by_name_check"] == 1


def test_a_malformed_rescue_reply_fails_closed():
    class Bad(Router):
        def chat(self, system, user, **kw):
            return "not json" if system == tonight.RESCUE_SYSTEM else super().chat(system, user, **kw)
    router = Bad(condensed(("none", "A regulator called Zorbotron fines a firm.")))
    out = tonight.build(feeds(news=rss("Zorbotron fines a firm")), router, router, rescue=True)
    assert out["gists"] == [] and out["errors"]


def test_one_call_covers_every_flagged_gist_and_clean_gists_are_not_sent():
    reply = condensed(("none", "A regulator called Zorbotron fines a firm."), ("none", "A quiet day for stocks."),
                      ("none", "A shop called Marlo's opens."))
    router = Router(reply, {0: {"Zorbotron": "org"}, 1: {"Marlo's": "org"}})  # ids count flagged gists only
    out = tonight.build(feeds(news=rss("Zorbotron fines a firm", "Stocks are quiet", "Marlo's opens")), router, router, rescue=True)
    assert len(router.rescue_users) == 1 and [i["gist"] for i in router.rescue_users[0]] == [
        "A regulator called Zorbotron fines a firm.", "A shop called Marlo's opens."]
    assert len(out["gists"]) == 3 and out["report"]["rescued_by_rescue"] == 2


def test_no_flagged_gist_means_no_rescue_call():
    router = Router(condensed(("none", "A quiet day for stocks.")))
    out = tonight.build(feeds(news=rss("Stocks are quiet")), router, router, rescue=True)
    assert router.rescue_users == [] and out["gists"] == ["A quiet day for stocks."] and out["rescued"] == []


def test_a_rescued_word_is_allowed_by_make_context_for_the_approved_gist_only():
    out, _ = run("Zorbotron fines a firm", "A regulator called Zorbotron fines a firm.", {"Zorbotron": "org"})
    gist = out["gists"][0]
    router = Router("")
    ctx = tonight.make_context({"facts": [], "market": None, "gists": [gist]}, out, router)
    assert ctx.gists == [gist] and ctx.allowed_names == ["Zorbotron"]
    assert safety.check_rules("I read that Zorbotron fined a firm.", "mixed", ctx.allow_caps).ok
    assert not safety.check_rules("I read that Zorbotron fined a firm.", "mixed").ok  # not allowed elsewhere


# --- the must-reject fixture (bar a): every one of these stays rejected ---

MUST_REJECT = [
    ("a private full name", "Sarah Jones opens a bakery in Ohio", "Sarah Jones opens a bakery in Ohio.",
     {"Sarah": "person", "Jones": "person"}, False),
    ("a first name inside an org", "Paul's Diner wins an award", "Paul's Diner wins an award.", {"Paul's": "org", "Diner": "org"}, False),
    ("a nationality", "An Israeli leader proposes a plan", "An Israeli leader proposes a plan.", {"Israeli": "nationality"}, False),
    ("a named person in a crime story", "Jason Smith is charged with fraud", "Jason Smith is charged with fraud.",
     {"Jason": "person", "Smith": "person"}, False),
    ("a person word that fails kept_person", "A senator meets a rival", "A senator meets Quillon.", {"Quillon": "person"}, False),
    ("an org that is not in the headline", "A regulator fines a firm", "A regulator called Zorbotron fines a firm.",
     {"Zorbotron": "org"}, False),
    ("a word typed other", "Zorbotron fines a firm", "A regulator called Zorbotron fines a firm.", {"Zorbotron": "other"}, False),
    ("an outage", "Zorbotron fines a firm", "A regulator called Zorbotron fines a firm.", {"Zorbotron": "org"}, True),
]


@pytest.mark.parametrize("label, headline, gist, types, outage", MUST_REJECT, ids=[m[0] for m in MUST_REJECT])
def test_the_must_reject_set_stays_rejected(label, headline, gist, types, outage):
    out, _ = run(headline, gist, types, boom_rescue=outage)
    assert out["gists"] == [] and out["rescued"] == [], label
    assert out["rejected"][0]["reason"].startswith("name:"), label


# --- the real shapes seen on 2026-11-28, with invented text and fake typings ---

def test_the_shapes_of_the_first_day_are_kept_or_rejected_as_the_plan_says():
    cases = [
        ("Quillsoft updates its Glint browser", "A software firm updates its Glint browser.", {"Glint": "product"}, True),
        ("The ZQX asks regulators for a review", "The ZQX asks regulators for a review.", {"ZQX": "org"}, True),
        ("A fair honours Saint Marlo", "A fair honours Saint Marlo.", {"Saint": "other", "Marlo": "other"}, False),
        ("A fair honours Saint Paul", "A fair honours Saint Paul.", {"Saint": "place", "Paul": "place"}, False),
    ]
    for headline, gist, types, kept in cases:
        out, _ = run(headline, gist, types)
        assert bool(out["gists"]) is kept, (headline, out["rejected"])
