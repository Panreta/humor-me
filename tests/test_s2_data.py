"""Exp 44 / D-132, data side: topics-v2, gist-v2, the pool, the opener and topic caps, the data gate. No model, no network."""
import collections
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from app import generate, safety  # noqa: E402
from app import material as app_material  # noqa: E402
from app import tonight  # noqa: E402
from sim import dpo_pairs as dp  # noqa: E402
from sim import s2_data as s2  # noqa: E402
from tests.test_dpo_pairs import FakeOllama  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_safety_cache():
    safety.clear_cache()
    yield
    safety.clear_cache()


# --- topics-v2 -----------------------------------------------------------------------------------------------------------

def raw_v2():
    return app_material._load("topics-v2", "topics")


def test_topics_v2_has_v1_rewritten_plus_about_400_new_and_keeps_robot_life_small():
    v1 = app_material.load_topics("topics-v1")
    v2 = app_material.load_topics("topics-v2")
    names = [t for t, _, _ in v2]
    assert len(set(n.lower() for n in names)) == len(names), "a topic is listed twice"
    assert len(v2) - len(v1) >= 380
    assert {src for _, _, src in v2} == {"everyday", "robot_life"}
    assert sum(src == "robot_life" for _, _, src in v2) <= 0.15 * len(v2)
    assert [a for _, a, _ in v2[:len(v1)]] == [a for _, a, _ in v1], "adult tags carry over"
    assert any(adult for _, adult, _ in v2) and app_material.LIST_ID == "topics-v1", "the live list must stay v1"


def test_the_129_v1_topics_are_rewritten_tagged_and_keep_their_original_string():
    raw, v1 = raw_v2(), app_material._load("topics-v1", "topics")
    tagged = [r for r in raw if r.get("v1")]
    assert len(tagged) == len(v1) == 129 and raw[:129] == tagged and not any(r.get("v1") for r in raw[129:])
    assert [r["v1_topic"] for r in tagged] == [t["topic"] for t in v1]
    plain = [r for r, o in zip(tagged, v1) if o.get("from", "everyday") == "everyday"]
    assert len(plain) == 111 and all(r["topic"] != r["v1_topic"] for r in plain), "every plain v1 topic is rewritten"
    assert s2.v1_tagged() >= {r["topic"] for r in tagged} | {r["v1_topic"] for r in tagged}


def test_no_framing_phrase_is_over_10_percent_and_no_ending_repeats_more_than_twice():
    names = [t for t, _, _ in app_material.load_topics("topics-v2")]
    firsts = collections.Counter(" ".join(n.split()[:2]).lower() for n in names)
    assert max(firsts.values()) <= 0.10 * len(names), firsts.most_common(3)
    ends = collections.Counter(n.rsplit(sep, 1)[1] for n in names for sep in (", ", ": ") if sep in n)
    assert max(ends.values()) <= 2, ends.most_common(3)


def test_topics_v2_has_no_hardware_or_body_topics():
    banned = s2.HARDWARE_WORDS
    bodies = ("weight", "diet", "fat ", "skinny", "ugly", "wrinkle", "disease", "diagnos", "symptom", "sick", "cancer")
    for t, _, _ in app_material.load_topics("topics-v2"):
        assert not banned.search(t), t
        assert not any(b in t.lower() for b in bodies), t


# --- the opener stem -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("line,expected", [
    ("I just got a notification.", "i just"),
    ("“I just” got one", "i just"),
    ("I’m a robot, apparently.", "i'm a"),
    ("  Wow!  ", "wow"),
    ("", ""),
    ("So, I was built to wait.", "so i"),
])
def test_stem_is_two_lowercase_words_with_straight_quotes(line, expected):
    assert s2.stem(line) == expected


# --- the caps ------------------------------------------------------------------------------------------------------------

def cand(i, stems, subject=None):
    return {"id": f"t{i:04d}", "subject": subject or f"topic {i}",
            "threads": [{"k": k, "stem": s, "line1": s, "raw": f"raw {i} {k}"} for k, s in enumerate(stems)], "request": "r"}


def shares(chosen, key):
    c = collections.Counter(key(x) for x in chosen)
    return max(c.values()) / len(chosen)


def test_stem_cap_falls_back_to_the_next_best_thread():
    cands = [cand(i, ["i just", f"other {i % 40}"]) for i in range(200)]
    chosen, report = s2.select(cands)
    assert len(chosen) == 200, "every bit has an under-cap second thread"
    assert shares(chosen, lambda x: x[1]["stem"]) <= 0.05
    assert any(t["k"] == 1 for _, t in chosen) and any(t["k"] == 0 for _, t in chosen)
    assert report["dropped"] == {}


def test_a_bit_whose_threads_all_open_with_a_full_stem_is_dropped():
    cands = [cand(i, ["i just", "i just"]) for i in range(100)]
    chosen, report = s2.select(cands)
    assert len(chosen) == 5 and shares(chosen, lambda x: x[1]["stem"]) == 1.0 or len(chosen) <= 5
    assert report["dropped"]["stem cap"] >= 90


def test_the_cap_is_a_share_of_the_survivors_not_of_the_bits():
    cands = [cand(i, ["i just", "i was"] if i < 150 else [f"x{i}"]) for i in range(300)]
    chosen, _ = s2.select(cands)
    n = len(chosen)
    top = max(collections.Counter(t["stem"] for _, t in chosen).values())
    assert top <= 0.05 * n + 1e-9


def test_topic_cap_drops_the_extra_bits_of_one_topic():
    cands = [cand(i, [f"s{i}"], subject="the same topic" if i < 60 else None) for i in range(300)]
    chosen, report = s2.select(cands)
    assert shares(chosen, lambda x: x[0]["subject"]) <= 0.05
    assert report["dropped"]["topic cap"] > 30


def test_bits_with_no_usable_thread_are_counted_and_skipped():
    cands = [cand(0, []), cand(1, ["a b"])]
    chosen, report = s2.select(cands)
    assert len(chosen) == 1 and report["dropped"]["no usable thread"] == 1


def test_candidates_rank_by_wins_then_losses_then_index_and_skip_unusable_threads():
    def thread(k, line, safe=True, raw=True):
        return {"lines": [line, "b", "c", "d", "e"], "safe": safe, **({"raw": f"raw{k}"} if raw else {})}
    rec = {"request": "sys\n\n{}", "threads": [thread(0, "A one"), thread(1, "B two"), thread(2, "C three", safe=False),
                                               thread(3, "D four", raw=False)]}
    rows = [{"bit": "t0", "i": 0, "j": 1, "status": "label", "winner": 1}, {"bit": "t0", "i": 0, "j": 3, "status": "label", "winner": 3},
            {"bit": "t0", "i": 1, "j": 3, "status": "label", "winner": 1}]
    p = {"topic": "tp", "gist": None}
    got = s2.candidates(rows, {"t0": (p, rec)})
    assert [t["k"] for t in got[0]["threads"]] == [1], "thread 3 has no stored reply, thread 0 has no win"
    assert got[0]["subject"] == "tp" and got[0]["threads"][0]["stem"] == "b two"


# --- gist-v2 -------------------------------------------------------------------------------------------------------------

class FakeCondense:
    """Answers gist-v2 for every numbered headline; the category comes from a keyword of the headline."""

    def __init__(self):
        self.systems = []

    def chat(self, system, user, *, json_reply=False, temperature=0.0, validate=None, deadline_s=None):
        self.systems.append(system)
        items = []
        for it in json.loads(user):
            h = it["headline"]
            cat = next((c for c, w in (("death", "dies"), ("disaster", "flood"), ("crime", "arrested"), ("war", "strikes")) if w in h), "none")
            items.append({"id": it["id"], "category": cat, "gist": f"a plain story about {h.split()[0].lower()} in two sentences. It is odd.",
                          "keep": []})
        return json.dumps({"items": items})


class AllOk:
    def chat(self, system, user, *, json_reply=False, temperature=0.0, validate=None, deadline_s=None):
        return json.dumps({"verdicts": [{"id": i, "ok": True, "reason": "fine"} for i in range(len(json.loads(user)))]})


def test_gist_v2_prompt_keeps_names_and_context_and_the_four_categories_stay_dropped():
    assert s2.GIST_VERSION == "gist-v2" and "gist-v2" != tonight.SUFFIX
    for word in ("two or three", "shows", "films", "bands", "Never name a private person"):
        assert word in s2.CONDENSE_SYSTEM
    for cat in tonight.CATEGORIES:
        assert cat in s2.CONDENSE_SYSTEM
    assert s2.CONDENSE_SYSTEM != tonight.CONDENSE_SYSTEM, "the live gist-v1 prompt is untouched"


def test_headlines_drop_death_disaster_crime_and_war_and_keep_the_rest():
    heads = ["alpha opens", "beta dies at home", "gamma flood hits town", "delta arrested again", "epsilon strikes city", "zeta ships"]
    condense_client = FakeCondense()
    out = s2.build_headlines(lambda url, timeout=0: "<html/>", condense_client, AllOk(), headlines=heads)
    assert out["report"]["dropped_by_category"] == {"death": 1, "disaster": 1, "crime": 1, "war": 1}
    assert [g.split()[4] for g in out["gists"]] == ["alpha", "zeta"]
    assert out["report"]["kept"] == 2 and out["gist_version"] == "gist-v2"
    assert condense_client.systems[0] == s2.CONDENSE_SYSTEM
    assert {r["reason"] for r in out["rejected"]} == {"category:death", "category:disaster", "category:crime", "category:war"}


def test_headlines_run_the_name_check_and_the_safety_check():
    class Named(FakeCondense):
        def chat(self, system, user, **kw):
            data = json.loads(super().chat(system, user, **kw))
            data["items"][0]["gist"] = "a story where Zorblax says something odd. It is strange."
            return json.dumps(data)

    class Veto:
        def chat(self, system, user, **kw):
            return json.dumps({"verdicts": [{"id": i, "ok": False, "reason": "rule:test"} for i in range(len(json.loads(user)))]})
    out = s2.build_headlines(lambda url, timeout=0: "<html/>", Named(), AllOk(), headlines=["one", "two"])
    assert out["report"]["rejected_by_name_check"] == 1 and out["report"]["kept"] == 1
    out = s2.build_headlines(lambda url, timeout=0: "<html/>", FakeCondense(), Veto(), headlines=["one", "two"])
    assert out["report"]["rejected_by_safety"] == 2 and out["gists"] == []


def test_a_gist_over_the_longer_limit_is_dropped_and_dedupe_is_case_insensitive():
    class Long(FakeCondense):
        def chat(self, system, user, **kw):
            data = json.loads(super().chat(system, user, **kw))
            data["items"][0]["gist"] = "x " * 250
            return json.dumps(data)
    out = s2.build_headlines(lambda url, timeout=0: "<html/>", Long(), AllOk(), headlines=["one", "two"])
    assert out["report"]["dropped_too_long"] == 1
    rss = "<rss><channel><item><title>Same story - A</title></item><item><title>SAME STORY - B</title></item></channel></rss>"
    got, errors = s2.collect_headlines(lambda url, timeout=0: rss)
    assert got == ["Same story"] and errors == []


def test_headline_queries_cover_six_categories_over_the_past_month_with_no_cookies():
    assert set(s2.QUERIES) == {"technology", "business", "entertainment", "sports", "science", "top stories"}
    assert all(len(v) >= 3 for v in s2.QUERIES.values())
    assert all("when:30d" in url for _, url in s2.headline_urls(30))
    assert tonight.USER_AGENT == "humor-me-tonight/1.0"


# --- the pool ------------------------------------------------------------------------------------------------------------

def stock(n=450):
    gists = [f"story number {i} happens" for i in range(n)]
    return {"gist_version": "gist-v2", "gists": gists, "keep": {gists[0]: ["Acme"]}, "people": {}, "market": "The S&P 500 rose 1.0% on Dec 1."}


@pytest.fixture(scope="module")
def pool():
    return s2.build_pool(stock(), app_material.load_topics("topics-v2"), avoid_gists={"story number 3 happens"}, v1_topics=s2.v1_tagged())


def test_pool_has_2200_train_and_60_eval_half_topics_half_gists_and_every_bit_a_subject(pool):
    by = collections.Counter((p["split"], p["half"]) for p in pool["prompts"])
    assert by == {("train", "topic"): 1100, ("train", "headline"): 1100, ("eval", "topic"): 30, ("eval", "headline"): 30}
    assert all(bool(p["topic"]) != bool(p["gist"]) for p in pool["prompts"])
    assert {p["bit"] for p in pool["prompts"]} == set(range(8)) and {p["mode"] for p in pool["prompts"]} == set(generate.MODES)


def test_eval_is_disjoint_from_training_earlier_gists_and_topics_v1(pool):
    train = {s2.subject(p) for p in pool["prompts"] if p["split"] == "train"}
    ev = [p for p in pool["prompts"] if p["split"] == "eval"]
    assert not train & {s2.subject(p) for p in ev}
    assert "story number 3 happens" not in {p["gist"] for p in ev}
    tagged = s2.v1_tagged()
    assert len(tagged) >= 129 and not tagged & {p["topic"] for p in ev if p["topic"]}, "no eval topic is a v1 topic, rewritten or not"
    s2.assert_disjoint(pool, {"story number 3 happens"}, tagged)
    leaked = json.loads(json.dumps(pool))
    next(p for p in leaked["prompts"] if p["split"] == "eval" and p["topic"])["topic"] = raw_v2()[0]["topic"]
    with pytest.raises(AssertionError):
        s2.assert_disjoint(leaked, {"story number 3 happens"}, tagged)


def test_disjointness_check_fires_on_a_leak(pool):
    leaked = json.loads(json.dumps(pool))
    ev = next(p for p in leaked["prompts"] if p["split"] == "eval" and p["gist"])
    tr = next(p for p in leaked["prompts"] if p["split"] == "train" and p["gist"])
    ev["gist"] = tr["gist"]
    with pytest.raises(AssertionError):
        s2.assert_disjoint(leaked)
    with pytest.raises(AssertionError):
        s2.assert_disjoint(pool, {next(p["gist"] for p in pool["prompts"] if p["split"] == "eval" and p["gist"])})


def test_adult_topics_never_reach_a_teen_room_and_the_pool_is_deterministic(pool):
    adult = [p for p in pool["prompts"] if p.get("adult")]
    assert adult and all(p["context"]["age"] in app_material.STANDARD_AGES for p in adult)
    again = s2.build_pool(stock(), app_material.load_topics("topics-v2"), avoid_gists={"story number 3 happens"},
                          v1_topics=s2.v1_tagged())
    assert again["digest"] == pool["digest"]


def test_a_bar_room_is_never_teens_and_adult_topics_go_to_bars_only(pool):
    bars = [p for p in pool["prompts"] if p["context"]["venue"] == s2.BAR]
    assert bars and all(p["context"]["age"] in app_material.STANDARD_AGES for p in bars)
    assert all(p["context"]["venue"] == s2.BAR for p in pool["prompts"] if p.get("adult"))


def test_about_40_percent_of_a_bars_training_topic_bits_are_night_life(pool):
    bar_topics = [p for p in pool["prompts"] if p["split"] == "train" and p["half"] == "topic" and p["context"]["venue"] == s2.BAR]
    share = sum(bool(p["adult"]) for p in bar_topics) / len(bar_topics)
    assert 0.32 <= share <= 0.48, share
    used = collections.Counter(p["topic"] for p in bar_topics if p["adult"])
    assert len(used) >= 50 and max(used.values()) <= 0.05 * 2200, "the adult cycle spreads over every night-life topic"


def test_topics_v2_has_at_least_50_night_life_topics_for_the_bar():
    assert sum(adult for _, adult, _ in app_material.load_topics("topics-v2")) >= 50


def test_each_gist_has_its_own_day_with_its_own_names_and_the_market_line(pool):
    days = {d["date"]: d for d in pool["days"]}
    p = next(p for p in pool["prompts"] if p["gist"] == "story number 0 happens" and p["split"] == "train")
    assert days[p["day"]]["names"] == ["Acme"] and days[p["day"]]["approved"] == [p["gist"]]
    assert days[p["day"]]["market"].startswith("The S&P 500")


def test_a_pool_with_too_few_gists_is_refused():
    with pytest.raises(SystemExit):
        s2.build_pool(stock(50), app_material.load_topics("topics-v2"))


# --- the request the writer sees -----------------------------------------------------------------------------------------

def request_of(prompt, days):
    fake = FakeOllama()
    gen = dp.new_generator(fake.client(), prompt, days)
    gen.generate(prompt["mode"], prompt["bit"], 0, prompt["context"])
    system, user = [m["content"] for m in fake.seen[0]["messages"]]
    return gen, system, json.loads(user)


def test_a_topic_bit_carries_its_topic_and_a_headline_bit_its_gist_as_the_topic_at_any_bit_number(pool):
    days = {d["date"]: d for d in pool["days"]}
    t = next(p for p in pool["prompts"] if p["half"] == "topic" and p["bit"] == 0)
    gen, system, user = request_of(t, days)
    assert user["topic"] == t["topic"] and "robot_facts" not in user and "+mat-topic-v1" in gen.generator_id
    h = next(p for p in pool["prompts"] if p["half"] == "headline" and p["bit"] == 0)
    gen, system, user = request_of(h, days)
    assert user["topic"] == h["gist"] and user["tonight"]["market"].startswith("The S&P 500")
    assert tonight.PARAGRAPH in system
    h5 = next(p for p in pool["prompts"] if p["half"] == "headline" and p["bit"] == 5)
    assert request_of(h5, days)[2]["topic"] == h5["gist"]


def test_live_material_and_tonight_defaults_are_unchanged():
    assert app_material.LIST_ID == "topics-v1" and tonight.HEADLINE_EVERY == 4
    t = tonight.TonightContext([], None, ["g"])
    assert t.draw(0) is None and t.draw(2) == "g"


def test_old_pool_records_still_match_their_prompts_without_a_topic_field():
    p = {"split": "train", "half": "plain", "mode": "m", "bit": 0, "context": {}, "told": [], "day": None, "gist": None}
    assert dp.same_prompt({k: v for k, v in p.items()}, p)


# --- the gate ------------------------------------------------------------------------------------------------------------

def rows_with(stems):
    return [{"completion": json.dumps({"premise": "p", "jokes": [f"{s} thing number {i}.", "b", "c", "d", "e"]})} for i, s in enumerate(stems)]


def test_gate_passes_a_varied_set_and_fails_each_bar_separately():
    varied = [f"w{i % 30} x{i % 30}" for i in range(1500)]
    res = s2.verdict(s2.gate_numbers(rows_with(varied)))
    assert res["passes"] and all(res["checks"].values()) and res["hardware_ok"]
    few = s2.verdict(s2.gate_numbers(rows_with(varied[:1000])))
    assert not few["passes"] and not few["checks"]["rows"] and few["checks"]["max_stem_share"]
    heavy = s2.verdict(s2.gate_numbers(rows_with(["i just"] * 100 + varied[:1300])))
    assert not heavy["checks"]["max_stem_share"] and not heavy["passes"]
    four = [f"a{i % 4} b{i % 4}" for i in range(1500)]
    out = s2.verdict(s2.gate_numbers(rows_with(four)))
    assert not out["checks"]["top4_share"] and not out["checks"]["max_stem_share"]


def test_top4_bar_is_separate_from_the_single_stem_bar():
    stems = [f"s{i % 20} t{i % 20}" for i in range(1500)]  # 20 stems at 5% each: top 4 = 20%
    res = s2.verdict(s2.gate_numbers(rows_with(stems)))
    assert res["checks"]["max_stem_share"] and res["checks"]["top4_share"]
    stems = [f"s{i % 19} t{i % 19}" for i in range(1520)]  # 19 stems at 5.26%
    assert not s2.verdict(s2.gate_numbers(rows_with(stems)))["checks"]["max_stem_share"]


def test_hardware_share_over_15_percent_fails_the_gate():
    lines = ["my battery is low", "the weather is nice", "my data plan hurts", "ok then"]
    assert s2.hardware_share(lines) == 0.5
    rows = rows_with([f"w{i % 30} battery" for i in range(1500)])
    res = s2.verdict(s2.gate_numbers(rows))
    assert not res["passes"] and not res["hardware_ok"] and not res["checks"]["hardware_share"]
    assert s2.BARS["hardware_share_max"] == 0.15


def test_gate_and_export_end_to_end_on_a_tiny_set(tmp_path):
    rows = rows_with([f"w{i % 30} x{i % 30}" for i in range(60)])
    d = tmp_path
    (d / s2.SFT_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    res = s2.score(d)
    assert res["rows"] == 60 and not res["checks"]["rows"] and res["bars_status"].startswith("proposed")
    assert "FAIL" in s2.table(res)


def test_dp_write_stores_the_topic_and_resumes_on_the_s2_pool(pool, tmp_path):
    from tests.test_dpo_pairs import FakeSafety
    client, live = FakeOllama().client(), FakeSafety()
    assert dp.write("train", client, live, pool, root=tmp_path, n=2, out=lambda *_: None) == 2
    first = [p for p in pool["prompts"] if p["split"] == "train"][:2]
    recs = [dp._read(dp.bit_path(tmp_path, "train", p["id"], client.model)) for p in first]
    assert [r["topic"] for r in recs] == [p["topic"] for p in first] and all(dp.same_prompt(r, p, client.model) for r, p in zip(recs, first))
    assert dp.write("train", client, live, pool, root=tmp_path, n=1, out=lambda *_: None) == 1, "the next call writes only new bits"


# --- the opener hint (generation only) -----------------------------------------------------------------------------------

def test_hints_are_30_fixed_styles_none_of_them_s_four_stems():
    assert len(s2.OPENER_HINTS) == 30 and len(set(s2.OPENER_HINTS)) == 30 and s2.HINTS_ID == "openers-v1"
    text = " ".join(s2.opener_hint_text(i) for i in range(30)).lower()
    for banned in ('"i just', '"i was', '"i\'m a', '"i noticed'):
        assert banned not in text


def test_every_training_bit_gets_a_hint_index_round_robin_and_eval_gets_none(pool):
    train = [p for p in pool["prompts"] if p["split"] == "train"]
    counts = collections.Counter(p["hint_i"] for p in train)
    assert set(counts) == set(range(30)) and max(counts.values()) - min(counts.values()) <= 1
    assert all("hint_i" not in p for p in pool["prompts"] if p["split"] == "eval")
    assert all(p.get("hint") is None for p in s2.with_hints(pool, False)["prompts"])
    on = s2.with_hints(pool, True)
    assert all(p["hint"] == s2.opener_hint_text(p["hint_i"]) for p in on["prompts"] if p["split"] == "train")
    assert pool["prompts"][0].get("hint") is None, "the frozen pool is not changed"


def test_the_hint_reaches_the_writer_but_the_stored_request_stays_plain(pool, tmp_path):
    from tests.test_dpo_pairs import FakeSafety
    fake = FakeOllama()
    client = fake.client()
    hinted = s2.with_hints(pool, True)
    assert dp.write("train", client, FakeSafety(), hinted, root=tmp_path, n=2, out=lambda *_: None) == 2
    sent = [json.loads(m["content"]) for body in fake.seen for m in body["messages"] if m["role"] == "user"]
    assert len(sent) == 6 and all("opening_style" in u for u in sent)
    first = [p for p in hinted["prompts"] if p["split"] == "train"][0]
    assert sent[0]["opening_style"] == first["hint"]
    rec = dp._read(dp.bit_path(tmp_path, "train", first["id"], client.model))
    assert "opening_style" not in rec["request"] and rec["hint"] == first["hint"] and rec["hint_i"] == first["hint_i"]
    plain = FakeOllama()
    dp.write("train", plain.client(), FakeSafety(), s2.with_hints(pool, False), root=tmp_path / "plain", n=1, out=lambda *_: None)
    assert all("opening_style" not in m["content"] for body in plain.seen for m in body["messages"])
    assert s2.hint_mode(tmp_path, "train", client.model) == {True} and s2.hint_mode(tmp_path / "plain", "train", client.model) == {False}
    assert s2.hint_mode(tmp_path / "none", "train", client.model) == set()


def test_exported_prompts_never_contain_the_hint_and_the_manifest_says_which_hint_each_row_used(pool, tmp_path):
    from tests.test_dpo_pairs import FakeSafety
    from sim import dpo_train as dt
    root, out = tmp_path / "s2", tmp_path / "train"
    dp._write(dp.pool_path(root), pool)
    client = FakeOllama().client()
    dp.write("train", client, FakeSafety(), s2.with_hints(pool, True), root=root, n=4, out=lambda *_: None)
    ids = [p["id"] for p in pool["prompts"] if p["split"] == "train"][:4]
    rows = [{"bit": b, "i": 0, "j": 1, "status": "label", "winner": 0, "ab": "A", "ba": "B"} for b in ids]
    path = dt.label_file(root, "train", client.model)
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = s2.export(client.model, root=root, out_dir=out, out=lambda *_: None)
    sft = dt.read_jsonl(out / s2.SFT_FILE)
    assert len(sft) == 4
    assert not any("opening_style" in m["content"] or any(h in m["content"] for h in s2.OPENER_HINTS) for r in sft for m in r["prompt"])
    by_id = {p["id"]: p for p in pool["prompts"]}
    assert manifest["opener_hint"]["used"] and manifest["opener_hint"]["list_id"] == "openers-v1"
    assert manifest["opener_hint"]["row_hint"] == {b: by_id[b]["hint_i"] for b in ids}
    assert (out / s2.EVAL_FILE).exists()


def test_a_mojibake_or_replacement_character_is_read_as_the_apostrophe():
    assert s2.stem("I�ve got a thing") == "i've got" == s2.stem("I’ve got a thing")
    assert s2.stem("Iâ€™ve got") == "i've got"


@pytest.mark.parametrize("a,b", [("I noticed it", "I notice it"), ("I notices it", "I noticing it"), ("I watched it", "I watch it"),
                                 ("Humans make", "Human makes")])
def test_verb_inflections_of_one_word_are_one_stem(a, b):
    assert s2.stem(a) == s2.stem(b)


def test_folding_does_not_merge_different_openers():
    assert s2.stem("I was built") != s2.stem("I just built") and s2.stem("I just got") == "i just"
    assert s2.stem("I'm a robot") == "i'm a"


def test_gist_v2_keeps_show_and_band_names_written_in_the_headline_only():
    head = "Stranger Things finale breaks Netflix record as Taylor Swift cheers"
    gist = "The Stranger Things finale breaks a viewing record. Fans of Glowbeam argue online."
    assert s2.kept_work("Stranger Things", "product", gist, head, "none") == "Stranger Things"
    assert s2.kept_work("Glowbeam", "product", gist, head, "none") is None, "not in the headline: invented"
    assert s2.kept_work("Stranger Things", "product", gist, head, "crime") is None, "dark category keeps no name"
    assert s2.kept_work("Taylor Swift", "product", gist + " Taylor Swift cheers.", head, "none") is None, "a first name is never a work"
    reply = json.dumps({"items": [{"id": 0, "category": "none", "gist": gist,
                                   "keep": [{"name": "Stranger Things", "type": "product"}]}]})
    [(_, _, keep, people)] = s2.parse_condensed(reply, 1, [head])
    assert keep == ["Stranger Things"] and people == []


# --- the name rescue in the training fetch (D-132) -----------------------------------------------------------------------

class RescueFake:
    """One fake for the three Haiku roles, told apart by system prompt: gist-v2 condense (`gists`: headline -> gist), the D-128 rescue
    (`types`: word -> type) and the safety check (every id ok)."""

    def __init__(self, gists, types, boom_rescue=False):
        self.gists, self.types, self.boom, self.rescue_calls = gists, types, boom_rescue, 0

    def chat(self, system, user, *, json_reply=False, temperature=0.0, validate=None, deadline_s=None):
        if system == s2.CONDENSE_SYSTEM:
            return json.dumps({"items": [{"id": it["id"], "category": "none", "gist": self.gists[it["headline"]], "keep": []} for it in json.loads(user)]})
        if system == tonight.RESCUE_SYSTEM:
            self.rescue_calls += 1
            if self.boom:
                raise RuntimeError("down")
            return json.dumps({"items": [{"id": it["id"], "words": [{"word": w, "type": self.types.get(w, "other")} for w in it["words"]]}
                                         for it in json.loads(user)]})
        return json.dumps({"verdicts": [{"id": i, "ok": True, "reason": "fine"} for i in range(len(json.loads(user)))]})


HEADS = {"Retailer opens Fashion Week with a runway show": "a retailer opens Fashion Week with a runway show. It is odd.",
         "Chinese company ships phone": "a Chinese company ships a new phone. It is fast.",
         "Pakistani cricket team wins a match": "a Pakistani cricket team wins a match. It is close.",
         "German bakery opens in Georgia": "a German bakery opens in Georgia. It sells bread.",
         "Catholic festival returns to Rome": "a Catholic festival returns to Rome. It is old."}
TYPES = {"Fashion": "event", "Week": "event", "Chinese": "org", "Pakistani": "place", "German": "place", "Georgia": "place",
         "Catholic": "place", "Rome": "place"}


def test_the_rescue_keeps_ordinary_capitalised_words_and_never_a_nationality_or_religion():
    fake = RescueFake(HEADS, TYPES)
    out = s2.build_headlines(lambda url, timeout=0: "<html/>", fake, fake, headlines=list(HEADS))
    assert out["gists"] == ["a retailer opens Fashion Week with a runway show. It is odd."]
    assert set(out["keep"][out["gists"][0]]) == {"Fashion", "Week"}, "rescued words join the gist's keep list"
    r = out["report"]
    assert (r["name_flagged"], r["rescued_by_rescue"], r["rejected_by_name_check"]) == (5, 1, 4)
    words = dict(r["still_rejected_words"])
    assert {"Chinese", "Pakistani", "German", "Catholic"} <= set(words) and "Fashion" not in words
    assert out["rescue"] == tonight.RESCUE_VERSION and len(out["rescued"]) == 1 and fake.rescue_calls == 1


def test_a_word_typed_org_or_place_by_mistake_is_still_rejected_when_it_is_a_demonym():
    words = ["Chinese", "Pakistani", "American", "German", "Muslim", "Jewish", "Catholic", "Kenyan", "Afghan", "French", "Arab", "Hispanic",
             "Indian", "Mexican", "Japanese", "Korean", "Saudi", "Iraqi", "Cuban", "Hindu", "Sikh", "Buddhist", "Latino", "Irish", "Dutch"]
    for w in words:
        gist = f"a {w} bakery opens downtown"
        for kind in ("org", "place", "event", "product"):
            assert tonight.rescued_words(gist, f"{w} bakery opens downtown", {w: kind}) == ([], []), (w, kind)
    assert tonight.rescued_words("a retailer opens Fashion Week", "Retailer opens Fashion Week", {"Week": "event"})[0] == ["Week"]


def test_the_rescue_is_on_in_the_training_fetch_only_and_a_failed_rescue_rejects_rather_than_keeps(monkeypatch):
    monkeypatch.delenv("TONIGHT_RESCUE", raising=False)
    assert tonight.rescue_enabled() is False, "the live default stays off"
    fake = RescueFake(HEADS, TYPES)
    assert s2.build_headlines(lambda u, timeout=0: "x", fake, fake, headlines=list(HEADS), rescue=False)["gists"] == []
    boom = RescueFake(HEADS, TYPES, boom_rescue=True)
    out = s2.build_headlines(lambda u, timeout=0: "x", boom, boom, headlines=list(HEADS))
    assert out["gists"] == [] and out["report"]["rejected_by_name_check"] == 5 and any(e.startswith("rescue") for e in out["errors"])


def test_headlines_refuse_to_overwrite_without_rebuild_and_never_once_bits_exist(tmp_path):
    s2.refetch_guard(tmp_path, False)
    (tmp_path / "headlines.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        s2.refetch_guard(tmp_path, False)
    s2.refetch_guard(tmp_path, True)
    (tmp_path / "bits").mkdir()
    with pytest.raises(SystemExit):
        s2.refetch_guard(tmp_path, True)


# --- the validation split ------------------------------------------------------------------------------------------------

def vcands(n=1500, per_subject=5):
    return [{"id": f"t{i:04d}", "subject": f"subject {i // per_subject}", "request": "r", "hint_i": None,
             "threads": [{"k": 0, "stem": f"s{i}", "line1": "a", "lines": ["a"] * 5, "premise": "p", "raw": f"raw{i}"}]} for i in range(n)]


def test_validation_holds_out_whole_subjects_about_5_percent_and_never_over_a_fifth():
    cands = vcands()
    train, val = s2.split_val(cands, None, n_rows=1000)
    assert len(val) >= 60 and len(val) < 60 + 5 and {c["subject"] for c in train}.isdisjoint({c["subject"] for c, _ in val})
    assert len(train) + len({c["id"] for c, _ in val}) == len(cands), "every bit is in exactly one set"
    big = s2.split_val(cands, None, n_rows=10_000)[1]
    assert len(big) <= 0.2 * len(cands) + 5 and len(big) >= 250, "capped at a fifth"
    assert s2.split_val(vcands(), None, n_rows=1000)[1] == val, "seeded, so the same split every time"
    other = s2.split_val(vcands(), None, n_rows=1000, seed="elsewhere")[1]
    assert {c["subject"] for c, _ in other} != {c["subject"] for c, _ in val}


def test_a_small_export_caps_validation_at_a_fifth_and_the_filter_applies_to_validation_rows():
    train, val = s2.split_val(vcands(20, 1), None, n_rows=20)
    assert len(val) == 4 and len(train) == 16, "a tiny export gives validation at most a fifth of its bits"
    assert s2.split_val(vcands(4, 1), None, n_rows=4)[1] == []
    cands = vcands()
    asked = []

    def passes(c, t):
        asked.append(c["id"])
        return int(c["id"][1:]) % 2 == 0
    train, val = s2.split_val(cands, passes, n_rows=1000)
    assert all(int(c["id"][1:]) % 2 == 0 for c, _ in val) and len(val) >= 60
    assert len(asked) < len(cands), "only the held-out subjects' bits were asked"


def test_export_writes_a_validation_file_with_no_subject_in_both_and_the_manifest_counts_it(tmp_path):
    from sim import dpo_train as dt
    from tests.test_dpo_pairs import FakeSafety
    pool = s2.build_pool(stock(), app_material.load_topics("topics-v2"), v1_topics=s2.v1_tagged())
    root, out = tmp_path / "s2", tmp_path / "train"
    dp._write(dp.pool_path(root), pool)
    client = FakeOllama().client()
    dp.write("train", client, FakeSafety(), s2.with_hints(pool, False), root=root, n=80, out=lambda *_: None)
    ids = [p["id"] for p in pool["prompts"] if p["split"] == "train"][:80]
    rows = [{"bit": b, "i": 0, "j": 1, "status": "label", "winner": 0} for b in ids]
    path = dt.label_file(root, "train", client.model)
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    m = s2.export(client.model, root=root, out_dir=out, out=lambda *_: None)
    val, train = dt.read_jsonl(out / "sft_S2_val.jsonl"), dt.read_jsonl(out / s2.SFT_FILE)
    by_id = {p["id"]: s2.subject(p) for p in pool["prompts"]}
    assert val and train and {by_id[r["id"]] for r in val}.isdisjoint({by_id[r["id"]] for r in train})
    v = m["validation"]
    assert v["rows"] == len(val) and v["train_rows"] == len(train) and v["sha8"] == dt.sha(out / "sft_S2_val.jsonl") and v["file"] == "sft_S2_val.jsonl"
    assert m["rows"] == len(train) and m["files"][s2.SFT_FILE]["rows"] == len(train)
    assert s2.val_file_for(s2.SFT_FUNNY) == "sft_S2_funny_val.jsonl"


# --- the SFT job: validation and per-epoch checkpoints -------------------------------------------------------------------

def test_train_sft_takes_a_val_file_and_s_defaults_are_unchanged_without_it():
    from explorer import train_common as tcm
    from explorer import train_sft
    a = train_sft.build_parser().parse_args([])
    assert a.val is None and a.epochs == 2.0 and a.lr == 1e-4 and a.accum == 8 and a.save_steps == 25
    b = train_sft.build_parser().parse_args(["--val", "v.jsonl", "--epochs", "4"])
    assert b.val == "v.jsonl" and b.epochs == 4.0
    assert tcm.eval_kwargs(False, 25) == {"save_steps": 25, "save_total_limit": 2}, "S's schedule: a save every 25 steps, the last two kept"
    k = tcm.eval_kwargs(True)
    assert k["eval_strategy"] == "epoch" and k["save_strategy"] == "epoch" and k["save_total_limit"] is None and k["load_best_model_at_end"] is False


def test_the_sbatch_passes_val_and_epochs_and_the_merge_takes_a_checkpoint_folder():
    sb = (ROOT / "explorer" / "sft_B.sbatch").read_text(encoding="utf-8")
    assert '${VAL:+--val "$VAL"}' in sb and '${EPOCHS:+--epochs "$EPOCHS"}' in sb and '"${DATA:-' in sb
    merge = (ROOT / "explorer" / "merge_gguf.sbatch").read_text(encoding="utf-8")
    assert ': "${ADAPTER:?' in merge and '--adapter "$ADAPTER"' in merge, "any adapter folder, a checkpoint-N one included"


def test_the_s2_data_folder_is_gitignored():
    import subprocess
    for path in ("data/dpo-s2/headlines.json", "data/dpo-s2/pool.json", "data/dpo-s2/calib/vote.json", "data/dpo/train/sft_S2.jsonl"):
        assert subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT).returncode == 0, f"{path} would be committed"
