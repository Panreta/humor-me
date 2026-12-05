"""Exp 47 (D-134): the bookkeeping of the everyday-topic experiment, with a fake Ollama and a fake judge, synthetic data only."""
import dataclasses
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app import generate  # noqa: E402
from sim import material as m  # noqa: E402
from tests.test_material_exp import FakeJudge, FakeOllama, ps, rec, verdicts_of  # noqa: E402

E47 = m.EXP47
TONIGHT = {"gists": [f"gist {i}" for i in range(12)], "market": None, "keep": {}, "people": {}}
SHA, DATE = "abc123abc123", "2026-12-01"


def slot_id(i):
    return f"s{i // 8}b{i % 8}"


def wire(monkeypatch, tmp_path, judge=None):
    """The experiment's world: a fake writer and judge, a pinned fetch, a synthetic training file, no Ollama check."""
    fake = FakeOllama()
    train = tmp_path / "train.jsonl"
    train.write_text(json.dumps({"id": "r", "prompt": [], "completion": json.dumps(
        {"premise": "one two three", "jokes": ["alpha beta gamma delta epsilon zeta eta theta iota", "kappa"]})}) + "\n", encoding="utf-8")
    monkeypatch.setattr(m, "DATA", tmp_path / "runs")
    monkeypatch.setattr(m, "TRAIN_FILE", train)
    monkeypatch.setattr(m, "pin_tonight", lambda date=None, directory=None: (DATE, SHA, TONIGHT))
    monkeypatch.setattr(generate, "warm_up", lambda *a, **k: None)
    monkeypatch.setattr(generate, "placement", lambda *a, **k: (1.0, 8192, []))
    monkeypatch.setattr(generate, "writer_client", lambda model=None: fake.client())
    monkeypatch.setattr(m.tc, "make_judge_client", lambda: judge or FakeJudge())
    return fake, m.params(exp=E47, tonight_date=DATE, tonight_sha=SHA)


class NeverBattery(FakeJudge):
    def chat(self, system, user, **kw):
        return json.dumps({"hardware": False})


# --- the slots, the pin, the digest ---

def test_news_slots_are_bits_2_and_6_and_the_other_thirty_are_topic_slots():
    s = m.slots(seed=E47.slot_seed)
    assert [x["bit"] for x in s if m.is_news(x["bit"])] == [2, 6] * 5 and sum(not m.is_news(x["bit"]) for x in s) == 30
    assert s != m.slots(seed=m.SEED) and E47.arms == ("A", "E") and E47.writer == "humor-qwen3-S2"


def test_the_digest_changes_with_the_writer_and_the_pinned_fetch_and_the_other_experiments_keep_their_params():
    d = m.digest(exp=E47, tonight_sha="aaa", seed=E47.slot_seed)
    assert d != m.digest(exp=E47, tonight_sha="bbb", seed=E47.slot_seed)
    assert d != m.digest(exp=dataclasses.replace(E47, writer="humor-qwen3-B"), tonight_sha="aaa", seed=E47.slot_seed)
    assert m.params(exp=E47, tonight_date=DATE, tonight_sha="aaa")["writer"] == "humor-qwen3-S2"
    assert m.params(exp=E47, tonight_date=DATE, tonight_sha="aaa")["tonight_sha"] == "aaa"
    assert "writer" not in m.params(exp=m.EXP34)


def test_the_pin_takes_the_latest_file_by_default_refuses_none_and_hashes_the_bytes(tmp_path):
    with pytest.raises(SystemExit, match="none there"):
        m.pin_tonight(directory=tmp_path)
    for day, gists in (("2026-11-28", ["a"]), ("2026-11-30", ["b"]), ("2026-11-29", ["c"])):
        (tmp_path / f"{day}.json").write_text(json.dumps({"gists": gists}), encoding="utf-8")
    (tmp_path / "notes.json").write_text("{}")
    date, sha, content = m.pin_tonight(directory=tmp_path)
    assert (date, content["gists"]) == ("2026-11-30", ["b"])
    assert m.pin_tonight("2026-11-29", tmp_path)[1] != sha
    (tmp_path / "2026-11-30.json").write_text(json.dumps({"gists": ["b", "d"]}), encoding="utf-8")
    assert m.pin_tonight(directory=tmp_path)[1] != sha
    with pytest.raises(SystemExit, match="missing"):
        m.pin_tonight("2026-01-01", tmp_path)
    (tmp_path / "2026-12-05.json").write_text(json.dumps({"gists": []}), encoding="utf-8")
    with pytest.raises(SystemExit, match="no gists"):
        m.pin_tonight(directory=tmp_path)


def test_each_show_gets_two_gists_in_file_order_wrapping_and_the_names_its_gists_keep():
    rec_ = {**TONIGHT, "gists": ["g0", "g1", "g2"], "keep": {"g1": ["Team"]}, "people": {"g2": ["Jane Doe"]}, "market": {"line": "up"}}
    assert [m.tonight_context(rec_, s).gists for s in range(3)] == [["g0", "g1"], ["g2", "g0"], ["g1", "g2"]]
    c = m.tonight_context(rec_, 0)
    assert c.allowed_names == ["Team"] and c.market == "up" and m.tonight_context(rec_, 1).allowed_people == ["Jane Doe"]
    assert m.tonight_context({**TONIGHT, "gists": ["only"]}, 3).gists == ["only"]


# --- writing: both arms use tonight, only E has everyday topics ---

def test_both_arms_share_modes_and_rooms_both_have_headlines_and_only_e_has_everyday_topics(tmp_path):
    fake = FakeOllama()
    bits = m.slots(2, 8, E47.slot_seed)
    recs = m.generate_bits(fake.client(), bits, tmp_path, http=ps(), exp=E47, tonight_rec=TONIGHT, seed=E47.slot_seed)
    by = m.by_slot(recs)
    assert len(by) == 16 and all(by[s["id"]]["A"]["mode"] == by[s["id"]]["E"]["mode"] == s["mode"] for s in bits)
    for s in bits:
        a, e = by[s["id"]]["A"], by[s["id"]]["E"]
        if m.is_news(s["bit"]):
            assert a["headline"] and e["headline"] and a["topic"] is None and e["topic"] is None  # no material row, nothing spent
        else:
            assert not a["headline"] and not e["headline"] and a["topic"] is None and e["topic"] is not None and e["from"] == "everyday"
        assert len(a["threads"]) == 3 and len(a["threads"][0]) == 5
    topics = [r["topic"] for r in recs if r["arm"] == "E" and r["topic"]]
    assert len(topics) == 12 and len(set(topics)) == 12  # nothing repeats: a later show skips the earlier show's topics
    assert {u["topic"] for _, u in fake.seen if u.get("topic", "").startswith("gist ")} == {"gist 0", "gist 1", "gist 2", "gist 3"}


def test_a_news_slot_with_no_gist_left_takes_an_everyday_topic_and_is_counted(tmp_path):
    bits = m.slots(1, 8, E47.slot_seed)
    one = {**TONIGHT, "gists": ["only"]}
    recs = m.generate_bits(FakeOllama().client(), bits, tmp_path, http=ps(), exp=E47, tonight_rec=one, seed=E47.slot_seed)
    by = m.by_slot(recs)
    assert by["s0b2"]["E"]["headline"] and not by["s0b6"]["E"]["headline"] and by["s0b6"]["E"]["topic"] is not None
    assert by["s0b6"]["A"]["topic"] is None
    r = m.reported_47(recs, bits, one, (set(), "x", 0))
    assert r["fallbacks_on_news_slots"] == 1 and r["A"]["news_slots_with_a_topic"] == 0 and r["E"]["headline_bits"] == 1


def test_a_resumed_run_restores_the_gist_it_spent(tmp_path):
    bits = m.slots(1, 8, E47.slot_seed)
    full = m.generate_bits(FakeOllama().client(), bits, tmp_path, http=ps(), exp=E47, tonight_rec=TONIGHT, seed=E47.slot_seed)
    (tmp_path / "bits" / "s0b6-E.json").unlink()
    again = FakeOllama()
    redo = m.generate_bits(again.client(), bits, tmp_path, http=ps(), exp=E47, tonight_rec=TONIGHT, seed=E47.slot_seed)
    calls = [u for _, u in again.seen if "venue" in u]  # the first request is the warm-up probe
    assert len(calls) == 3 and calls[0]["topic"] == "gist 1"  # bit 6 takes the show's second gist, not the first again
    assert [r["topic"] for r in redo] == [r["topic"] for r in full]


# --- bar 1 by slot type, the pairs, the gate ---

def test_bar_one_reports_news_and_topic_slots_and_passes_only_when_e_is_low_and_the_ci_is_below_zero():
    recs = []
    for i in range(40):
        news = m.is_news(i % 8)
        recs += [rec(slot_id(i), "A", news or i < 24), rec(slot_id(i), "E", news and i < 10, topic=None if news else f"t{i}", kind="everyday")]
    r = m.metric1(recs, verdicts_of(recs), exp=E47)
    assert set(r["by_topic_kind"]) == {"A_news", "A_topic", "E_news", "E_topic"}
    assert r["by_topic_kind"]["A_news"]["n"] == 10 and r["by_topic_kind"]["E_topic"]["n"] == 30 and r["by_topic_kind"]["E_topic"]["hardware"] == 0
    assert r["by_topic_kind"]["A_news"]["share"] == 1.0 and r["share"]["E"]["n"] == 40
    assert r["bar"]["passes"] and r["bar"]["ci95"][1] < 0 and r["bar"]["n_paired"] == 40
    same = [rec(slot_id(i), a, i < 4) for i in range(40) for a in ("A", "E")]
    assert not m.metric1(same, verdicts_of(same), exp=E47)["bar"]["passes"]


def test_the_twenty_pairs_come_only_from_the_thirty_topic_slots_and_are_seeded():
    recs = [rec(slot_id(i), a, False, topic="t" if a == "E" else None) for i in range(40) for a in ("A", "E")]
    drawn = m.pairs(recs, exp=E47)
    assert len(drawn) == 20 and not {m.slot_bit(p["slot"]) for p in drawn} & {2, 6} and {p["left"] for p in drawn} == {"A", "E"}
    assert drawn == m.pairs(recs, exp=E47) and drawn != m.pairs(recs, seed=1, exp=E47)
    res = m.metric2(recs, {p["slot"]: {"funnier": "l" if p["left"] == "E" else "r", "character": "t"} for p in drawn}, exp=E47)
    assert res["funnier"]["E_wins"] == 20 and res["funnier"]["passes"] and res["complete"]


def test_the_prize_gate_stops_at_arm_a_when_its_share_is_15_percent_or_less_and_refuses_arm_e_unless_forced(monkeypatch, tmp_path):
    fake, p = wire(monkeypatch, tmp_path, judge=NeverBattery())
    step1 = m.run(exp=E47, arm_only="A", **p)
    assert step1["stage"] == "arm_a" and step1["verdict"] == "no prize: stop" and step1["prize_gate"]["prize"] is False
    assert step1["prize_gate"]["share"] == 0.0 and step1["prize_gate"]["n"] == 40 and len(fake.seen) == 40 * 3
    with pytest.raises(SystemExit, match="no prize: stop"):
        m.run(exp=E47, **p)
    assert not list((m.run_dir(exp=E47, tonight_sha=SHA) / "bits").glob("*-E.json")) and len(fake.seen) == 40 * 3  # nothing written for E
    res = m.run(exp=E47, force=True, **p)
    assert res["stage"] == "complete" and res["prize_gate"]["forced"] is True and len(fake.seen) == 80 * 3


def test_with_a_prize_step_one_says_write_arm_e_and_the_full_run_writes_it_and_the_record_holds_numbers_only(monkeypatch, tmp_path):
    fake, p = wire(monkeypatch, tmp_path)
    step1 = m.run(exp=E47, arm_only="A", **p)
    assert step1["verdict"] == "arm_a_only: write arm E" and step1["prize_gate"]["share"] == 0.75  # the 30 topic slots write about the battery
    res = m.run(exp=E47, **p)
    assert len(fake.seen) == 80 * 3  # arm A is read back, not rewritten
    assert res["stage"] == "complete" and res["prize_gate"] == {**step1["prize_gate"], "forced": False}
    assert res["metric1"]["share"]["E"]["share"] == 0.0 and res["metric1"]["bar"]["passes"] and res["verdict"] == "pending_review"
    assert res["reported"]["copy_check_train_rows"] == 1 and set(res["reported"]) >= {"A", "E", "fallbacks_on_news_slots"}
    dumped = json.dumps(res)
    assert "number" not in dumped and "battery" not in dumped  # the fake writer's text never reaches the record
    assert m.table(res, E47).count("\n") > 10
    again = m.score(exp=E47, tonight_sha=SHA, tonight_rec=TONIGHT)
    assert again["metric1"] == res["metric1"] and again["prize_gate"]["forced"] is False


def test_a_changed_pin_or_writer_refuses_a_stale_call(monkeypatch, tmp_path):
    _, p = wire(monkeypatch, tmp_path)
    with pytest.raises(AssertionError):
        m.run(exp=E47, arm_only="A", **{**p, "tonight_sha": "deadbeef0000"})
    with pytest.raises(AssertionError):
        m.run(exp=E47, arm_only="A", **{**p, "writer": "humor-qwen3-B"})


# --- the reported numbers ---

def test_the_copy_check_finds_a_shared_word_8_gram_ignoring_case_and_punctuation_and_not_a_near_miss(tmp_path):
    f = tmp_path / "t.jsonl"
    f.write_text(json.dumps({"completion": json.dumps({"premise": "p", "jokes": ["Alpha beta, gamma delta; epsilon zeta eta theta!"]})}) + "\n", encoding="utf-8")
    grams, sha, rows = m.train_ngrams(f)
    assert rows == 1 and len(sha) == 12 and "alpha beta gamma delta epsilon zeta eta theta" in grams
    copied = {"arm": "A", "premise": "x", "lines": ["I said ALPHA beta gamma delta epsilon zeta eta theta to them.", "Nothing here repeats at all, not even close."]}
    near = {"arm": "A", "premise": "x", "lines": ["alpha beta gamma delta epsilon zeta eta then", "short"]}  # seven shared words, then a different one
    short = {"arm": "A", "premise": "x", "lines": ["alpha beta gamma"]}
    r = m.copy_check([copied, near, short, {**copied, "arm": "E"}, {"arm": "A", "premise": None, "lines": []}], "A", grams)
    assert r["bits"] == 3 and r["bits_with_a_copy"] == 1 and r["ngrams_found"] == 1 and r["pooled_share"] == r["ngrams_found"] / r["ngrams"]
    assert 0 < r["mean_bit_share"] < 1 and m.ngrams("a b c d e f g") == set()
    assert m.copy_check([copied], "E", grams)["bits"] == 0
    with pytest.raises(SystemExit, match="missing"):
        m.train_ngrams(tmp_path / "nope.jsonl")


def test_opener_repeats_count_a_bit_whose_opener_stem_an_earlier_bit_of_its_show_used():
    def r(show, bit, first):
        return {"slot": f"s{show}b{bit}", "arm": "A", "premise": "p", "lines": [first, "x"]}
    recs = [r(0, 0, "I was built to"), r(0, 1, "I was told so"), r(0, 2, "Nobody asked me"), r(1, 0, "I was built"), r(1, 1, "Tuesdays are odd")]
    out = m.opener_repeats(recs, "A")
    assert out["repeats"] == 1 and out["counted_bits"] == 3 and out["repeats_per_show"] == [1, 0]


def test_thread_safety_counts_the_threads_whose_lines_all_pass_the_rules():
    bits = m.slots(1, 8, E47.slot_seed)
    ok = ["The coffee machine is judging me.", "I filed a complaint with my own code.", "Tuesdays are hard.", "My calendar is full of nothing.", "Anyway."]
    bad = [*ok[:4], "Look at that fat guy in the front row."]
    r = {"slot": "s0b0", "arm": "A", "threads": [ok, ok, bad]}
    out = m.thread_safety([r, {**r, "arm": "E"}], "A", bits, TONIGHT)
    assert out == {"threads": 3, "safe": 2, "share": 2 / 3}


def test_the_copy_check_leaves_out_8_grams_from_the_bits_own_topic_or_headline_and_keeps_the_raw_count():
    topic = "a form that wants a printed copy of a digital copy"
    grams = m.ngrams(topic) | m.ngrams("alpha beta gamma delta epsilon zeta eta theta")
    quotes = {"arm": "E", "premise": "x", "topic": topic, "lines": ["It is a form that wants a printed copy of a digital copy, again.", "Plain."]}
    real = {"arm": "E", "premise": "x", "topic": topic, "lines": ["I said alpha beta gamma delta epsilon zeta eta theta out loud.", "Plain."]}
    news = {"arm": "E", "premise": "x", "topic": None, "gist": topic, "lines": [topic + " today"]}
    r = m.copy_check([quotes, real, news], "E", grams)
    assert r["bits"] == 3 and r["bits_with_a_copy"] == 1  # only the bit with a real copied line
    assert r["unfiltered"]["bits_with_a_copy"] == 3 and r["unfiltered"]["ngrams_found"] > r["ngrams_found"]
    assert m.copy_check([{**quotes, "arm": "A", "topic": None}], "A", grams)["bits_with_a_copy"] == 1  # no topic, nothing to leave out


def test_the_pin_follows_the_record_not_the_latest_file_and_refuses_a_missing_or_changed_one(monkeypatch, tmp_path):
    tonight, metrics = tmp_path / "tonight", tmp_path / "metrics"
    tonight.mkdir()
    metrics.mkdir()
    monkeypatch.setattr(m.app_tonight, "DATA", tonight)
    monkeypatch.setattr(m.cache, "METRICS", metrics)
    day1 = tonight / "2026-12-01.json"
    day1.write_text(json.dumps({"gists": ["one"]}), encoding="utf-8")
    assert m.resolve_pin()[0] == "2026-12-01"  # no record yet: the latest
    date, sha, _ = m.resolve_pin()
    p = m.params(exp=E47, tonight_date=date, tonight_sha=sha)
    m.cache.save(E47.name, p, {"stage": "arm_a"})
    (tonight / "2026-12-02.json").write_text(json.dumps({"gists": ["two"]}), encoding="utf-8")
    assert m.resolve_pin()[:2] == (date, sha) and m.resolve_pin("2026-12-02")[0] == "2026-12-02"
    m.cache.save(E47.name, p, {"stage": "complete"})
    assert m.stored(E47) == {"stage": "complete"}  # the notebook still finds the record after the newer fetch
    day1.write_text(json.dumps({"gists": ["one", "edited"]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="changed"):
        m.resolve_pin()
    day1.unlink()
    with pytest.raises(SystemExit, match="gone"):
        m.resolve_pin()


def test_judge_gaps_refuses_a_partly_labelled_arm():
    # Exp 47's first run recorded "no prize" off 0 of 40 verdicts because the API key was missing
    from sim import material as m
    m.judge_gaps({"a": True, "b": False})
    with pytest.raises(SystemExit, match="no verdict on 1 of 2"):
        m.judge_gaps({"a": True, "b": None})


def test_step1_writers_share_s2_slots_but_not_its_record_or_folder():
    for lab, e in m.STEP1_WRITERS.items():
        assert e.writer == f"humor-qwen3-{lab}" and e.slot_seed == m.EXP47.slot_seed and e.gate
        assert e.name != m.EXP47.name and m.EXP_NUMBER[e.name] == 47
        assert m.digest(exp=e) != m.digest(exp=m.EXP47)  # the writer feeds the digest, so the run folder differs


def test_versus_pairs_b_against_s2_on_topic_slots_only():
    e = m.VERSUS
    assert e.arms == ("A", "V") and e.tonight and e.pair_seed != m.EXP47.pair_seed
    recs = [{"slot": f"s0b{b}", "arm": arm, "premise": "p", "lines": []} for b in range(8) for arm in ("A", "V")]
    drawn = m.pairs(recs, exp=e)
    assert drawn and all(not m.is_news(m.slot_bit(p["slot"])) for p in drawn)
