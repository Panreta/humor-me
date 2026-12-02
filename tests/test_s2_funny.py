"""Exp 45 / D-133: the funniness filter and its calibration, with fake judges. No model, no network, nothing paid."""
import collections
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from app import material as app_material  # noqa: E402
from sim import dpo_pairs as dp  # noqa: E402
from sim import dpo_train as dt  # noqa: E402
from sim import s2_data as s2  # noqa: E402
from sim import s2_funny as sf  # noqa: E402
from sim import thread_coherence as tc  # noqa: E402
from tests.test_dpo_pairs import FakeOllama, FakeSafety  # noqa: E402
from tests.test_s2_data import stock  # noqa: E402


class FakeJudge:
    """Answers judge v2 ({"connected"}) and the funny judge ({"funny"}) by a marker in the lines: CONN and FUNNY. `fail` raises."""

    def __init__(self, fail=False):
        self.calls, self.fail = [], fail
        self.input_tokens = self.output_tokens = self.cache_read_tokens = self.cache_write_tokens = 0

    def chat(self, system, user, *, json_reply=False, temperature=0.0, validate=None, deadline_s=None):
        key = next(iter(json_reply["required"]))
        self.calls.append((key, user))
        if self.fail:
            raise sf.llm.LLMError("down")
        marker = "CONN" if key == "connected" else "FUNNY"
        return json.dumps({key: marker in user})


def thread(k, line1, conn=True, funny=True, stem=None):
    lines = [f"{line1} {'CONN' if conn else 'x'} {'FUNNY' if funny else 'y'}", "b", "c", "d", "e"]
    return {"k": k, "stem": stem or s2.stem(line1), "line1": lines[0], "lines": lines, "premise": f"premise {line1}", "raw": f"raw-{k}-{line1}"}


def cand(i, threads, subject=None):
    return {"id": f"t{i:04d}", "subject": subject or f"topic {i}", "threads": threads, "request": "sys\n\n{}", "hint_i": None}


def mini_pool(n):
    return {"digest": "abcd1234", "prompts": [{"id": f"t{i:04d}", "split": "train", "half": s2.HALVES[i % 2]} for i in range(n)]}


# --- the numbers ---------------------------------------------------------------------------------------------------------

def test_kappa_on_known_tables():
    assert sf.kappa({"tp": 1, "fn": 1, "tn": 2, "fp": 0}) == pytest.approx(0.5)
    assert sf.kappa({"tp": 10, "fn": 0, "tn": 10, "fp": 0}) == pytest.approx(1.0)
    assert sf.kappa({"tp": 5, "fn": 5, "tn": 5, "fp": 5}) == pytest.approx(0.0)
    assert sf.kappa({"tp": 0, "fn": 0, "tn": 4, "fp": 0}) is None, "all-no on both sides: chance agreement is 1"
    assert sf.kappa({"tp": 0, "fn": 5, "tn": 0, "fp": 5}) == pytest.approx(-1.0)


def test_metrics_precision_recall_rates_and_intervals():
    user = [True] * 6 + [False] * 4
    judge = [True, True, True, True, False, False, True, False, False, False]
    m = sf.metrics(user, judge)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (4, 1, 2, 3)
    assert m["agreement"] == pytest.approx(0.7) and m["precision"] == pytest.approx(0.8) and m["recall"] == pytest.approx(4 / 6)
    assert m["user_yes_rate"] == 0.6 and m["judge_yes_rate"] == 0.5 and m["judge_yes"] == 5 and m["user_yes"] == 6
    lo, hi = m["precision_ci"]
    assert lo < 0.8 < hi and 0 <= lo and hi <= 1
    assert sf.wilson(0, 0) is None
    assert sf.metrics([False] * 3, [False] * 3)["precision"] is None, "no judge-yes: precision is undefined, not zero"


def test_the_proposed_bar_needs_precision_enough_yes_bits_and_kappa():
    bar = sf.PROPOSED_BAR
    assert bar == {"precision": 0.75, "min_yes": 16, "kappa": 0.4}

    def m(tp, fp, fn, tn):
        return sf.metrics([True] * tp + [False] * fp + [True] * fn + [False] * tn, [True] * tp + [True] * fp + [False] * fn + [False] * tn)
    assert sf.passes_bar(m(18, 2, 10, 50), bar)
    assert not sf.passes_bar(m(14, 1, 10, 55), bar), "only 15 judge-yes bits"
    assert not sf.passes_bar(m(16, 8, 4, 52), bar), "precision 67%"
    assert not sf.passes_bar(m(18, 2, 40, 20), bar), "precision fine, kappa under 0.4"


def test_the_cheapest_passing_judge_is_chosen_and_none_means_no_filter():
    good, bad = {"precision": .9, "judge_yes": 20, "kappa": .6}, {"precision": .5, "judge_yes": 20, "kappa": .1}
    bar = sf.PROPOSED_BAR
    assert sf.choose({"haiku": good, "opus": good}, bar) == "haiku"
    assert sf.choose({"haiku": bad, "opus": good}, bar) == "opus"
    assert sf.choose({"haiku": bad, "opus": bad}, bar) is None


def test_projection_multiplies_the_rates_and_says_how_many_bits_the_gate_needs():
    p = sf.projection(2200, connected_rate=0.8, funny_rate=0.5, cap_keep=0.65)
    assert p["rows_per_bit"] == pytest.approx(0.26) and p["projected_rows"] == pytest.approx(572)
    assert p["bits_for_bar"] == 4616 and p["bar_rows"] == 1200 == s2.BARS["rows_min"]
    assert sf.projection(100, 0.8, 0.0)["bits_for_bar"] is None


# --- the judges and their cache ------------------------------------------------------------------------------------------

def test_the_funny_judge_is_cached_by_text_and_an_outage_is_not_cached(tmp_path):
    t = thread(0, "a")
    j = FakeJudge()
    assert sf.judge_funny(j, t["lines"], "haiku", tmp_path) == (True, True)
    assert sf.judge_funny(j, t["lines"], "haiku", tmp_path) == (True, False) and len(j.calls) == 1
    assert sf.judge_funny(j, t["lines"], "opus", tmp_path) == (True, True), "another model has its own cache"
    down = FakeJudge(fail=True)
    assert sf.judge_funny(down, thread(1, "b")["lines"], "haiku", tmp_path) == (None, True)
    assert sf.judge_funny(j, thread(1, "b")["lines"], "haiku", tmp_path) == (True, True)


def test_the_rubric_is_versioned_drafted_by_claude_and_its_text_is_in_the_cache_key(monkeypatch):
    assert sf.RUBRIC_ID == "funny-v1" and "drafted by Claude" in sf.RUBRIC_STATUS
    before = sf.funny_digest("haiku")
    monkeypatch.setattr(sf, "FUNNY_RUBRIC", sf.FUNNY_RUBRIC + " Be strict.")
    assert sf.funny_digest("haiku") != before
    for needle in ("setup", "surprises", "pays off", "anxious robot", "safe for the room"):
        assert needle in sf.FUNNY_RUBRIC
    assert json.loads(json.dumps(sf.FUNNY_SCHEMA))["required"] == ["funny"]


def test_judge_sample_prints_the_haiku_cost(tmp_path):
    items = [{"hash": "h", "lines": thread(i, f"w{i}")["lines"]} for i in range(3)]
    out = []
    res = sf.judge_sample(FakeJudge(), {"items": items}, "haiku", tmp_path, out=out.append)
    assert res["calls"] == 3 and res["failed"] == 0 and "$" in out[0]
    again = sf.judge_sample(FakeJudge(), {"items": items}, "haiku", tmp_path, out=out.append)
    assert again["calls"] == 0, "a rerun asks only what is missing"


# --- the sample ----------------------------------------------------------------------------------------------------------

def sample_cands(n=300):
    cs = []
    for i in range(n):
        if i % 6 == 0:  # best thread not connected, second is
            ts = [thread(0, f"w{i}a", conn=False), thread(1, f"w{i}b")]
        elif i % 6 == 1:  # no connected thread at all
            ts = [thread(0, f"w{i}a", conn=False)]
        else:
            ts = [thread(0, f"w{i}a")]
        cs.append(cand(i, ts))
    return cs


def test_the_sample_is_40_topic_and_40_headline_connected_threads_best_first_and_frozen(tmp_path):
    pool, cands = mini_pool(300), sample_cands()
    s = sf.build_sample(pool, cands, FakeJudge(), tmp_path)
    assert len(s["items"]) == 80 and collections.Counter(i["half"] for i in s["items"]) == {"topic": 40, "headline": 40}
    assert all("CONN" in i["lines"][0] for i in s["items"]), "only connected threads are shown"
    by_id = {c["id"]: c for c in cands}
    for i in s["items"]:
        want = next(t for t in by_id[i["id"]]["threads"] if "CONN" in t["lines"][0])
        assert i["k"] == want["k"], "the best connected thread of the bit"
    assert len({i["id"] for i in s["items"]}) == 80
    assert 0 < s["connected_rate"] < 1 and s["judge_v2"] == tc.judge_digest("v2") and s["visited"] >= 80
    frozen = pathlib.Path(sf.sample_path(tmp_path)).read_text(encoding="utf-8")
    again = sf.build_sample(mini_pool(10), [], FakeJudge(), tmp_path, seed="other")
    assert again == s and sf.sample_path(tmp_path).read_text(encoding="utf-8") == frozen, "a frozen sample is never rebuilt"


def test_the_sample_refuses_when_a_half_cannot_fill(tmp_path):
    with pytest.raises(SystemExit):
        sf.build_sample(mini_pool(100), sample_cands(100), FakeJudge(), tmp_path)


# --- the bar and the vote ------------------------------------------------------------------------------------------------

def frozen_sample(tmp_path):
    return sf.build_sample(mini_pool(300), sample_cands(), FakeJudge(), tmp_path)


def test_vote_refuses_until_the_bar_is_fixed_and_a_bar_cannot_change_after_votes(tmp_path):
    s = frozen_sample(tmp_path)
    with pytest.raises(SystemExit):
        sf.vote(s, tmp_path, read=lambda _: "y", out=lambda *_: None)
    sf.set_bar(tmp_path)
    assert sf.vote(s, tmp_path, limit=1, read=lambda _: "y", out=lambda *_: None) == 1
    with pytest.raises(SystemExit):
        sf.set_bar(tmp_path, precision=0.5)


def test_vote_is_blind_resumable_stamped_and_q_stops(tmp_path):
    s = frozen_sample(tmp_path)
    sf.set_bar(tmp_path)
    for i in s["items"]:  # the judge's answers exist on disk; the vote must not show them
        sf.judge_funny(FakeJudge(), i["lines"], "haiku", tmp_path)
    shown, answers = [], iter(["y", "maybe", "n", "q"])
    n = sf.vote(s, tmp_path, read=lambda prompt: (shown.append(prompt), next(answers))[1], out=shown.append)
    assert n == 2, "an invalid answer is asked again, no skip"
    state = sf.read_votes(tmp_path)["answers"]
    h = [i["hash"] for i in s["items"][:2]]
    assert state[h[0]]["funny"] is True and state[h[1]]["funny"] is False and all(a["at"].endswith("+00:00") for a in state.values())
    assert not any("judge" in x.lower() or "funny\": " in x for x in shown), "the judge's answer is never shown"
    assert any(s["items"][0]["premise"] in x for x in shown) and all("y/n/q" in x for x in shown if "?" in x)
    shown2 = []
    assert sf.vote(s, tmp_path, limit=3, read=lambda _: "y", out=shown2.append) == 5
    assert not any(s["items"][0]["premise"] in x for x in shown2), "answered bits are not asked again"


# --- the score -----------------------------------------------------------------------------------------------------------

def scored_setup(tmp_path, yes_user=28, haiku_yes_idx=None, opus_missing=False):
    s = frozen_sample(tmp_path)
    sf.set_bar(tmp_path)
    state = {"seed": sf.SEED, "answers": {i["hash"]: {"funny": k < yes_user, "at": "t"} for k, i in enumerate(s["items"])}}
    dp._write(sf.vote_path(tmp_path), state)
    for model in sf.MODELS:
        if model == "opus" and opus_missing:
            continue
        for k, i in enumerate(s["items"]):
            yes = k < yes_user if model == "haiku" else k < 18
            dp._write(sf.funny_path(tmp_path, model, i["lines"]), {"funny": yes})
    return s


def test_score_reports_per_model_metrics_picks_haiku_first_and_projects_the_yield(tmp_path):
    scored_setup(tmp_path)
    res = sf.score(tmp_path)
    assert res["status"] == "done" and res["chosen"] == "haiku" and res["rubric"] == "funny-v1"
    h = res["models"]["haiku"]
    assert h["precision"] == 1.0 and h["kappa"] == pytest.approx(1.0) and h["user_yes"] == 28 and h["passes"]
    assert res["models"]["opus"]["recall"] == pytest.approx(18 / 28)
    p = res["projection"]
    assert p["basis_model"] == "haiku" and p["funny_rate"] == pytest.approx(28 / 80) and p["bits"] == s2.N_TRAIN
    assert "use haiku" in res["verdict"] and "Verdict" in sf.table(res) and "rows" in sf.table(res)


def test_score_is_pending_without_a_bar_or_votes_and_flags_a_missing_judge(tmp_path):
    s = frozen_sample(tmp_path)
    assert sf.score(tmp_path)["status"] == "pending"
    sf.set_bar(tmp_path)
    assert sf.score(tmp_path)["status"] == "pending"
    scored_setup(tmp_path, opus_missing=True)
    res = sf.score(tmp_path)
    assert res["models"]["opus"] == {"incomplete": 80} and res["chosen"] == "haiku"
    assert "incomplete" in sf.table(res) and s


def test_a_negative_result_when_no_judge_passes(tmp_path):
    s = frozen_sample(tmp_path)
    sf.set_bar(tmp_path)
    dp._write(sf.vote_path(tmp_path), {"seed": sf.SEED, "answers": {i["hash"]: {"funny": k % 2 == 0, "at": "t"} for k, i in enumerate(s["items"])}})
    for model in sf.MODELS:
        for k, i in enumerate(s["items"]):
            dp._write(sf.funny_path(tmp_path, model, i["lines"]), {"funny": k % 3 == 0})
    res = sf.score(tmp_path)
    assert res["chosen"] is None and "not used" in res["verdict"]


def test_params_pin_the_sample_the_votes_and_the_judge_digests(tmp_path):
    scored_setup(tmp_path)
    p = sf.params(tmp_path)
    assert p["rubric"] == "funny-v1" and set(p["judge_digests"]) == set(sf.MODELS) and p["sample_digest"]


# --- the filtered export -------------------------------------------------------------------------------------------------

def test_select_takes_the_best_thread_that_is_connected_funny_and_under_the_cap(tmp_path):
    cands = [cand(0, [thread(0, "i just", funny=False), thread(1, "so what")]),         # best not funny: next
             cand(1, [thread(0, "i just", conn=False), thread(1, "apparently it", conn=True)]),  # best not connected: next
             cand(2, [thread(0, "i just", funny=False), thread(1, "x y", funny=False)]),       # none funny: dropped
             cand(3, [thread(0, "i just")])]
    fake_conn, fake_fun = FakeJudge(), FakeJudge()
    flt = sf.Filter(fake_conn, fake_fun, "haiku", tmp_path)
    chosen, report = s2.select(cands, passes=flt)
    assert [(c["id"], t["k"]) for c, t in chosen] == [("t0000", 1), ("t0001", 1), ("t0003", 0)]
    assert report["dropped"]["filter"] == 1


def test_connectedness_is_asked_before_funniness_and_a_thread_the_cap_refuses_is_never_judged(tmp_path):
    cands = [cand(i, [thread(0, "i just"), thread(1, f"other{i}")]) for i in range(60)]
    conn, fun = FakeJudge(), FakeJudge()
    flt = sf.Filter(conn, fun, "haiku", tmp_path)
    s2.select(cands, passes=flt)
    funny_asked = [u for k, u in fun.calls]
    assert all(k == "connected" for k, _ in conn.calls) and all(k == "funny" for k, _ in fun.calls)
    assert len(funny_asked) == len(conn.calls), "every connected thread gets one funny question, no more"
    unconnected = FakeJudge()
    flt2 = sf.Filter(unconnected, fun2 := FakeJudge(), "haiku", tmp_path / "b")
    assert flt2(cands[0], thread(5, "z", conn=False)) is False and fun2.calls == [], "no funny call for an unconnected thread"
    assert len(flt.seen) < 120, "threads behind a full stem were not judged"


def test_filter_summary_counts_what_was_judged(tmp_path):
    flt = sf.Filter(FakeJudge(), FakeJudge(), "haiku", tmp_path)
    for t in (thread(0, "a"), thread(1, "b", funny=False), thread(2, "c", conn=False)):
        flt({}, t)
    s = flt.summary()
    assert s["connected"] == [2, 3] and s["funny"] == [1, 2] and s["pass_rate"] == pytest.approx(1 / 3)
    assert s["rubric_id"] == "funny-v1" and s["judge_model"] == "haiku" and s["judge_v2_digest"] == tc.judge_digest("v2")
    assert "Exp 30" in s["note"] and "qwen3" in s["note"]


def test_end_to_end_the_filtered_export_picks_judge_yes_and_records_the_judges(tmp_path):
    pool = s2.build_pool(stock(), app_material.load_topics("topics-v2"), v1_topics=s2.v1_tagged())
    root, out = tmp_path / "s2", tmp_path / "train"
    dp._write(dp.pool_path(root), pool)
    client = FakeOllama().client()
    dp.write("train", client, FakeSafety(), s2.with_hints(pool, False), root=root, n=6, out=lambda *_: None)
    ids = [p["id"] for p in pool["prompts"] if p["split"] == "train"][:6]
    rows = []
    for b in ids:  # thread 0 beats 1 and 2, thread 1 beats 2: usable order 0, 1
        rows += [{"bit": b, "i": 0, "j": 1, "status": "label", "winner": 0}, {"bit": b, "i": 0, "j": 2, "status": "label", "winner": 0},
                 {"bit": b, "i": 1, "j": 2, "status": "label", "winner": 1}]
    path = dt.label_file(root, "train", client.model)
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    class Odd(FakeJudge):  # connected always; funny only when the thread's number is even
        def chat(self, system, user, *, json_reply=False, **kw):
            key = next(iter(json_reply["required"]))
            self.calls.append((key, user))
            n = int(user.split("thread ")[1].split()[0])
            return json.dumps({key: True if key == "connected" else n % 2 == 0})
    manifest = sf.filtered_export(client.model, "haiku", root=root, out_dir=out, out=lambda *_: None, conn_client=Odd(), funny_client=Odd())
    sft = dt.read_jsonl(out / s2.SFT_FUNNY)
    assert 0 < len(sft) <= 6 and (out / s2.MANIFEST_FUNNY).exists() and not (out / s2.SFT_FILE).exists()
    f = manifest["filter"]
    assert f["used"] and f["rubric_id"] == "funny-v1" and f["judge_model"] == "haiku" and f["judge_v2_digest"] == tc.judge_digest("v2")
    assert f["funny"][0] > 0 and f["pass_rate"] is not None and "opening_style" not in json.dumps(sft)
    for row in sft:
        reply = json.loads(row["completion"])
        assert int(reply["jokes"][0].split("thread ")[1].split()[0]) % 2 == 0, "every exported thread is judge-yes"
    plain = s2.export(client.model, root=root, out_dir=out, out=lambda *_: None)
    assert plain["filter"] == {"used": False} and (out / s2.SFT_FILE).exists(), "the unfiltered path still works beside it"
    assert plain["rows"] >= manifest["rows"]


# --- growing the pool ----------------------------------------------------------------------------------------------------

def test_a_longer_pool_extends_a_shorter_one_and_extend_pool_keeps_old_prompts(tmp_path):
    topics, v1 = app_material.load_topics("topics-v2"), s2.v1_tagged()
    short = s2.build_pool(stock(450), topics, n_train=400, v1_topics=v1)
    long = s2.build_pool(stock(450), topics, n_train=500, v1_topics=v1)
    tr = lambda p: [x for x in p["prompts"] if x["split"] == "train"]  # noqa: E731
    assert tr(long)[:400] == tr(short) and len(tr(long)) == 500
    assert [x for x in long["prompts"] if x["split"] == "eval"] == [x for x in short["prompts"] if x["split"] == "eval"]
    assert collections.Counter(x["half"] for x in tr(long)[400:]) == {"topic": 50, "headline": 50}
    rec = stock(450)
    dp._write(tmp_path / "headlines.json", rec)
    dp._write(dp.pool_path(tmp_path), short)
    grown = s2.extend_pool(100, root=tmp_path, headlines=rec)
    assert tr(grown)[:400] == tr(short) and len(tr(grown)) == 500 and grown["digest"] != short["digest"]
    assert grown["extended_from"][0] == {"digest": short["digest"], "train_bits": 400}
    assert dp._read(dp.pool_path(tmp_path))["digest"] == grown["digest"]
    with pytest.raises(SystemExit):
        s2.extend_pool(3, root=tmp_path, headlines=rec)


# --- the pre-registered top-up (the user's rule, 2026-12-01) -------------------------------------------------------------

def votes_and_judges(tmp_path, s, user, judge):
    """user(k) and judge(k) give the answers for item k; both judges answer the same."""
    state = {"seed": sf.SEED, "answers": {i["hash"]: {"funny": user(k), "at": "t"} for k, i in enumerate(s["items"])}}
    dp._write(sf.vote_path(tmp_path), state)
    for model in sf.MODELS:
        for k, i in enumerate(s["items"]):
            dp._write(sf.funny_path(tmp_path, model, i["lines"]), {"funny": judge(k)})


def borderline_setup(tmp_path):
    # judge says yes on the first 40, the user on 30 of those plus none after: precision 30/40 = 0.75, right at the bar
    s = frozen_sample(tmp_path)
    sf.set_bar(tmp_path)
    votes_and_judges(tmp_path, s, user=lambda k: k < 30, judge=lambda k: k < 40)
    return s


def test_the_sample_is_80_bits_and_the_bar_is_borderline_within_5_points():
    assert sf.N_CALIB == 80 and sf.TOPUP_N == 40 and sf.BORDERLINE == 0.05
    bar = sf.PROPOSED_BAR
    assert sf.borderline({"haiku": {"precision": 0.72, "kappa": 0.6}}, bar)
    assert sf.borderline({"haiku": {"precision": 0.9, "kappa": 0.44}}, bar)
    assert sf.borderline({"haiku": {"precision": 0.80, "kappa": 0.35}}, bar), "both ends of the zone count"
    assert not sf.borderline({"haiku": {"precision": 0.81, "kappa": 0.46}}, bar)
    assert not sf.borderline({"haiku": {"precision": 0.5, "kappa": 0.1}}, bar), "a clear fail is not borderline"


def test_a_borderline_score_chooses_no_judge_until_the_top_up(tmp_path):
    borderline_setup(tmp_path)
    res = sf.score(tmp_path)
    assert res["status"] == "needs_topup" and res["chosen"] is None and res["borderline"] and "topup" in res["verdict"]


def test_a_clear_score_refuses_the_top_up(tmp_path):
    scored_setup(tmp_path)
    assert sf.score(tmp_path)["status"] == "done"
    with pytest.raises(SystemExit, match="not borderline"):
        sf.topup_sample(mini_pool(300), sample_cands(), FakeJudge(), tmp_path)


def test_the_top_up_adds_40_new_bits_once_keeps_the_first_80_and_their_votes(tmp_path):
    s = borderline_setup(tmp_path)
    votes_before = dict(sf.read_votes(tmp_path)["answers"])
    t = sf.topup_sample(mini_pool(300), sample_cands(), FakeJudge(), tmp_path)
    assert len(t["items"]) == 120 and t["items"][:80] == s["items"], "the first 80 stay, in order"
    new = t["items"][80:]
    assert collections.Counter(i["half"] for i in new) == {"topic": 20, "headline": 20}
    assert not {i["id"] for i in new} & {i["id"] for i in s["items"]}, "no bit twice"
    assert t["topped_up"]["from"] == 80 and t["topped_up"]["reasons"] and t["digest"] != s["digest"]
    assert sf.read_votes(tmp_path)["answers"] == votes_before
    assert sf.score(tmp_path)["status"] == "pending", "the new bits need votes"
    asked = []
    sf.vote(t, tmp_path, read=lambda _: "n", out=asked.append)
    assert sum("Bit " in x for x in asked) == 40, "only the new bits are asked"
    with pytest.raises(SystemExit, match="once"):
        sf.topup_sample(mini_pool(300), sample_cands(), FakeJudge(), tmp_path)


def test_after_the_top_up_a_borderline_result_is_final(tmp_path):
    borderline_setup(tmp_path)
    t = sf.topup_sample(mini_pool(300), sample_cands(), FakeJudge(), tmp_path)
    votes_and_judges(tmp_path, t, user=lambda k: k < 30, judge=lambda k: k < 40)
    res = sf.score(tmp_path)
    assert res["status"] == "done" and res["borderline"] and res["chosen"] == "haiku", "no second top-up: the 120-bit result stands"


def test_the_sample_takes_only_fully_labelled_bits_while_write_runs(tmp_path, monkeypatch):
    pool = {"digest": "abcd1234", "prompts": [{"id": f"t{i:04d}", "split": "train", "half": s2.HALVES[i % 2]} for i in range(3)]}
    dp._write(dp.pool_path(tmp_path), pool)
    rows = [{"bit": "t0000", "i": 0, "j": 1, "status": "label"}, {"bit": "t0001", "i": 0, "j": 1, "status": "label"},
            {"bit": "t0001", "i": 0, "j": 2, "status": "missing"}]
    path = sf.dt.label_file(tmp_path, "train", "w")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    written = [(p, {"threads": []}) for p in pool["prompts"]]  # t0002 was written after label: no rows at all
    monkeypatch.setattr(sf.dt, "written_bits", lambda *a, **k: written)
    seen = {}
    monkeypatch.setattr(sf.s2, "candidates", lambda r, b: seen.update(rows=r, bits=b) or [])
    sf.load_cands("w", tmp_path)
    assert set(seen["bits"]) == {"t0000"} and {r["bit"] for r in seen["rows"]} == {"t0000"}


def test_the_connected_only_export_asks_no_funny_judge_and_keeps_only_connected_threads(tmp_path):
    pool = s2.build_pool(stock(), app_material.load_topics("topics-v2"), v1_topics=s2.v1_tagged())
    root, out = tmp_path / "s2", tmp_path / "train"
    dp._write(dp.pool_path(root), pool)
    client = FakeOllama().client()
    dp.write("train", client, FakeSafety(), s2.with_hints(pool, False), root=root, n=6, out=lambda *_: None)
    ids = [p["id"] for p in pool["prompts"] if p["split"] == "train"][:6]
    rows = []
    for b in ids:
        rows += [{"bit": b, "i": 0, "j": 1, "status": "label", "winner": 0}, {"bit": b, "i": 0, "j": 2, "status": "label", "winner": 0},
                 {"bit": b, "i": 1, "j": 2, "status": "label", "winner": 1}]
    path = dt.label_file(root, "train", client.model)
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    class Odd(FakeJudge):  # connected only when the thread's number is even; a funny question fails the test
        def chat(self, system, user, *, json_reply=False, **kw):
            key = next(iter(json_reply["required"]))
            assert key == "connected", "connected-only mode must never ask the funny judge"
            self.calls.append((key, user))
            return json.dumps({key: int(user.split("thread ")[1].split()[0]) % 2 == 0})
    judge = Odd()
    manifest = sf.connected_export(client.model, root=root, out_dir=out, out=lambda *_: None, conn_client=judge)
    sft = dt.read_jsonl(out / s2.SFT_CONN)
    assert 0 < len(sft) <= 6 and (out / s2.MANIFEST_CONN).exists() and not (out / s2.SFT_FUNNY).exists()
    f = manifest["filter"]
    assert f["used"] and f["mode"] == "connected only" and "Exp 45" in f["why"] and "rubric_id" not in f
    for row in sft:
        assert int(json.loads(row["completion"])["jokes"][0].split("thread ")[1].split()[0]) % 2 == 0, "every row is connected"
    assert judge.calls and s2.score(out, s2.SFT_CONN, s2.MANIFEST_CONN)["rows"] == len(sft)
