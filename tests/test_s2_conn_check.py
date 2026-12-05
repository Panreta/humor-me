"""Exp 46: judge v2 against the user's blind labels on qwen3 training threads (Exp 30's check on S2's bits)."""
import json

import pytest

from sim import dpo_pairs as dp
from sim import dpo_train as dt
from sim import s2_conn_check as cc
from sim import s2_funny as sf
from sim import thread_coherence as tc


def lines(i, k):
    return [f"bit {i} thread {k} line {j}" for j in range(5)]


def setup(tmp_path, monkeypatch, n=60, calib=()):
    prompts = [{"id": f"t{i:04d}", "split": "train", "half": ("topic", "headline")[i % 2]} for i in range(n)]
    pool = {"digest": "abcd1234", "prompts": prompts}
    dp._write(dp.pool_path(tmp_path), pool)
    recs = {}
    for i, p in enumerate(prompts):
        threads = [{"lines": lines(i, k), "safe": k != 1} for k in range(3)]  # thread 1 is never clean
        recs[p["id"]] = (p, {"threads": threads})
    monkeypatch.setattr(dt, "written_bits", lambda split, writer, pool_, root: [recs[p["id"]] for p in pool_["prompts"]])
    monkeypatch.setattr(dt, "garbled", lambda t: False)
    if calib:
        dp._write(sf.sample_path(tmp_path), {"items": [{"id": c} for c in calib]})
    return pool, recs


def test_the_draw_is_10_per_half_one_clean_thread_each_seeded_and_skips_the_calibration_bits(tmp_path, monkeypatch):
    calib = tuple(f"t{i:04d}" for i in range(0, 40))
    pool, recs = setup(tmp_path, monkeypatch, calib=calib)
    d = cc.draw(pool, tmp_path)
    assert len(d["items"]) == 20 and sum(i["half"] == "topic" for i in d["items"]) == 10
    assert not {i["id"] for i in d["items"]} & set(calib), "Exp 45's bits are excluded"
    assert len({i["id"] for i in d["items"]}) == 20, "one thread per bit"
    assert all(i["k"] != 1 for i in d["items"]), "only clean threads are drawn"
    assert all(i["hash"] == tc.thread_hash(recs[i["id"]][1]["threads"][i["k"]]["lines"]) for i in d["items"])
    assert cc.draw(pool, tmp_path)["digest"] == d["digest"], "seeded: the same draw every time"
    assert cc.draw(pool, tmp_path, seed="other")["digest"] != d["digest"]


def test_the_draw_never_looks_at_a_verdict(tmp_path, monkeypatch):
    pool, recs = setup(tmp_path, monkeypatch)
    before = cc.draw(pool, tmp_path)["digest"]
    for p, rec in recs.values():  # cache a verdict for every thread: the draw must not move
        for t in rec["threads"]:
            dp._write(tc.verdict_path(tmp_path, tc.thread_hash(t["lines"]), "v2"), {"connected": False})
    assert cc.draw(pool, tmp_path)["digest"] == before


def test_freeze_keeps_the_first_sample_and_refuses_a_changed_draw(tmp_path, monkeypatch):
    pool, recs = setup(tmp_path, monkeypatch)
    s = cc.freeze(tmp_path)
    assert cc.freeze(tmp_path)["digest"] == s["digest"]
    dp._write(dp.pool_path(tmp_path), {**pool, "prompts": pool["prompts"][::-1]})
    with pytest.raises(SystemExit, match="different sample"):
        cc.freeze(tmp_path)


def test_too_few_bits_refuses(tmp_path, monkeypatch):
    pool, _ = setup(tmp_path, monkeypatch, n=10)
    with pytest.raises(SystemExit, match="only 10 threads"):
        cc.draw(pool, tmp_path)


def test_label_is_blind_resumable_and_q_stops(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    s = cc.freeze(tmp_path)
    shown = []
    answers = iter(["x", "y", "n", "q"])
    assert cc.label(s, tmp_path, read=lambda _: next(answers), out=shown.append) == 2
    assert all("Thread" in x for x in shown) and not any(w in "".join(shown).lower() for w in ("topic", "headline", "connected", "judge"))
    assert shown[0].endswith(tc.judge_user(s["items"][0]["lines"])), "the voter sees exactly what the judge sees"
    rest = iter(["y"] * 30)
    assert cc.label(s, tmp_path, read=lambda _: next(rest), out=lambda _: None) == 20
    saved = json.loads(cc.labels_path(tmp_path).read_text(encoding="utf-8"))
    assert saved["sample_digest"] == s["digest"] and len(saved["answers"]) == 20


def scored(tmp_path, monkeypatch, user, judge):
    setup(tmp_path, monkeypatch)
    s = cc.freeze(tmp_path)
    dp._write(cc.labels_path(tmp_path), {"answers": {i["hash"]: ("y" if u else "n") for i, u in zip(s["items"], user)}})
    for i, j in zip(s["items"], judge):
        dp._write(tc.verdict_path(tmp_path, i["hash"], "v2"), {"connected": j})
    return cc.score(tmp_path)


def test_trusted_needs_under_40_percent_disagreement_and_both_kinds_right(tmp_path, monkeypatch):
    user = [True] * 14 + [False] * 6
    judge = [True] * 14 + [False] * 6
    judge[0] = judge[1] = False  # 2 judge-no on user-yes
    judge[14] = judge[15] = judge[16] = judge[17] = judge[18] = True  # 5 judge-yes on user-no: 7 disagreements
    r = scored(tmp_path, monkeypatch, user, judge)
    assert r["status"] == "done" and r["disagree"] == 7 and r["trusted"] and r["verdict"] == "trusted"
    assert r["confusion"] == {"judge_yes_user_yes": 12, "judge_yes_user_no": 5, "judge_no_user_yes": 2, "judge_no_user_no": 1}
    assert r["precision"] == pytest.approx(12 / 17) and r["user_one_bit"] == 14 and r["judge_connected"] == 17


def test_a_relabel_after_judging_is_counted_and_the_first_answer_kept(tmp_path, monkeypatch):
    r = scored(tmp_path, monkeypatch, [True] * 16 + [False] * 4, [True] * 20)
    s = cc.freeze(tmp_path)
    state = cc.read_labels(tmp_path)
    h = s["items"][16]["hash"]
    state["answers"][h] = "y"
    state["changes"] = {h: {"was": "n", "now": "y"}}
    dp._write(cc.labels_path(tmp_path), state)
    r2 = cc.score(tmp_path)
    assert r["changed_after_judging"] == 0 and r2["changed_after_judging"] == 1
    assert r2["user_one_bit"] == 17 and r2["user_one_bit_as_first_labelled"] == 16


def test_eight_disagreements_void_the_judge(tmp_path, monkeypatch):
    user = [True] * 12 + [False] * 8
    judge = [True] * 20
    judge[0] = False
    r = scored(tmp_path, monkeypatch, user, judge)
    assert r["disagree"] == 9 and not r["trusted"]


def test_a_judge_that_always_says_connected_is_not_trusted(tmp_path, monkeypatch):
    user = [True] * 17 + [False] * 3
    r = scored(tmp_path, monkeypatch, user, [True] * 20)
    assert r["disagree"] == 3 and not r["both_classes"] and not r["trusted"] and r["verdict"] == "untrusted"


def test_no_separate_jokes_thread_is_said_plainly(tmp_path, monkeypatch):
    r = scored(tmp_path, monkeypatch, [True] * 20, [True] * 20)
    assert not r["trusted"] and r["verdict"] == "untrusted: no separate-jokes thread to test"


def test_pending_until_every_thread_has_a_label_and_a_verdict(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    s = cc.freeze(tmp_path)
    assert cc.score(tmp_path)["status"] == "pending"
    dp._write(cc.labels_path(tmp_path), {"answers": {i["hash"]: "y" for i in s["items"]}})
    r = cc.score(tmp_path)
    assert r["status"] == "pending" and r["labelled"] == 20 and r["judged"] == 0


def test_judge_asks_only_uncached_threads_and_the_record_holds_no_text(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    s = cc.freeze(tmp_path)
    dp._write(tc.verdict_path(tmp_path, s["items"][0]["hash"], "v2"), {"connected": True})

    class Client:
        calls = 0

        def chat(self, *a, **k):
            Client.calls += 1
            return '{"connected": false}'
    v = cc.verdicts(s, tmp_path, Client())
    assert Client.calls == 19 and v[s["items"][0]["hash"]] is True
    dp._write(cc.labels_path(tmp_path), {"answers": {i["hash"]: "n" for i in s["items"]}})
    r = cc.score(tmp_path)
    text = json.dumps(r)
    assert r["status"] == "done" and not any(f"thread {k} line" in text for k in range(3))
