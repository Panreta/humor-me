"""D-129 / Exp 43: the show memory (gen-v6), the distinct pick and the repeat check. Invented lines only; no model."""
import hashlib
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))

from app import distinct, generate  # noqa: E402
from app.log import SessionLog, read_session  # noqa: E402
from app.show import UniformSelector, _marginal, _pick_thread  # noqa: E402
from sim import repeat_check as rc  # noqa: E402
from tests.test_generate import CTX, Filter, Gen, client, completion, show, thread_of, thread_reply  # noqa: E402

# sha256 of the system prompts as they were before D-129: frozen byte for byte (Exp 24, 26 and 27 measured them)
FROZEN = {"gen-v4": "c0941a33c8dbdda856693a59885284b5c8a010cc16984d9da62d33a46ffdd2fe",
          "gen-v5": "d2cce7d55e8ff9102eae28799a1d8d7e291ef440d5731d49075575d38799ece4"}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def ask(prompt_id, told=(), played=()):
    """The system prompt and the user message a generator sends, read from the request."""
    c, seen = client((200, completion(thread_reply())))
    g = generate.ThreadGenerator(c, prompt_id=prompt_id, told=list(told))
    for premise, lines in played:
        g.remember(premise, lines)
    g.generate("cynic", 1, 0, CTX)
    body = seen[0]["messages"]
    return body[0]["content"], json.loads(body[1]["content"])


# --- gen-v6 and the show memory ---

def test_gen_v4_and_v5_system_prompts_are_byte_identical_and_their_user_message_has_no_new_field():
    for pid, digest in FROZEN.items():
        system, user = ask(pid, played=[("a tax form", ["I was built to file."])])
        assert sha(generate.PROMPTS[pid]) == digest
        assert set(user) == {"venue", "energy", "premises_already_told"} and user["premises_already_told"] == ["a tax form"]
        assert "openers_already_used" not in system and "subjects_already_used" not in system
    assert generate.PROMPT_ID == "gen-v5"  # v6 is chosen by PROMPT_ID env or argument only, until Exp 43 adopts it


def test_gen_v6_is_gen_v5_plus_one_sentence_and_adds_two_fields():
    assert generate.PROMPTS["gen-v6"].replace(generate._SHOW_MEMORY, "") == generate.PROMPTS["gen-v5"]
    system, user = ask("gen-v6", played=[("fees", ["I just got a notification that " + "x" * 200, "tag."])])
    assert "openers_already_used" in system and "subjects_already_used" in system
    assert user["premises_already_told"] == ["fees"] and user["subjects_already_used"] == ["fees"]
    assert len(user["openers_already_used"]) == 1 and len(user["openers_already_used"][0]) == generate.OPENER_CHARS
    assert user["openers_already_used"][0].startswith("I just got a notification")
    assert generate.ThreadGenerator(client((200, completion("x")))[0], prompt_id="gen-v6").generator_id == "gen-v6:m"


def test_a_played_thread_enters_the_memory_a_guess_only_once_adopted_and_a_new_show_starts_empty():
    c, _ = client((200, completion(thread_reply())))

    class Fetched(generate.ThreadGenerator):
        def _fetch(self, mode, context, draw=None, bit=None):
            return ("p", [[f"{mode} {len(self._bits)}.{j}.{t}" for t in range(2)] for j in range(5)], [f"prem {mode} {len(self._bits)}.{t}" for t in range(2)], [])

    g = Fetched(c, prompt_id="gen-v6")
    g.generate("cynic", 0, 0, CTX)
    g.played_thread(0, 1)
    assert g.played_lines() == [[f"cynic 0.{j}.1" for j in range(5)]] and g._told == ["prem cynic 0.1"]
    g.generate_speculative("observer", 1, 0, CTX)
    assert len(g.played_lines()) == 1 and len(g._told) == 1  # a guess adds nothing
    g.discard(1, "observer")
    g.played_thread(1, 0)  # nothing real for bit 1: ignored
    assert len(g.played_lines()) == 1
    g.generate_speculative("wordsmith", 1, 0, CTX)
    g.adopt(1, "wordsmith")
    g.played_thread(1, 0)
    assert [p[0] for p in g.played_lines()] == ["cynic 0.0.1", "wordsmith 1.0.0"]
    assert Fetched(c, prompt_id="gen-v6").played_lines() == []  # one generator per show
    g.played_lines().clear()  # a copy: the caller cannot rewrite the show's memory
    assert len(g.played_lines()) == 2


# --- the distinct pick ---

def thread_batches(threads):
    """threads[t] = its 5 lines; a joke-major list of Batch."""
    return [generate.Batch("p", "x", [t[j] for t in threads]) for j in range(5)]


def five(opener, rest="and then a tag"):
    return [opener] + [f"{rest} {i}" for i in range(4)]


PLAYED = [five("I was built to count socks.", "socks drawer count")]
SAME = five("I was built to alphabetize pens.", "pens alphabetize shelf")  # same first 3 words as a played opener
NEW = five("Nobody warned me about parking.", "parking meter ticket")


def test_overlap_scores_opener_repeat_above_any_content_overlap_and_zero_with_nothing_played():
    assert distinct.overlap(SAME, []) == 0.0 and distinct.overlap(NEW, PLAYED) < distinct.OPENER_PENALTY
    assert distinct.overlap(SAME, PLAYED) >= distinct.OPENER_PENALTY > distinct.overlap(NEW, PLAYED)
    assert distinct.overlap(PLAYED[0], PLAYED) == pytest.approx(distinct.OPENER_PENALTY + 1.0)  # same text: Jaccard 1
    assert distinct.opener_key("I Was  BUILT, to count") == ("i", "was", "built")
    assert distinct.opener_repeats([PLAYED[0][0], SAME[0], NEW[0], "Nobody warned me twice."]) == 2


def test_the_distinct_pick_takes_the_lower_overlap_thread_among_the_tied_ones_only():
    batches = thread_batches([SAME, NEW, SAME])
    passing = [[0, 1, 2]] * 5
    for seed in range(20):
        t, tied = _pick_thread(batches, passing, UniformSelector(seed), PLAYED)
        assert (t, tied) == (1, [1])
    # a full thread is never traded for a partial one: the distinct thread (1) misses a joke, so it is not tied for most
    partial = [[0, 1, 2]] * 4 + [[0, 2]]
    assert all(_pick_thread(batches, partial, UniformSelector(s), PLAYED)[0] in (0, 2) for s in range(20))


def test_exact_ties_stay_uniform_and_off_is_todays_pick_stream_exactly():
    batches = thread_batches([SAME, SAME, SAME])
    passing = [[0, 1, 2]] * 5
    picks = [_pick_thread(batches, passing, UniformSelector(s), PLAYED) for s in range(300)]
    assert {t for t, _ in picks} == {0, 1, 2} and all(tied == [0, 1, 2] for _, tied in picks)
    assert all(150 > sum(t == k for t, _ in picks) > 50 for k in range(3))
    mixed = thread_batches([SAME, NEW, SAME])
    for s in range(30):  # played=None is the uniform rule, with the same random stream as before the change
        a, b = UniformSelector(s), UniformSelector(s)
        assert _pick_thread(mixed, passing, a) == (b.pick([0, 1, 2])[0], [0, 1, 2])
        assert _pick_thread(mixed, passing, a, []) == (_pick_thread(mixed, passing, b)[0], [0, 1, 2])  # nothing played yet: all tie


def test_the_logged_probabilities_follow_the_rule_and_sum_to_one():
    batches = thread_batches([SAME, NEW, NEW])
    passing = [[0, 1, 2], [0, 1, 2], [0, 2], [0, 1, 2], [0, 1, 2]]  # thread 1 misses joke 2 -> thread 1 is not tied for most
    t, tied = _pick_thread(batches, passing, UniformSelector(0), PLAYED)
    assert tied == [2] and t == 2  # of the full threads (0 and 2) thread 2 overlaps least
    for joke, ok in enumerate(passing):
        probs = {i: _marginal(i, ok, tied) for i in ok}
        assert sum(probs.values()) == pytest.approx(1.0)
        assert probs[2] == 1.0 and all(p == 0.0 for i, p in probs.items() if i != 2)
    # two exact ties among the distinct threads: 1/2 each, and a borrowed line when one of them is rejected at a joke
    t2, tied2 = _pick_thread(thread_batches([SAME, NEW, NEW]), [[0, 1, 2]] * 5, UniformSelector(1), PLAYED)
    assert tied2 == [1, 2] and [_marginal(i, [0, 1, 2], tied2) for i in range(3)] == [0.0, 0.5, 0.5]
    assert sum(_marginal(i, [0, 2], tied2) for i in (0, 2)) == pytest.approx(1.0) and _marginal(2, [0, 2], tied2) == 0.75


class Memory(Gen):
    """The fake generator with the show memory, as the real one keeps it."""

    def __init__(self):
        super().__init__(threads=3)
        self.mem = []

    def played_thread(self, bit, thread):
        self.mem.append([f"{self.tag} {bit}.{j}.{thread}" for j in range(5)])

    def played_lines(self):
        return list(self.mem)


def test_a_show_logs_its_pick_rule_and_off_logs_uniform_and_changes_nothing_else(tmp_path):
    off, _ = show(tmp_path, Memory(), Filter(), n_bits=2, seed=3)
    on, _ = show(tmp_path, Memory(), Filter(), n_bits=2, seed=3, pick_rule=distinct.DISTINCT)
    start = lambda rows: next(r for r in rows if r["event"] == "show_start")  # noqa: E731
    assert start(off)["pick_rule"] == "uniform" and start(on)["pick_rule"] == "distinct-v1"
    probs = lambda rows: [r["pick_prob"] for r in rows if r["event"] == "joke_played"]  # noqa: E731
    assert probs(off) and all(0 < p <= 1 for p in probs(off) + probs(on))
    assert len({thread_of(r["text"]) for r in on if r["event"] == "joke_played" and r["bit"] == 0}) == 1
    # A generator with no show memory cannot be picked by distinctness, so the log must say uniform (what ran), not distinct
    plain, _ = show(tmp_path, Gen(threads=3), Filter(), n_bits=2, seed=3, pick_rule=distinct.DISTINCT)
    assert start(plain)["pick_rule"] == "uniform"


def test_the_env_switch_is_off_unless_asked_and_an_old_log_without_pick_rule_is_still_readable(tmp_path):
    assert distinct.pick_rule({}) == "uniform" and distinct.pick_rule({"DISTINCT_PICK": "0"}) == "uniform"
    assert distinct.pick_rule({"DISTINCT_PICK": "1"}) == "distinct-v1" == distinct.pick_rule({"DISTINCT_PICK": " On "})
    rows, _ = show(tmp_path, Memory(), Filter(), n_bits=1)
    path = SessionLog(tmp_path).path
    start = {k: v for k, v in next(r for r in rows if r["event"] == "show_start").items() if k != "pick_rule"}
    path.write_text(json.dumps(start) + "\n", encoding="utf-8")
    assert read_session(path)[0]["event"] == "show_start"
    with pytest.raises(ValueError, match="pick_rule"):
        path.write_text(json.dumps({**start, "pick_rule": "other"}) + "\n", encoding="utf-8")
        read_session(path)


# --- sim/repeat_check ---

def fake_bit(show_, arm, bit, opener, wall=1.0, lost=(), played=True):
    lines = [opener] + [f"tag {bit} {i}" for i in range(4)]
    return {"show": show_, "arm": arm, "bit": bit, "mode": "cynic", "wall_s": wall, "lost": list(lost), "failure": None,
            "pick_rule": rc.ARMS[arm]["pick"], "played": {"thread": 0, "tied": [0], "premise": f"p{bit}", "lines": lines} if played else None}


def fake_show(show_, arm, openers):
    return [fake_bit(show_, arm, b, o) for b, o in enumerate(openers)]


SAMEN = ["I was built to a"] * 8
VARIED = [f"Word{b} {b} thing" for b in range(8)]


def test_the_opener_repeat_count_and_share_on_fixed_shows():
    assert rc.opener_share(fake_show(0, "A", SAMEN)) == 1.0  # 7 of 7
    assert rc.opener_share(fake_show(0, "B", VARIED)) == 0.0
    mixed = ["I was built to a", "Hello there you", "I was built to b", "Hello there you again", "x y z", "q r s", "t u v", "w x y"]
    assert rc.opener_share(fake_show(0, "A", mixed)) == pytest.approx(2 / 7)
    assert rc.opener_share([fake_bit(0, "A", 0, "x y z"), fake_bit(0, "A", 1, "x y z", played=False)] + fake_show(0, "A", VARIED)[2:]) == 0.0


def test_the_arms_share_each_shows_modes_and_context_and_the_plan_is_seeded():
    p = rc.plans()
    assert p == rc.plans() and len(p) == 10 and all(len(s["modes"]) == 8 for s in p) and p != rc.plans(seed="other")
    assert rc.pick_seed(1, 2) == rc.pick_seed(1, 2) != rc.pick_seed(2, 1)
    assert set(rc.ARMS) == {"A", "B"} and (rc.ARMS["A"]["prompt"], rc.ARMS["A"]["pick"]) == ("gen-v5", "uniform")
    assert (rc.ARMS["B"]["prompt"], rc.ARMS["B"]["pick"]) == ("gen-v6", "distinct-v1")


class Scripted:
    """The writer: every call returns a thread whose lines say the bit it was asked for; the safety check passes."""

    deadline_s = None
    json_schema = False
    model = "m"
    local = False
    bad_replies = 0

    def __init__(self, opener="Nothing"):
        self.calls, self.opener = 0, opener

    def chat(self, system, user, **kw):
        self.calls += 1
        data = json.loads(user)
        k = len(data["premises_already_told"])
        return json.dumps({"premise": f"premise {k}.{self.calls}", "jokes": [f"{self.opener} {k} {self.calls} line {j}." for j in range(5)]})


class Pass:
    def check(self, text, age):
        return type("V", (), {"ok": True, "reason": ""})()


def test_play_show_writes_every_bit_resumes_from_the_cache_and_restores_the_memory(tmp_path):
    plan = rc.plans(1, 3)[0]
    first = Scripted()
    recs = rc.play_show(first, Pass(), plan, "B", tmp_path)
    assert [r["bit"] for r in recs] == [0, 1, 2] and all(r["played"] and r["pick_rule"] == "distinct-v1" for r in recs)
    assert first.calls == 3 * generate.K  # K calls per bit
    again = Scripted()
    assert rc.play_show(again, Pass(), plan, "B", tmp_path) == recs and again.calls == 0  # resumed: nothing rewritten
    (rc.bit_path(tmp_path, 0, "B", 2)).unlink()
    third = Scripted()
    rec = rc.play_show(third, Pass(), plan, "B", tmp_path)[2]
    assert third.calls == 3  # only the missing bit is written, and it was told the first two bits' premises
    assert rec["played"]["premise"].startswith("premise 2.")
    assert all("lines" in r["played"] for r in recs)


def test_distinct_arm_avoids_a_repeated_opener_where_uniform_cannot(tmp_path):
    class Pool(Scripted):
        def chat(self, system, user, **kw):
            self.calls += 1
            k = len(json.loads(user)["premises_already_told"])
            opener = "I was built to" if self.calls % 3 else f"Fresh start {self.calls}"
            return json.dumps({"premise": f"p {self.calls}", "jokes": [f"{opener} x{k} line {j}." for j in range(5)]})

    plan = rc.plans(1, 4)[0]
    b = rc.play_show(Pool(), Pass(), plan, "B", tmp_path)
    assert distinct.opener_repeats(rc.openers(b)) == 0  # one fresh thread per bit, and the rule finds it after bit 0 (which may be either)
    assert all(r["played"]["tied"] for r in b)


def test_the_paired_bar_is_a_minus_b_with_a_bootstrap_ci_and_needs_two_shows():
    a, b = np.full(10, 0.6), np.full(10, 0.1)
    bar = rc.paired_bar(a, b)
    assert bar["mean_diff"] == pytest.approx(0.5) and bar["ci_above_zero"] and bar["n_paired"] == 10
    assert not rc.paired_bar(a, a)["ci_above_zero"] and rc.paired_bar(a[:1], b[:1])["mean_diff"] is None


def result(share_b=0.1, p95=8.0, lost=0.0, vote=None, share_a=0.7):
    shows_a = {s: fake_show(s, "A", SAMEN if share_a > 0.5 else VARIED) for s in range(10)}
    shows_b = {s: fake_show(s, "B", VARIED) for s in range(10)}
    for recs in shows_b.values():
        recs[0]["wall_s"] = p95
    stats = {"A": rc.arm_stats(shows_a), "B": rc.arm_stats(shows_b)}
    stats["B"]["opener_share_mean"], stats["B"]["lost_to_time_share"] = share_b, lost
    paired = rc.paired_bar(np.array([1.0] * 10), np.array([share_b] * 10))
    return {"arms": stats, "opener_paired": paired, "vote": vote}


def test_the_verdicts_follow_the_bars():
    assert rc.verdict(result())["status"] == "pending-vote"
    assert rc.verdict(result(vote={"passes": True}))["status"] == "adopt"
    assert rc.verdict(result(vote={"passes": False}))["status"] == "user-decides"
    assert rc.verdict(result(share_b=0.26))["status"] == "reject"  # above 2/8
    assert rc.verdict(result(share_b=0.25))["a_opener"]  # exactly 2/8 passes
    assert rc.verdict(result(p95=12.5))["b_speed"] is False and rc.verdict(result(lost=0.06))["status"] == "reject"
    flat = result(share_b=0.1)
    flat["opener_paired"] = rc.paired_bar(np.full(10, 0.1), np.full(10, 0.1))
    assert rc.verdict(flat)["a_opener"] is False  # the CI of A - B is not above 0


def test_arm_stats_count_threads_lost_to_time_and_bits_that_went_to_the_bank():
    s = {0: [fake_bit(0, "B", 0, "a b c", lost=["GenerationError: a call outlived the bit's budget", "LLMError: http 503"]),
             fake_bit(0, "B", 1, "d e f", played=False, wall=11.0)]}
    st = rc.arm_stats(s)
    assert st["threads_lost"] == 2 and st["threads_lost_to_time"] == 1 and st["bits_to_bank"] == 1
    assert st["lost_to_time_share"] == pytest.approx(1 / (2 * generate.K)) and st["bit_p95_s"] == 11.0


def test_the_blind_vote_pairs_the_same_bit_hides_the_arm_and_tallies(tmp_path):
    records = {(s, a): fake_show(s, a, [f"{a} {s} {b} open" for b in range(8)]) for s in range(4) for a in "AB"}
    items = rc.vote_items(records)
    assert len(items) == 10 and rc.vote_items(records) == items
    assert all(it["X"] != it["Y"] and {it["X"], it["Y"]} == {"A", "B"} for it in items)
    assert {k.split("-")[0] for k in (it["key"] for it in items)} <= {"0", "1", "2", "3"}
    assert not rc.vote_tally(items, {})["complete"]
    ans = {it["key"]: ("X" if it["X"] == "B" else "Y") for it in items[:4]}
    ans.update({it["key"]: "tie" for it in items[4:5]})
    ans.update({it["key"]: ("X" if it["X"] == "A" else "Y") for it in items[5:]})
    t = rc.vote_tally(items, ans)
    assert (t["A"], t["B"], t["ties"], t["complete"], t["passes"]) == (5, 4, 1, True, True)  # B wins or ties 5
    ans[items[4]["key"]] = ("X" if items[4]["X"] == "A" else "Y")
    assert rc.vote_tally(items, ans)["passes"] is False


def test_the_theme_judge_is_cached_and_an_outage_is_not_a_repeat(tmp_path):
    class Judge:
        def __init__(self, replies):
            self.replies, self.n = list(replies), 0

        def chat(self, system, user, **kw):
            self.n += 1
            r = self.replies.pop(0)
            if isinstance(r, Exception):
                raise r
            return json.dumps({"repeat": r})

    recs = fake_show(0, "A", ["a b c", "d e f", "g h i"])
    judge = Judge([False, True, False])  # bit 1 vs 0: no; bit 2 vs 0: yes; bit 2 vs 1: no (every pair is asked)
    out = rc.theme_repeats(judge, recs[:3], tmp_path)
    assert out == {"bits_checked": 2, "theme_repeats": 1, "unjudged": 0} and judge.n == 3
    cached = Judge([])
    assert rc.theme_repeats(cached, recs[:3], tmp_path) == out and cached.n == 0
    down = Judge([rc.llm.LLMError("503", 503)] * 3)
    other = fake_show(1, "A", ["j k l", "m n o"])
    assert rc.theme_repeats(down, other, tmp_path) == {"bits_checked": 1, "theme_repeats": 0, "unjudged": 1}


def test_the_record_holds_counts_only_no_joke_text(tmp_path):
    records = {(s, a): fake_show(s, a, SAMEN if a == "A" else VARIED) for s in range(3) for a in "AB"}
    theme = {a: {"theme_repeats": 0, "bits_checked": 21} for a in "AB"}
    res = rc.score(records, theme, tmp_path)
    text = json.dumps(res)
    assert "tag " not in text and "was built" not in text and res["n_shows"] == 3
    assert res["verdict"]["status"] in ("reject", "pending-vote", "adopt", "user-decides") and res["review"]["asked"] <= rc.REVIEW_N
