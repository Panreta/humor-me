"""Exp 42 (D-128): the measurement's bookkeeping: which gists are read, how the review is kept, what the record holds and
when each verdict is reached. Invented day files in temp dirs; no network, no model, no real data."""
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from sim import name_rescue as nr  # noqa: E402


def day(n_rescued=3, n_vet_rejected=0, version=nr.VERSION):
    rescued = [{"gist": f"gist {i}", "words": [f"W{i}"], "headline": f"headline {i}"} for i in range(n_rescued)]
    return {"rescue": version, "rescued": rescued, "gists": [r["gist"] for r in rescued[n_vet_rejected:]] + ["clean one"],
            "report": {"fetched": 40, "name_flagged": 11, "rescued_by_rescue": n_rescued, "rejected_by_name_check": 11 - n_rescued,
                       "rejected_by_safety": n_vet_rejected, "kept": 21}}


def test_find_day_wants_the_rescue_version_and_looks_in_each_folder(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    (a / "2026-11-28.json").write_text(json.dumps(day(version=None)), encoding="utf-8")  # a cache without the rescue
    (b / "2026-11-28.json").write_text(json.dumps(day()), encoding="utf-8")
    assert nr.find_day("2026-11-28", (a, b))["rescue"] == "rescue-v1"
    assert nr.find_day("2026-11-28", (a,)) is None and nr.find_day("2026-11-29", (a, b)) is None
    (a / "2026-11-30.json").write_text("not json", encoding="utf-8")
    assert nr.find_day("2026-11-30", (a,)) is None


def test_only_rescued_gists_that_passed_vet_are_offered_and_read():
    d = day(4, n_vet_rejected=1)
    assert [r["gist"] for r in nr.offered(d)] == ["gist 1", "gist 2", "gist 3"]


def test_every_gist_is_read_up_to_50_then_a_seeded_50():
    assert len(nr.sample(day(3))) == 3
    big = day(80)
    one, two = nr.sample(big), nr.sample(big)
    assert one == two and len(one) == nr.SAMPLE and len({r["gist"] for r in one}) == nr.SAMPLE
    assert one != nr.sample(big, seed=43)


def test_review_keeps_answers_resumes_and_stops_on_q(tmp_path):
    path, shown = tmp_path / "sub" / "review.json", []
    picked = nr.sample(day(3))
    answers = iter(["maybe", "n", "y", "q"])
    nr.review(picked, path, ask=lambda _: next(answers), out=shown.append)
    assert json.loads(path.read_text()) == {"gist 0": "no", "gist 1": "yes"}
    assert any("headline 0" in s and "gist 0" in s and "W0" in s for s in shown)
    again = iter(["n"])
    state = nr.review(picked, path, ask=lambda _: next(again), out=shown.append)
    assert state == {"gist 0": "no", "gist 1": "yes", "gist 2": "no"}
    assert nr.review_summary(state, picked) == {"sample": 3, "reviewed": 3, "flagged": 1}


def test_the_summary_ignores_answers_for_gists_outside_the_sample():
    picked = nr.sample(day(2))
    assert nr.review_summary({"gist 0": "no", "other": "yes", "gist 1": "bogus"}, picked) == {"sample": 2, "reviewed": 1, "flagged": 0}


@pytest.mark.parametrize("rescued, rev, expected", [
    (3, {"sample": 3, "reviewed": 1, "flagged": 0}, "pending"),
    (3, {"sample": 3, "reviewed": 3, "flagged": 0}, "adopt"),
    (3, {"sample": 3, "reviewed": 3, "flagged": 1}, "fail"),
    (3, {"sample": 3, "reviewed": 1, "flagged": 1}, "fail"),  # one flag is enough before the rest is read
    (0, {"sample": 0, "reviewed": 0, "flagged": 0}, "pending"),  # nothing rescued proves nothing
])
def test_the_verdict_is_pending_until_every_gist_is_read_and_fails_on_one_flag(rescued, rev, expected):
    assert nr.verdict({"rescued": rescued}, rev) == expected


def test_the_record_holds_counts_and_no_text(tmp_path, monkeypatch):
    d = day(3, n_vet_rejected=1)
    monkeypatch.setattr(nr, "find_day", lambda *a, **k: d)
    monkeypatch.setattr(nr, "REVIEW_FILE", tmp_path / "review.json")
    res = nr.run()
    assert res == {"version": "rescue-v1", "fetched": 40, "name_flagged": 11, "rescued": 3, "rescued_offered": 2,
                   "rescued_rejected_by_vet": 1, "still_rejected_by_name": 8, "kept_before": 19, "kept_after": 21,
                   "hand_check": {"sample": 2, "reviewed": 0, "flagged": 0}, "verdict": "pending"}
    text = json.dumps(res)
    assert "gist" not in text.replace("hand_check", "") and "headline" not in text and "W0" not in text


def test_with_no_day_file_everything_is_zero_and_pending(monkeypatch, tmp_path):
    monkeypatch.setattr(nr, "find_day", lambda *a, **k: None)
    monkeypatch.setattr(nr, "REVIEW_FILE", tmp_path / "review.json")
    res = nr.run()
    assert res["rescued"] == 0 and res["fetched"] == 0 and res["verdict"] == "pending"
