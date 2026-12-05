"""Exp 51 (D-142): the blind B-against-S2e1D2 form. Fake eval bits, no network."""
import csv
import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from sim import s2_eval as se  # noqa: E402
from sim import writer_vote as wv  # noqa: E402


def fake_root(tmp_path, monkeypatch, n=20, missing=()):
    prompts = [{"id": f"p{i:02d}"} for i in range(n)]
    def bit_of(root, writer, p):
        if (writer, p["id"]) in missing:
            return None
        return {"threads": [{"safe": True, "lines": [f"{writer} {p['id']} line {k}" for k in range(5)]}]}
    monkeypatch.setattr(se, "bit_of", bit_of)
    monkeypatch.setattr(se, "eval_sha", lambda prompts: "sha")
    return prompts


def test_plan_is_seeded_skips_prompts_missing_a_writer_and_keeps_each_side_with_its_writer(tmp_path, monkeypatch):
    prompts = fake_root(tmp_path, monkeypatch, missing={("humor-qwen3-B", "p03")})
    a, b = wv.plan(tmp_path, prompts), wv.plan(tmp_path, prompts)
    assert a == b and len(a) == wv.N_PAIRS and "p03" not in {p["id"] for p in a}
    for p in a:
        assert {p["side1"], p["side2"]} == {"B", "S2e1D2"}
        assert p["bit1"][0].startswith(wv.WRITERS[p["side1"]]) and p["bit2"][0].startswith(wv.WRITERS[p["side2"]])


def test_make_freezes_the_plan_and_the_form_has_no_name_field(tmp_path, monkeypatch):
    prompts = fake_root(tmp_path, monkeypatch)
    d = wv.make(tmp_path, prompts, out=lambda *_: None)
    key = json.loads((d / "key.json").read_text(encoding="utf-8"))
    assert key["bar"] == 0.60 and key["min_votes"] == 60 and len(key["pairs"]) == 12 and "bit1" not in key["pairs"][0]
    assert not (d / "make_form.gs").exists()
    pairs = wv.from_key(tmp_path, prompts, key)
    assert [p["bit1"] for p in pairs] == [p["bit1"] for p in wv.plan(tmp_path, prompts)]
    gs = wv.form_script(pairs)
    assert "Your name" not in gs and "Both equal" in gs and "setCollectEmail(false)" in gs and r"'BIT 1\n'" in gs and "addPageBreakItem" in gs
    with pytest.raises(SystemExit):
        wv.make(tmp_path, prompts, out=lambda *_: None)


def write_csv(path, rows, n=12):
    cols = ["Timestamp"] + [wv.COLUMN.format(n=k) for k in range(1, n + 1)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in rows:
            w.writerow({"Timestamp": "x", **{wv.COLUMN.format(n=k): v for k, v in r.items()}})


def key_with(sides):
    return {"bar": 0.6, "min_votes": 60, "pairs": [{"pair": k, "id": f"p{k}", "side1": s, "side2": "B" if s == "S2e1D2" else "S2e1D2"}
                                                    for k, s in enumerate(sides, 1)]}


def test_score_maps_bit_sides_to_writers_and_drops_ties_from_the_share(tmp_path):
    key = key_with(["S2e1D2", "B", "S2e1D2"])
    write_csv(tmp_path / "r.csv", [{1: "Bit 1", 2: "Bit 1", 3: "Both equal"}, {1: "Bit 2", 2: "Bit 2", 3: "Bit 1"}], n=3)
    r = wv.score(tmp_path / "r.csv", key)
    assert (r["S2e1D2_wins"], r["B_wins"], r["equal"], r["decided"]) == (3, 2, 1, 5)
    assert r["per_rater"] == [{"S2e1D2": 1, "B": 1, "equal": 1}, {"S2e1D2": 2, "B": 1, "equal": 0}]
    assert r["verdict"] == "too few votes: B stays"


@pytest.mark.parametrize("wins,want", [(36, "bar met: S2e1D2 becomes the default"), (35, "bar not met: B stays")])
def test_the_bar_is_60_percent_of_decided_votes(tmp_path, wins, want):
    key = key_with(["S2e1D2"] * 12)
    rows, left = [], wins
    for _ in range(5):  # 60 decided votes
        rows.append({k: ("Bit 1" if (left := left - 1) >= 0 else "Bit 2") for k in range(1, 13)})
    write_csv(tmp_path / "r.csv", rows)
    r = wv.score(tmp_path / "r.csv", key)
    assert r["decided"] == 60 and r["S2e1D2_wins"] == wins and r["verdict"] == want


def test_power_matches_the_binomial():
    assert wv.p_meets_bar(0.5, 85) < 0.05 and wv.p_meets_bar(0.65, 85) > 0.8 and abs(wv.p_meets_bar(0.6, 1) - 0.6) < 1e-9


def test_versions_cover_every_pair_in_different_orders_and_score_merges_their_sheets(tmp_path):
    a, b = wv.orders(12)
    assert sorted(a) == sorted(b) == list(range(1, 13)) and a != b and a != list(range(1, 13))
    key = {"bar": 0.6, "min_votes": 1, "pairs": [{"pair": n, "side1": "S2e1D2", "side2": "B"} for n in range(1, 13)]}
    write_csv(tmp_path / "a.csv", [{1: "Bit 1"}])
    write_csv(tmp_path / "b.csv", [{1: "Bit 2"}, {2: "Bit 1"}])
    r = wv.score([tmp_path / "a.csv", tmp_path / "b.csv"], key)
    assert r["raters"] == 3 and (r["S2e1D2_wins"], r["B_wins"]) == (2, 1)
