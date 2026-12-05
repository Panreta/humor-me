"""Exp 48: base qwen3 and S2, each under gen-v4 and gen-v5, labelled blind by the user."""
import numpy as np
import pytest

from sim import dpo_pairs as dp
from sim import dpo_train as dt
from sim import prompt_vs_sft as ps


def prompts(n=60):
    return [{"id": f"e{i:03d}", "half": ("topic", "headline")[i % 2]} for i in range(n)]


def setup(tmp_path, monkeypatch, ps_=None, unclean=()):
    """Every cell written; `unclean` lists (pid, cell) bits with no clean thread."""
    ps_ = ps_ or prompts()
    recs = {}
    for p in ps_:
        for ci, c in enumerate(ps.CELLS):
            safe = (p["id"], c) not in unclean
            recs[(p["id"], c)] = {"threads": [{"lines": [f"{p['id']} c{ci} {k} {j}" for j in range(5)], "safe": safe and k != 1} for k in range(3)]}
    monkeypatch.setattr(ps, "bit_of", lambda root, w, pr, p: recs.get((p["id"], (w, pr))))
    monkeypatch.setattr(dt, "garbled", lambda t: False)
    return ps_, recs


def test_the_draw_is_balanced_paired_clean_and_seeded(tmp_path, monkeypatch):
    p, recs = setup(tmp_path, monkeypatch)
    d = ps.draw(p, tmp_path)
    assert len(d["items"]) == 4 * ps.N_PROMPTS
    pids = {i["pid"] for i in d["items"]}
    assert len(pids) == ps.N_PROMPTS and sum(i["half"] == "topic" for i in d["items"]) == 2 * ps.N_PROMPTS
    for pid in pids:  # paired: every drawn prompt has exactly one thread from each cell
        assert sorted((i["writer"], i["prompt_id"]) for i in d["items"] if i["pid"] == pid) == sorted(ps.CELLS)
    assert all(i["k"] != 1 for i in d["items"]), "only clean threads"
    assert ps.draw(p, tmp_path)["digest"] == d["digest"]
    assert ps.draw(p, tmp_path, seed="other")["digest"] != d["digest"]


def test_a_prompt_with_an_unclean_cell_is_skipped_and_counted(tmp_path, monkeypatch):
    first = ps.draw(*setup(tmp_path, monkeypatch)[:1], tmp_path)
    victim = first["items"][0]["pid"]
    p, _ = setup(tmp_path, monkeypatch, unclean={(victim, ("S2", "gen-v4"))})
    d = ps.draw(p, tmp_path)
    assert victim not in {i["pid"] for i in d["items"]} and d["skipped_no_clean"] >= 1


def test_the_draw_refuses_before_every_cell_is_written(tmp_path, monkeypatch):
    p, recs = setup(tmp_path, monkeypatch)
    for k in [k for k in recs if k[1] == ("S2", "gen-v5")]:
        del recs[k]
    with pytest.raises(SystemExit, match="not written"):
        ps.draw(p, tmp_path)


def test_labels_are_by_position_and_the_screen_hides_writer_and_prompt(tmp_path, monkeypatch):
    p, _ = setup(tmp_path, monkeypatch)
    s = ps.draw(p, tmp_path)
    shown = []
    answers = iter(["y", "n", "q"])
    assert ps.label(s, tmp_path, read=lambda q: next(answers), out=shown.append) == 2
    assert ps.read_labels(tmp_path)["answers"] == {"0": "y", "1": "n"}
    assert not any(w in x for x in shown for w in ("S2", "base", "gen-v")), "nothing names the cell"
    again = iter(["y"] * 200)
    assert ps.label(s, tmp_path, read=lambda q: next(again), out=lambda x: None) == len(s["items"])


def test_contrasts_are_paired_differences_with_a_bootstrap_interval():
    a, b = np.ones(30), np.r_[np.zeros(20), np.ones(10)]
    r = ps.paired(a, b)
    assert r["diff"] == pytest.approx(20 / 30) and r["discordant"] == 20 and r["above_zero"]
    same = ps.paired(a, a)
    assert same["diff"] == 0 and not same["above_zero"] and not same["below_zero"]


def test_score_reads_the_deciding_contrasts(tmp_path, monkeypatch):
    p, _ = setup(tmp_path, monkeypatch)
    s = ps.freeze(p, tmp_path)
    # base under gen-v4 is never one bit; every other cell always is
    answers = {str(j): ("n" if (i["writer"], i["prompt_id"]) == ("base", "gen-v4") else "y") for j, i in enumerate(s["items"])}
    dp._write(ps.labels_path(tmp_path), {"sample_digest": s["digest"], "answers": answers})
    res = ps.score(tmp_path)
    assert res["status"] == "done"
    assert res["cells"]["base/gen-v4"]["one_bit"] == 0 and res["cells"]["S2/gen-v5"]["one_bit"] == ps.N_PROMPTS
    assert res["contrasts"]["prompt_on_base"]["above_zero"] and res["contrasts"]["sft_on_v4"]["above_zero"]
    assert res["contrasts"]["sft_on_v5"]["diff"] == 0
    assert res["verdict"] == {"prompt": "the prompt connects base qwen3's lines", "sft": "S2 connects its lines without being asked"}


def test_score_is_pending_until_every_thread_is_labelled(tmp_path, monkeypatch):
    p, _ = setup(tmp_path, monkeypatch)
    s = ps.freeze(p, tmp_path)
    dp._write(ps.labels_path(tmp_path), {"sample_digest": s["digest"], "answers": {"0": "y"}})
    assert ps.score(tmp_path)["status"] == "pending"


def test_write_bit_passes_the_prompt_id_to_the_generator(monkeypatch):
    seen = {}

    class Gen:
        def __init__(self, client, prompt_id, told, material):
            seen["prompt_id"] = prompt_id
            self.generator_id = f"{prompt_id}:m"

        def set_tonight(self, t):
            pass

    monkeypatch.setattr(dp.generate, "ThreadGenerator", Gen)
    monkeypatch.setattr(dp, "tonight_for", lambda p, d: None)
    dp.new_generator(object(), {"told": []}, {}, "gen-v4")
    assert seen["prompt_id"] == "gen-v4"
    dp.new_generator(object(), {"told": []}, {})
    assert seen["prompt_id"] == dp.generate.PROMPT_ID, "the default stays the live prompt"
