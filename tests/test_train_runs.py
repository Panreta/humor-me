"""The training-run record: numbers from trainer_state.json, the curves smoothed, nothing else."""
import json

import pytest

from sim import train_runs as trn


def state(losses, epochs=2, evals=(), dpo=False):
    n = len(losses)
    h = []
    for i, l in enumerate(losses, 1):
        r = {"step": i, "epoch": epochs * i / n, "loss": l, "mean_token_accuracy": 0.8, "num_tokens": 100.0 * i}
        if dpo:
            r.update({"rewards/accuracies": 1.0, "rewards/margins": 2.0})
        h.append(r)
    for e, v in evals:
        h.append({"step": int(n * e / epochs), "epoch": float(e), "eval_loss": v})
    return {"global_step": n, "num_train_epochs": epochs, "log_history": h}


def test_rolling_mean_starts_at_step_one_and_averages_the_last_k():
    assert trn.rolling([1, 2, 3, 4], k=2) == [1.0, 1.5, 2.5, 3.5]
    assert trn.rolling([5.0], k=10) == [5.0]


def test_summary_counts_epochs_final_and_eval_loss():
    s = trn.summarize(state([1.0] * 10 + [0.5] * 10, evals=[(1, 0.6), (2, 0.7)]), "sft")
    assert s["steps"] == 20 and s["steps_per_epoch"] == 10 and s["first_loss"] == 1.0
    assert s["final_loss"] == pytest.approx(0.5) and s["mean_loss"] == pytest.approx(0.75)
    assert s["train_loss_by_epoch"] == {"1": pytest.approx(1.0), "2": pytest.approx(0.5)}
    assert s["eval_loss_by_epoch"] == {"1": 0.6, "2": 0.7}
    assert len(s["curve"]) == 20 and "final_reward_accuracy" not in s


def test_dpo_runs_report_reward_accuracy_and_margin():
    s = trn.summarize(state([0.693, 0.5, 0.3], epochs=1, dpo=True), "dpo")
    assert s["final_reward_accuracy"] == 1.0 and s["final_reward_margin"] == 2.0


def test_record_holds_only_known_runs_and_no_text(tmp_path, monkeypatch):
    monkeypatch.setattr(trn, "RUNS_DIR", tmp_path)
    (tmp_path / "trainer_state_S2.json").write_text(json.dumps(state([0.9, 0.8])), encoding="utf-8")
    p = trn.params()
    assert list(p["files"]) == ["S2"]
    res = trn.run(**p)
    assert set(res["runs"]) == {"S2"} and res["runs"]["S2"]["checkpoint"] == "sft_S2/checkpoint-218"
    text = json.dumps(res["runs"])
    assert "completion" not in text and "prompt" not in text
