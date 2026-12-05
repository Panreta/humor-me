"""Training runs on Explorer, as numbers: the loss curves of every writer trained (S, B, C, S2 and the 4-epoch S2 run).

Each run's `trainer_state.json` (its last checkpoint's, downloaded by the user through OOD Files and renamed
`trainer_state_<run>.json` under `data/dpo/train/runs/`, gitignored) holds the loss at every step. This turns them into one record,
`reports/metrics/train_runs.json`: numbers only (a run's log has no text), so the curves can be charted from the repo.

Usage (laptop): python -m sim.train_runs --record
"""
import argparse
import hashlib
import json
import pathlib

import numpy as np

from sim import cache

NAME = "train_runs"
ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "data" / "dpo" / "train" / "runs"
# run -> (kind, what it trained on, the checkpoint its file came from). S is B's SFT step (D-126); A is the untrained base: no run.
RUNS = {"S": ("sft", "sft_B.jsonl, 728 rows", "sft_B/checkpoint-182"),
        "B": ("dpo", "dpo_B.jsonl, Haiku's pairs, on top of S", "dpo_B"),
        "C": ("dpo", "dpo_C.jsonl, the user's 119 pairs, on the base", "dpo_C"),
        "S2": ("sft", "sft_S2_conn.jsonl, 869 rows, S's recipe", "sft_S2/checkpoint-218"),
        "S2_4ep": ("sft", "sft_S2_conn.jsonl, 869 rows, 4 epochs, 60 validation rows", "sft_S2_4ep/checkpoint-436")}
SMOOTH = 10  # steps in the rolling mean of a curve; judgment call, not measured
TAIL = 10  # steps averaged for "final loss"


def path_of(run: str, d: pathlib.Path | None = None) -> pathlib.Path:
    return (d or RUNS_DIR) / f"trainer_state_{run}.json"


def file_sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:8]


def rolling(x: list[float], k: int = SMOOTH) -> list[float]:
    """Trailing mean over up to k steps (the first steps average what exists), so the curve starts at step 1."""
    c = np.cumsum([0.0, *x])
    return [float((c[i + 1] - c[max(0, i + 1 - k)]) / (i + 1 - max(0, i + 1 - k))) for i in range(len(x))]


def summarize(state: dict, kind: str) -> dict:
    h = state["log_history"]
    train = [r for r in h if "loss" in r]
    evals = [r for r in h if "eval_loss" in r]
    loss = [r["loss"] for r in train]
    epochs = state.get("num_train_epochs")
    per_epoch = {}
    for e in range(1, int(epochs or 0) + 1):
        xs = [r["loss"] for r in train if e - 1 < r["epoch"] <= e + 1e-9]
        per_epoch[str(e)] = float(np.mean(xs)) if xs else None
    out = {"kind": kind, "steps": state["global_step"], "epochs": epochs, "steps_per_epoch": state["global_step"] / epochs if epochs else None,
           "first_loss": loss[0], "final_loss": float(np.mean(loss[-TAIL:])), "mean_loss": float(np.mean(loss)), "train_loss_by_epoch": per_epoch,
           "eval_loss_by_epoch": {str(round(r["epoch"])): r["eval_loss"] for r in evals},
           "final_token_accuracy": float(np.mean([r["mean_token_accuracy"] for r in train[-TAIL:]])) if "mean_token_accuracy" in train[-1] else None,
           "tokens": train[-1].get("num_tokens"),
           "curve": [[round(r["epoch"], 4), round(v, 4)] for r, v in zip(train, rolling(loss))]}
    if kind == "dpo":
        out["final_reward_accuracy"] = float(np.mean([r["rewards/accuracies"] for r in train[-TAIL:]]))
        out["final_reward_margin"] = float(np.mean([r["rewards/margins"] for r in train[-TAIL:]]))
    return out


def params(d: pathlib.Path | None = None) -> dict:
    return {"files": {run: file_sha(path_of(run, d)) for run in RUNS if path_of(run, d).exists()}, "smooth": SMOOTH, "tail": TAIL}


def run(files=None, smooth: int = SMOOTH, tail: int = TAIL) -> dict:
    out = {}
    for name in files:
        kind, data, ckpt = RUNS[name]
        state = json.loads(path_of(name).read_text(encoding="utf-8"))
        out[name] = {"trained_on": data, "checkpoint": ckpt, **summarize(state, kind)}
    return {"runs": out, "note": "S is B's SFT step; A is the untrained base, so it has no run. Losses of SFT and DPO runs are different "
                                 "quantities and are not comparable with each other; S against S2 trained on different data, so a lower loss "
                                 "is not a funnier writer."}


def stored() -> dict | None:
    p = cache.METRICS / f"{NAME}.json"
    return json.loads(p.read_text(encoding="utf-8"))["results"] if p.exists() else None


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args(argv)
    p = params()
    if not p["files"]:
        raise SystemExit(f"no trainer_state_<run>.json under {RUNS_DIR}")
    res = cache.run_or_load(NAME, run, rerun=True, **p) if a.record else run(**p)
    for name, r in res["runs"].items():
        ev = ", ".join(f"e{k} {v:.3f}" for k, v in r["eval_loss_by_epoch"].items()) or "none"
        print(f"{name:7} {r['kind']} {r['steps']} steps, {r['epochs']} epochs: loss {r['first_loss']:.3f} -> {r['final_loss']:.3f} "
              f"(mean {r['mean_loss']:.3f}); eval {ev}" + (f"; reward accuracy {r['final_reward_accuracy']:.2f}, margin {r['final_reward_margin']:.2f}" if r['kind'] == 'dpo' else ""))


if __name__ == "__main__":
    main()
