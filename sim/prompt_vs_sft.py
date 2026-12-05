"""Exp 48 (D-135): is it the prompt or SFT that makes qwen3's bits connected?

Two writers (base qwen3:4b-instruct and humor-qwen3-S2) times two prompts (gen-v4, which asks for an opener, tags and a callback,
and gen-v5, the live one, which also says "one bit, not a list of jokes; each line builds on the one before"). Judge v2 cannot score
this: Exp 46 found it says "connected" to every qwen3 thread. So the user labels blind, with Exp 30's question.

Usage (laptop; Ollama serving ONE writer at a time; `--env-file` from a worktree is the main checkout's backend/.env):
    python -m sim.prompt_vs_sft write --writer qwen3:4b-instruct --env-file backend/.env   # both prompts, 60 eval prompts each
    python -m sim.prompt_vs_sft write --writer humor-qwen3-S2 --env-file backend/.env
    python -m sim.prompt_vs_sft draw                 # freezes 20 prompts x 4 cells = 80 threads, verdict-blind
    python -m sim.prompt_vs_sft label                # your blind y/n, resumable, `q` stops
    python -m sim.prompt_vs_sft score --record       # -> reports/metrics/prompt_vs_sft.json

Bits go through the path the S2 bench uses (`dp.write_bit`: live request, material and tonight context, the live safety check),
with only the system prompt swapped. Prompts are S2's 60 eval prompts (30 topic, 30 headline), the requests a show sends.
Draw: a seeded order over the 60; the first 20 where all four cells have a clean thread are kept (10 per half), and from each
cell's bit one clean thread at a seeded position (Exp 46's rule). The 80 threads are shuffled together; the label screen shows
the five lines only, in plain punctuation, never the writer or the prompt.
"""
import argparse
import hashlib
import json
import os
import pathlib
import random
import re
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from app import generate  # noqa: E402
from sim import cache  # noqa: E402
from sim import dpo_pairs as dp  # noqa: E402
from sim import dpo_train as dt  # noqa: E402
from sim import judge_calibration as jc  # noqa: E402
from sim import s2_data as s2  # noqa: E402
from sim import s2_eval as se  # noqa: E402
from sim import thread_coherence as tc  # noqa: E402

NAME = "prompt_vs_sft"
WRITERS = {"base": "qwen3:4b-instruct", "S2": "humor-qwen3-S2"}
PROMPT_IDS = ("gen-v4", "gen-v5")
CELLS = tuple((w, p) for w in WRITERS for p in PROMPT_IDS)
N_PROMPTS = 30  # labelled prompts, 15 per half; 4 threads each (power: D-135)
HALVES = ("topic", "headline")
SEED = "exp48"
N_BOOT = 10_000
BOOT_SEED = 48
QUESTION = "One bit, or separate jokes? [y = one bit / n = separate jokes / q = save and quit] "  # Exp 30's wording
# Every comparison the record reports, as (name, (writer, prompt) minus (writer, prompt)). The first two decide; see D-135.
CONTRASTS = {
    "prompt_on_base": (("base", "gen-v5"), ("base", "gen-v4")),
    "sft_on_v4": (("S2", "gen-v4"), ("base", "gen-v4")),
    "prompt_on_S2": (("S2", "gen-v5"), ("S2", "gen-v4")),
    "sft_on_v5": (("S2", "gen-v5"), ("base", "gen-v5")),
}
SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]")


# --- where things live ----------------------------------------------------------------------------------------------------

def state_dir(root: pathlib.Path | None = None) -> pathlib.Path:
    return (root or s2.DATA) / "prompt_vs_sft"


def cell_key(writer: str, prompt_id: str) -> str:
    return f"{writer}/{prompt_id}"


def bit_path(root: pathlib.Path, writer: str, prompt_id: str, pid: str) -> pathlib.Path:
    return state_dir(root) / SAFE_NAME.sub("-", WRITERS[writer]) / prompt_id / f"{pid}.json"


def sample_path(root=None) -> pathlib.Path:
    return state_dir(root) / "sample.json"


def labels_path(root=None) -> pathlib.Path:
    return state_dir(root) / "labels.json"


def label_of(model: str) -> str:
    for k, w in WRITERS.items():
        if w == model:
            return k
    raise SystemExit(f"--writer must be one of {sorted(WRITERS.values())}")


def bit_of(root: pathlib.Path, writer: str, prompt_id: str, p: dict) -> dict | None:
    rec = dp._read(bit_path(root, writer, prompt_id, p["id"]))
    ok = dp.done(rec) and dp.same_prompt(rec, p, WRITERS[writer]) and rec.get("generator_id", "").startswith(prompt_id)
    return rec if ok else None


def clean(rec: dict | None) -> list[int]:
    return [k for k, t in enumerate(rec["threads"]) if t.get("safe") and not dt.garbled(t)] if rec else []


# --- write ---------------------------------------------------------------------------------------------------------------

def write(client, live_safety, prompts: list[dict], days: dict[str, dict], root: pathlib.Path, out=print) -> int:
    """Both prompts for one writer, the prompt order alternating by prompt so a slow stretch of the machine does not fall on one."""
    writer, wrote, empty = label_of(client.model), 0, 0
    for i, p in enumerate(prompts):
        for prompt_id in (PROMPT_IDS if i % 2 == 0 else PROMPT_IDS[::-1]):
            if bit_of(root, writer, prompt_id, p) is not None:
                continue
            dp.set_allow(live_safety, p, days)
            rec = dp.write_bit(client, live_safety, p, days, prompt_id)
            dp._write(bit_path(root, writer, prompt_id, p["id"]), rec)
            wrote += 1
            out(f"[{i + 1}/{len(prompts)}] {p['id']} {prompt_id} {p['half']}: {len(rec['threads'])} threads, {len(clean(rec))} clean, {rec['wall_s']:.1f} s")
            empty = 0 if rec["threads"] else empty + 1
            if empty >= dp.MAX_EMPTY_IN_A_ROW:
                raise SystemExit(f"{empty} bits in a row came back with no thread: is Ollama up? Finished bits are saved; rerun to resume")
    return wrote


# --- draw (verdict-blind; no label exists when it runs) -------------------------------------------------------------------

def draw(prompts: list[dict], root: pathlib.Path, n: int = N_PROMPTS, seed: str = SEED) -> dict:
    rng = random.Random(seed)
    order = sorted(prompts, key=lambda p: p["id"])
    rng.shuffle(order)
    per_half = n // len(HALVES)
    taken = {h: [] for h in HALVES}
    skipped = 0
    for p in order:
        if len(taken[p["half"]]) >= per_half:
            continue
        recs = {c: bit_of(root, *c, p) for c in CELLS}
        if any(r is None for r in recs.values()):
            raise SystemExit(f"{p['id']} is not written in every cell: run `write` for both writers first")
        if any(not clean(r) for r in recs.values()):
            skipped += 1
            continue
        taken[p["half"]].append((p, recs))
    if sum(len(v) for v in taken.values()) < n:
        raise SystemExit(f"only {sum(len(v) for v in taken.values())} of {n} prompts have a clean thread in all four cells: write the rest first")
    items = []
    for half in HALVES:
        for p, recs in taken[half]:
            for (w, pr), rec in recs.items():
                k = random.Random(f"{seed}:{p['id']}:{w}:{pr}").choice(clean(rec))
                lines = list(rec["threads"][k]["lines"])
                items.append({"pid": p["id"], "half": half, "writer": w, "prompt_id": pr, "k": k, "lines": lines, "hash": tc.thread_hash(lines)})
    rng.shuffle(items)
    body = json.dumps([[i["pid"], i["writer"], i["prompt_id"], i["k"], i["hash"]] for i in items])
    return {"seed": seed, "n_prompts": n, "skipped_no_clean": skipped, "items": items, "digest": hashlib.sha256(body.encode()).hexdigest()[:8]}


def freeze(prompts: list[dict], root: pathlib.Path) -> dict:
    old, new = dp._read(sample_path(root)), draw(prompts, root)
    if old is not None:
        if old["digest"] != new["digest"]:
            raise SystemExit(f"a different sample {old['digest']} is frozen; the draw now gives {new['digest']}: nothing was changed")
        return old
    dp._write(sample_path(root), new)
    return new


# --- label ---------------------------------------------------------------------------------------------------------------

def read_labels(root=None) -> dict:
    return dp._read(labels_path(root)) or {"answers": {}}


def label(sample: dict, root: pathlib.Path, read=input, out=print) -> int:
    """Blind y/n per item, saved after every answer. Keyed by position, not hash: two cells could write the same thread."""
    state = read_labels(root)
    if state.get("sample_digest") not in (None, sample["digest"]):
        raise SystemExit("these labels belong to another sample: nothing was changed")
    state["sample_digest"] = sample["digest"]
    n = len(sample["items"])
    for j, i in enumerate(sample["items"]):
        key = str(j)
        if key in state["answers"]:
            continue
        out(f"\nThread {j + 1} of {n}\n" + dp.lines_text(i["lines"]))  # plain punctuation: curly quotes could give a writer away (D-106)
        while True:
            a = read(QUESTION).strip().lower()
            if a in ("y", "n", "q"):
                break
        if a == "q":
            break
        state["answers"][key] = a
        dp._write(labels_path(root), state)
    return sum(str(j) in state["answers"] for j in range(n))


# --- score ---------------------------------------------------------------------------------------------------------------

def table_of(sample: dict, answers: dict) -> tuple[list[str], dict[tuple, np.ndarray]]:
    """Per cell, a 0/1 array over the prompts in a fixed order (1 = one bit)."""
    pids = sorted({i["pid"] for i in sample["items"]})
    got = {(i["writer"], i["prompt_id"], i["pid"]): answers[str(j)] == "y" for j, i in enumerate(sample["items"])}
    return pids, {c: np.array([got[(*c, p)] for p in pids], dtype=float) for c in CELLS}


def paired(a: np.ndarray, b: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Mean of a - b over prompts with a 95% percentile bootstrap interval (prompts resampled, same draws for every contrast)."""
    d = a - b
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff": float(d.mean()), "ci95": [float(lo), float(hi)], "above_zero": bool(lo > 0), "below_zero": bool(hi < 0),
            "discordant": int((d != 0).sum())}


def power(p_low: float, p_high: float, n: int = N_PROMPTS, sims: int = 2000, n_boot: int = 2000, seed: int = BOOT_SEED) -> float:
    """Chance the paired interval's lower bound clears 0 when two cells are truly p_low and p_high, labels independent per prompt
    (judgment call: a prompt that is hard for one cell is likely hard for both, which would raise the power, so this is conservative)."""
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(sims):
        d = (rng.random(n) < p_high).astype(float) - (rng.random(n) < p_low).astype(float)
        means = d[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
        hits += np.percentile(means, 2.5) > 0
    return hits / sims


def side_numbers(prompts: list[dict], root: pathlib.Path) -> dict:
    """Code-only, over every written bit: safety pass rate and clean threads per bit. No label needed."""
    out = {}
    for c in CELLS:
        recs = [r for p in prompts if (r := bit_of(root, *c, p)) is not None]
        threads = sum(len(r["threads"]) for r in recs)
        out[cell_key(*c)] = {"bits": len(recs), "threads": threads, "safe_threads": sum(sum(bool(t.get("safe")) for t in r["threads"]) for r in recs),
                             "clean_threads": sum(len(clean(r)) for r in recs)}
    return out


def score(root: pathlib.Path | None = None, prompts: list[dict] | None = None) -> dict:
    root = root or s2.DATA
    sample = dp._read(sample_path(root))
    if sample is None:
        raise SystemExit("no sample: run `draw` first")
    answers = read_labels(root)["answers"]
    n = len(sample["items"])
    out = {"n_threads": n, "n_prompts": sample["n_prompts"], "labelled": sum(str(j) in answers for j in range(n)), "sample_digest": sample["digest"],
           "skipped_no_clean": sample["skipped_no_clean"], "writers": WRITERS, "prompt_ids": list(PROMPT_IDS)}
    if prompts is not None:
        out["side"] = side_numbers(prompts, root)
    if out["labelled"] < n:
        return {**out, "status": "pending"}
    pids, cells = table_of(sample, answers)
    out["cells"] = {cell_key(*c): {"one_bit": int(v.sum()), "n": len(v), "share": float(v.mean()), "ci95": jc.wilson(int(v.sum()), len(v))}
                    for c, v in cells.items()}
    out["by_half"] = {h: {cell_key(*c): int(sum(v[k] for k, p in enumerate(pids) if half_of(sample, p) == h)) for c, v in cells.items()} for h in HALVES}
    out["contrasts"] = {name: paired(cells[a], cells[b]) for name, (a, b) in CONTRASTS.items()}
    out["verdict"] = verdict(out["contrasts"], out["cells"])
    return {**out, "status": "done"}


def half_of(sample: dict, pid: str) -> str:
    return next(i["half"] for i in sample["items"] if i["pid"] == pid)


def verdict(con: dict, cells: dict) -> dict:
    """D-135's pre-registered reading, as a pure function of the two deciding contrasts."""
    p, s = con["prompt_on_base"], con["sft_on_v4"]
    prompt = "the prompt connects base qwen3's lines" if p["above_zero"] else (
        "gen-v5 makes base qwen3 less connected" if p["below_zero"] else "no prompt effect shown on base qwen3")
    sft = "S2 connects its lines without being asked" if s["above_zero"] else (
        "S2 is less connected than base under gen-v4" if s["below_zero"] else "no SFT effect shown under gen-v4")
    return {"prompt": prompt, "sft": sft}


def params(root: pathlib.Path | None = None) -> dict:
    root = root or s2.DATA
    sample = dp._read(sample_path(root)) or {}
    body = json.dumps(sorted(read_labels(root)["answers"].items()))
    return {"sample_digest": sample.get("digest", ""), "labels_digest": hashlib.sha256(body.encode()).hexdigest()[:8],
            "prompts_digest": hashlib.sha256(json.dumps([generate.PROMPTS[p] for p in PROMPT_IDS]).encode()).hexdigest()[:8]}


def run(sample_digest: str = "", labels_digest: str = "", prompts_digest: str = "") -> dict:
    return score(prompts=se.pool_eval(s2.DATA))


def stored() -> dict | None:
    path = cache.METRICS / f"{NAME}.json"
    return json.loads(path.read_text(encoding="utf-8"))["results"] if path.exists() else None


def pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def table(res: dict) -> str:
    if res.get("status") != "done":
        return f"**Pending:** {res.get('labelled', 0)} of {res.get('n_threads', 4 * N_PROMPTS)} labelled."
    rows = ["| Writer | gen-v4 one bit | gen-v5 one bit |", "|---|---|---|"]
    for w in WRITERS:
        cs = [res["cells"][cell_key(w, p)] for p in PROMPT_IDS]
        rows.append(f"| {w} | " + " | ".join(f"{c['one_bit']} of {c['n']} ({pct(c['share'])}, {pct(c['ci95'][0])} to {pct(c['ci95'][1])})" for c in cs) + " |")
    rows += ["", "| Contrast | Difference | 95% interval | Prompts that differ |", "|---|---|---|---|"]
    for name, c in res["contrasts"].items():
        rows.append(f"| {name} | {100 * c['diff']:+.0f} points | {100 * c['ci95'][0]:+.0f} to {100 * c['ci95'][1]:+.0f} | {c['discordant']} of {res['n_prompts']} |")
    rows += ["", f"**Prompt:** {res['verdict']['prompt']}. **SFT:** {res['verdict']['sft']}."]
    return "\n".join(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("write", "draw", "label", "score", "power"))
    ap.add_argument("--writer")
    ap.add_argument("--env-file")
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args(argv)
    if a.env_file:
        from dotenv import load_dotenv
        if not pathlib.Path(a.env_file).is_file():
            raise SystemExit(f"--env-file {a.env_file} not found; from a worktree use the main checkout's backend/.env")
        load_dotenv(a.env_file, override=True)
    os.environ.setdefault("JOKE_WRITER_PROVIDER", "ollama")
    root = s2.DATA
    if a.command == "power":
        for lo, hi in ((0.5, 0.85), (0.6, 0.85), (0.7, 0.9), (0.8, 0.95)):
            print(f"{pct(lo)} -> {pct(hi)}: lower bound above 0 in {pct(power(lo, hi))} of runs")
        return
    prompts = se.guard(root)
    if a.command == "write":
        if a.writer not in WRITERS.values():
            raise SystemExit(f"write --writer one of {sorted(WRITERS.values())}")
        pool = s2.with_hints(dp._read(dp.pool_path(root)), False)
        client = generate.writer_client(a.writer)
        if not getattr(client, "local", False):
            raise SystemExit("the writer is local: set JOKE_WRITER_PROVIDER=ollama")
        print(f"Writer {client.model}, both prompts, bits in {state_dir(root)}. One writer at a time (`ollama stop` the others). Ctrl-C is safe.", flush=True)
        generate.warm_up(generate.ThreadGenerator(client))
        live_safety = generate.LiveSafety(s2._safety_client())
        try:
            print(f"wrote {write(client, live_safety, prompts, {d['date']: d for d in pool['days']}, root)} new bits")
        except KeyboardInterrupt:
            raise SystemExit("stopped; finished bits are saved, rerun to resume")
    elif a.command == "draw":
        s = freeze(prompts, root)
        print(f"sample {s['digest']}: {len(s['items'])} threads from {s['n_prompts']} prompts ({s['skipped_no_clean']} skipped for a cell with no clean thread); next `label`")
    elif a.command == "label":
        s = dp._read(sample_path(root))
        if s is None:
            raise SystemExit("no sample: run `draw` first")
        print(f"{label(s, root)} of {len(s['items'])} answered")
    else:
        res = cache.run_or_load(NAME, run, rerun=True, **params(root)) if a.record else score(root, prompts)
        print(table(res))


if __name__ == "__main__":
    main()
