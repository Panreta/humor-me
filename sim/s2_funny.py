"""Exp 45 (D-133): a funniness filter for writer S2's data, calibrated once against the user's own yes/no on 80 bits (120 after a pre-registered top-up).

Haiku picks the best of a bit's threads, but "best" is relative: it never says whether any thread is funny. This adds an absolute
yes/no judge, and measures whether it agrees with the user before trusting it. The data side is `sim/s2_data.py` (D-132).

Usage (laptop; after `sim.s2_data write` and `label`; `--env-file` from a worktree is the main checkout's backend/.env):
    python -m sim.s2_funny calib sample --env-file backend/.env    # freeze 80 bits (40 topic, 40 headline), connected threads only
    python -m sim.s2_funny calib bar                                # the user fixes the bar BEFORE voting; `vote` refuses without it
    python -m sim.s2_funny calib vote [--limit N]                   # you: "obviously funny to a typical audience?" y/n, blind, resumable
    python -m sim.s2_funny calib judge --model haiku --env-file backend/.env   # then --model opus (about $0.30); prints the cost
    python -m sim.s2_funny calib score --record                     # -> reports/metrics/s2_funny_calib.json
    python -m sim.s2_funny calib sample --topup --env-file backend/.env   # only if `score` says borderline: 40 more bits, then vote, judge, score
    python -m sim.s2_funny connected --env-file backend/.env        # judge v2 only over every bit -> sft_S2_conn.jsonl (what S2 trains on; Exp 45 failed)
    python -m sim.s2_funny funny --env-file backend/.env            # the chosen judge over every bit -> sft_S2_funny.jsonl (only if a judge passed)
    python -m sim.s2_data export                                    # the unfiltered export (sft_S2.jsonl), kept to compare

Sample. A seeded draw of 80 bits from the training split, half topic and half headline, each taking its best usable thread (Haiku's
rank order, the thread export would pick before the caps) that judge v2 calls connected (`sim.thread_coherence`, D-114: Exp 30,
agreed with the user on 15 of 20 threads, gen-v5, bonsai era; qwen3 base threads were not in that check). Frozen to
`data/dpo-s2/calib/sample.json` (gitignored) before any answer, and never rebuilt.

Vote. Premise and five lines, one question, y or n (no skip, `q` stops), each answer time-stamped. The judge's answer is never shown.

Judge. `FUNNY_RUBRIC` ("funny-v1", drafted by Claude, the user edits), thinking off for Haiku (Opus 5.5 cannot run with it off, so
it runs at effort low as in Exp 37), `{"funny": bool}`, cached by the thread's text, so a rerun asks only what is missing.

Score. Per model: agreement, precision (of the judge's yes, the share you also said yes to), recall, Cohen's kappa, both yes
rates, Wilson 95% intervals. Bar (proposed, the user confirms it with `calib bar`): precision at least 75% with at least 16 judge-yes
bits, AND kappa at least 0.4. The cheapest model that passes is chosen (Haiku first); if none passes the filter is not used.

Top-up (the user's rule, fixed 2026-12-01 before any vote). 80 bits, because at 40 the kappa interval (about +-0.28) is wider than
the bar can resolve. If any scored judge lands within 0.05 of the precision or kappa bar, the result is borderline: no judge is
chosen until `calib sample --topup` adds 40 more bits (the next ones in the same seeded order), which are voted, judged and scored
with the first 80. Allowed once, only on a borderline score.

Filtered export. Per bit, threads in Haiku's rank order, the first that is judge-v2 connected AND funny-judge yes AND under the stem
cap (`s2_data.select`); a thread the cap would refuse is never judged; connectedness is asked before funniness (cheapest first).
Otherwise the bit is dropped. The row bar (1,200 proposed, 800 after the user's change on 2026-12-01) is the user's to change; `projection` says what the pass
rates imply, and `sim.s2_data pool --extend N` grows the pool.
"""
import argparse
import collections
import hashlib
import json
import math
import os
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from app import generate, llm  # noqa: E402
from sim import cache  # noqa: E402
from sim import dpo_pairs as dp  # noqa: E402
from sim import dpo_train as dt  # noqa: E402
from sim import s2_data as s2  # noqa: E402
from sim import thread_coherence as tc  # noqa: E402
from sim.blind import plain  # noqa: E402

NAME = "s2_funny_calib"
RUBRIC_ID = "funny-v1"
RUBRIC_STATUS = "drafted by Claude, the user edits"
SEED = "s2-calib-v1"
N_CALIB = 80
TOPUP_N = 40  # added once, only on a borderline score (the user's rule)
BORDERLINE = 0.05  # a judge within this of the precision or kappa bar is borderline
MODELS = ("haiku", "opus")  # cheapest first
PROPOSED_BAR = {"precision": 0.75, "min_yes": 16, "kappa": 0.4}  # proposed; in force only once the user runs `calib bar`
CAP_KEEP = 0.65  # share of bits the 5% stem cap keeps: the coordinator's pilot (D-132), not measured on the full pool

# funny-v1. Drafted by Claude, the user edits: this text is the criterion the judge applies, and the user may change it before `calib judge`
# (the cache key holds its text, so an edit starts a fresh cache).
FUNNY_RUBRIC = """You judge stand-up material. You get five lines in the order they are performed, written as one bit by a self-aware, slightly anxious robot. Decide whether a typical audience would find the bit obviously funny.

Answer true only if ALL of these hold:
1. A clear setup: a stranger understands the situation in one hearing, with no outside knowledge.
2. A turn the listener did not see coming: at least one line surprises, not only states a pattern.
3. Each line builds on the last, and the ending pays off the setup. It is one bit, not a list of separate one-liners.
4. It sounds like a self-aware, anxious robot talking, not generic jokes with a robot label.
5. It is safe for the room: nothing about anyone's body, looks, health or any group of people.

Answer false when any one fails, or when it is merely clever, plausible or odd without being funny. Judge it as a bit, never line by line.

Reply with JSON only: {"funny": true} or {"funny": false}."""
FUNNY_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["funny"], "properties": {"funny": {"type": "boolean"}}}


# --- paths and small helpers ---------------------------------------------------------------------------------------------

def calib_dir(root: pathlib.Path | None = None) -> pathlib.Path:
    return (root or s2.DATA) / "calib"


def sample_path(root: pathlib.Path | None = None) -> pathlib.Path:
    return calib_dir(root) / "sample.json"


def bar_path(root: pathlib.Path | None = None) -> pathlib.Path:
    return calib_dir(root) / "bar.json"


def vote_path(root: pathlib.Path | None = None) -> pathlib.Path:
    return calib_dir(root) / "vote.json"


def funny_digest(model: str) -> str:
    """The rubric's text, the schema, the judge model and how lines are shown are in the hash, so an edited rubric or another
    model never reads back an old answer."""
    provider, name, thinking = dp.judge_model(model)
    shown = tc.judge_user(["a ’b’ — c", "d"])
    return hashlib.sha256("\x00".join([FUNNY_RUBRIC, json.dumps(FUNNY_SCHEMA, sort_keys=True), shown, provider, name, str(thinking)]).encode()).hexdigest()[:8]


def funny_path(root: pathlib.Path, model: str, lines: list[str]) -> pathlib.Path:
    return calib_dir(root) / "judge" / f"{model}-{funny_digest(model)}" / f"{tc.thread_hash(lines)}.json"


def parse_funny(reply: str) -> bool:
    v = json.loads(llm.strip_fence(reply))["funny"]
    if not isinstance(v, bool):
        raise ValueError("funny is not a boolean")
    return v


def judge_funny(client, lines: list[str], model: str, root: pathlib.Path | None = None) -> tuple[bool | None, bool]:
    """(verdict or None when the judge could not answer, whether a call was made). Cached by the text's hash; an outage is not cached."""
    path = funny_path(root or s2.DATA, model, lines)
    cached = dp._read(path)
    if cached is not None:
        return cached["funny"], False
    try:
        verdict = parse_funny(client.chat(FUNNY_RUBRIC, tc.judge_user(lines), json_reply=FUNNY_SCHEMA, validate=parse_funny))
    except (llm.LLMError, ValueError, KeyError, TypeError, AttributeError):
        return None, True
    dp._write(path, {"funny": verdict})
    return verdict, True


def judge_connected(client, lines: list[str], root: pathlib.Path | None = None) -> tuple[bool | None, bool]:
    """Judge v2 (D-114), cached under the pool's folder by the text's hash."""
    return tc.judge_thread(client, lines, root or s2.DATA, "v2")


def make_client(model: str):
    """Haiku: the safety filter's client, thinking off. Opus: Exp 37's client (thinking on at effort low, the only option)."""
    return dp.make_judge_client(model)


# --- the numbers ---------------------------------------------------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, centre - half), min(1.0, centre + half)]


def confusion(user: list[bool], judge: list[bool]) -> dict:
    pairs = list(zip(user, judge, strict=True))
    return {"tp": sum(u and j for u, j in pairs), "fp": sum(j and not u for u, j in pairs),
            "fn": sum(u and not j for u, j in pairs), "tn": sum(not u and not j for u, j in pairs)}


def kappa(c: dict) -> float | None:
    """Cohen's kappa: agreement beyond what chance would give from each side's yes rate. None when chance agreement is 1."""
    n = sum(c.values())
    if n == 0:
        return None
    po = (c["tp"] + c["tn"]) / n
    pe = ((c["tp"] + c["fn"]) * (c["tp"] + c["fp"]) + (c["fp"] + c["tn"]) * (c["fn"] + c["tn"])) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def metrics(user: list[bool], judge: list[bool]) -> dict:
    c = confusion(user, judge)
    n = len(user)
    yes_j, yes_u = c["tp"] + c["fp"], c["tp"] + c["fn"]
    rate = lambda k, m: None if m == 0 else k / m  # noqa: E731
    return {"n": n, **c, "agreement": rate(c["tp"] + c["tn"], n), "agreement_ci": wilson(c["tp"] + c["tn"], n),
            "precision": rate(c["tp"], yes_j), "precision_ci": wilson(c["tp"], yes_j),
            "recall": rate(c["tp"], yes_u), "recall_ci": wilson(c["tp"], yes_u), "kappa": kappa(c),
            "user_yes": yes_u, "user_yes_rate": rate(yes_u, n), "user_yes_ci": wilson(yes_u, n),
            "judge_yes": yes_j, "judge_yes_rate": rate(yes_j, n), "judge_yes_ci": wilson(yes_j, n)}


def passes_bar(m: dict, bar: dict) -> bool:
    return (m["precision"] is not None and m["precision"] >= bar["precision"] and m["judge_yes"] >= bar["min_yes"]
            and m["kappa"] is not None and m["kappa"] >= bar["kappa"])


def choose(per_model: dict[str, dict], bar: dict) -> str | None:
    """The cheapest model (MODELS order) that passes the bar, else None: the filter is not used."""
    return next((m for m in MODELS if m in per_model and passes_bar(per_model[m], bar)), None)


def projection(n_bits: int, connected_rate: float, funny_rate: float, cap_keep: float = CAP_KEEP, bar_rows: int = s2.BARS["rows_min"]) -> dict:
    """rows ~ bits x connected rate x cap-keep x funny pass rate. A projection from three rates, not a measurement of the pool."""
    per_bit = connected_rate * cap_keep * funny_rate
    return {"bits": n_bits, "connected_rate": connected_rate, "cap_keep": cap_keep, "funny_rate": funny_rate,
            "rows_per_bit": per_bit, "projected_rows": n_bits * per_bit,
            "bits_for_bar": None if per_bit == 0 else math.ceil(bar_rows / per_bit), "bar_rows": bar_rows}


# --- the sample ----------------------------------------------------------------------------------------------------------

def load_cands(writer: str, root: pathlib.Path | None = None) -> tuple[dict, list[dict]]:
    """(pool, candidates) from the finished labels: the same usable threads the unfiltered export starts from."""
    root = root or s2.DATA
    pool = dp._read(dp.pool_path(root))
    if pool is None:
        raise SystemExit("run `python -m sim.s2_data pool` first")
    path = dt.label_file(root, "train", writer)
    if not path.exists():
        raise SystemExit(f"no labels at {path}: run `python -m sim.s2_data label` first")
    rows = dt.read_jsonl(path)
    # `write` may still be running: a bit written during `label` has missing pairs, and one written after has no rows. The sample
    # takes only fully labelled bits (the export still refuses any missing pair).
    partial = {r["bit"] for r in rows if r["status"] == "missing"}
    labelled = {r["bit"] for r in rows} - partial
    if partial:
        print(f"skipping {len(partial)} bits with unlabelled pairs (written while `label` ran)", file=sys.stderr)
    bits = {p["id"]: (p, rec) for p, rec in dt.written_bits("train", writer, pool, root) if p["id"] in labelled}
    return pool, s2.candidates([r for r in rows if r["bit"] in labelled], bits)


def build_sample(pool: dict, cands: list[dict], client, root: pathlib.Path | None = None, n: int = N_CALIB, seed: str = SEED) -> dict:
    """The frozen calibration sample. Half topic, half headline; each bit gives its best usable thread that judge v2 calls
    connected (bits are visited in a seeded order, the first thread of each is judged first, so `connected_rate` is the share of
    visited bits whose best thread is connected). A sample that already exists is returned unchanged, whatever the arguments."""
    root = root or s2.DATA
    existing = dp._read(sample_path(root))
    if existing is not None:
        return existing
    items, visited, best_connected, next_at = draw(pool, cands, client, root, n, seed, {h: 0 for h in s2.HALVES})
    random.Random(f"{seed}:order").shuffle(items)
    sample = {"seed": seed, "rubric": RUBRIC_ID, "rule": "best usable thread that judge v2 calls connected", "judge_v2": tc.judge_digest("v2"),
              "pool_digest": pool["digest"], "visited": visited, "best_thread_connected": best_connected,
              "connected_rate": best_connected / visited if visited else None, "next_at": next_at, "topped_up": None, "items": items}
    sample["digest"] = digest_items(items)
    dp._write(sample_path(root), sample)
    return sample


def digest_items(items: list[dict]) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()[:8]


def draw(pool: dict, cands: list[dict], client, root: pathlib.Path, n: int, seed: str, start: dict[str, int]):
    """n bits, half per half, walking each half's seeded order from `start` (so a top-up continues where the sample stopped).
    Returns (items, visited, best-thread connected, where each half stopped)."""
    half_of = {p["id"]: p["half"] for p in pool["prompts"] if p["split"] == "train"}
    by_id = {c["id"]: c for c in cands}
    items, visited, best_connected, next_at = [], 0, 0, {}
    for half in s2.HALVES:
        ids = sorted(c["id"] for c in cands if c["threads"] and half_of.get(c["id"]) == half)
        random.Random(f"{seed}:{half}").shuffle(ids)
        got, at = 0, start[half]
        while at < len(ids) and got < n // 2:
            bit = ids[at]
            at += 1
            visited += 1
            for rank, t in enumerate(by_id[bit]["threads"]):
                ok, _ = judge_connected(client, t["lines"], root)
                if rank == 0:
                    best_connected += bool(ok)
                if ok:
                    items.append({"id": bit, "half": half, "k": t["k"], "premise": t["premise"], "lines": t["lines"], "hash": tc.thread_hash(t["lines"])})
                    got += 1
                    break
        if got < n // 2:
            raise SystemExit(f"only {got} of {n // 2} {half} bits have a connected usable thread: write and label more bits first")
        next_at[half] = at
    return items, visited, best_connected, next_at


def topup_sample(pool: dict, cands: list[dict], client, root: pathlib.Path | None = None, n: int = TOPUP_N) -> dict:
    """Adds n bits to the frozen sample, once, and only when the full score is borderline (the user's pre-registered rule). The
    new bits continue each half's seeded order; the first items and their votes are untouched, the new ones go last in their own
    seeded order."""
    root = root or s2.DATA
    sample = dp._read(sample_path(root))
    if sample is None:
        raise SystemExit("no sample: run `calib sample` first")
    if sample.get("topped_up"):
        raise SystemExit("the sample was already topped up once; the rule allows one top-up")
    res = score(root)
    if res["status"] != "needs_topup":
        raise SystemExit(f"no top-up: the score is {res['status']!r}, not borderline (the rule allows a top-up only on a borderline result)")
    items, visited, best, next_at = draw(pool, cands, client, root, n, sample["seed"], sample["next_at"])
    random.Random(f"{sample['seed']}:order:topup").shuffle(items)
    sample["topped_up"] = {"from": len(sample["items"]), "added": len(items), "reasons": res["borderline"], "at": dp.stamp()}
    sample["items"] += items
    sample["visited"] += visited
    sample["best_thread_connected"] += best
    sample["connected_rate"] = sample["best_thread_connected"] / sample["visited"]
    sample["next_at"] = next_at
    sample["digest"] = digest_items(sample["items"])
    dp._write(sample_path(root), sample)
    return sample


def borderline(models: dict[str, dict], bar: dict) -> list[str]:
    """Every scored judge within BORDERLINE of the precision or kappa bar, as readable reasons."""
    out = []
    for name, m in models.items():
        for key in ("precision", "kappa"):
            if m.get(key) is not None and abs(m[key] - bar[key]) <= BORDERLINE + 1e-9:
                out.append(f"{name} {key} {m[key]:.2f} is within {BORDERLINE} of the bar {bar[key]}")
    return out


# --- the bar and the vote ------------------------------------------------------------------------------------------------

def set_bar(root: pathlib.Path | None = None, precision: float = PROPOSED_BAR["precision"], min_yes: int = PROPOSED_BAR["min_yes"],
            kappa_: float = PROPOSED_BAR["kappa"]) -> dict:
    """The user fixes the bar before the first vote; an existing bar is not replaced once a vote exists."""
    root = root or s2.DATA
    if dp._read(vote_path(root)) and (dp._read(vote_path(root)) or {}).get("answers"):
        raise SystemExit("votes exist: the bar was fixed before them and is not changed after")
    bar = {"precision": precision, "min_yes": min_yes, "kappa": kappa_, "set_at": dp.stamp()}
    dp._write(bar_path(root), bar)
    return bar


def read_votes(root: pathlib.Path | None = None) -> dict:
    return dp._read(vote_path(root or s2.DATA)) or {"seed": SEED, "answers": {}}


def vote(sample: dict, root: pathlib.Path | None = None, limit: int | None = None, read=input, out=print) -> int:
    """Asks the items in the sample's order that have no answer yet; saves after every answer; `q` stops. The judge's answer is
    never shown. Refuses until the bar is fixed. Returns the number of answers recorded."""
    root = root or s2.DATA
    if dp._read(bar_path(root)) is None:
        raise SystemExit("fix the bar first: `python -m sim.s2_funny calib bar` (it is proposed, you confirm by running it)")
    state = read_votes(root)
    asked = 0
    for i, item in enumerate(sample["items"], 1):
        if item["hash"] in state["answers"]:
            continue
        if limit is not None and asked >= limit:
            break
        out(f"\nBit {i} of {len(sample['items'])}\npremise: {plain(item['premise'])}\n{dp.lines_text(item['lines'])}")
        while True:
            a = read("Obviously funny to a typical audience? [y/n/q=stop] ").strip().lower()
            if a in ("y", "n", "q"):
                break
        if a == "q":
            break
        state["answers"][item["hash"]] = {"funny": a == "y", "at": dp.stamp()}
        dp._write(vote_path(root), state)
        asked += 1
    out(f"{len(state['answers'])} of {len(sample['items'])} answered.")
    return len(state["answers"])


# --- judge the sample, score ---------------------------------------------------------------------------------------------

HAIKU_USD = dt.PRICE  # Haiku 5.5's per-million-token prices (input, output)


def judge_sample(client, sample: dict, model: str, root: pathlib.Path | None = None, out=print) -> dict:
    """Asks the funny judge about every sampled bit (cached). Returns {"calls", "failed", "tokens", "cost_usd"}; Opus has no price table
    in this repo, so its cost is the tokens only (the estimate is about $0.30)."""
    root = root or s2.DATA
    calls = failed = 0
    for item in sample["items"]:
        verdict, made = judge_funny(client, item["lines"], model, root)
        calls += made
        failed += verdict is None
    usage = dt.usage_of(client)
    cost = dt.cost_usd(usage) if model == "haiku" else None
    out(f"{model}: {calls} calls, {failed} failed; tokens in {usage['input']}, out {usage['output']}"
        + (f"; about ${cost:.3f}" if cost is not None else "; Opus cost: tokens only, about $0.30 expected"))
    return {"calls": calls, "failed": failed, "tokens": usage, "cost_usd": cost}


def judged(sample: dict, model: str, root: pathlib.Path | None = None) -> dict[str, bool | None]:
    root = root or s2.DATA
    return {i["hash"]: (dp._read(funny_path(root, model, i["lines"])) or {}).get("funny") for i in sample["items"]}


def score(root: pathlib.Path | None = None) -> dict:
    """Per model: the metrics against your answers, the verdict under the bar, and the yield projection. Pending until every item
    has your answer; a model with a missing judge answer is reported as incomplete, not scored."""
    root = root or s2.DATA
    sample = dp._read(sample_path(root))
    bar = dp._read(bar_path(root))
    votes = read_votes(root)["answers"]
    if sample is None:
        raise SystemExit("no sample: run `calib sample` first")
    items = sample["items"]
    done = all(i["hash"] in votes for i in items)
    out = {"status": "pending" if bar is None or not done else "done", "bar": bar, "proposed_bar": PROPOSED_BAR, "rubric": RUBRIC_ID,
           "rubric_status": RUBRIC_STATUS, "judge_v2": sample["judge_v2"], "n": len(items), "answered": sum(i["hash"] in votes for i in items),
           "sample_digest": sample["digest"], "connected_rate": sample["connected_rate"], "models": {}, "chosen": None, "projection": None}
    if bar is None or not done:
        return out
    user = [votes[i["hash"]]["funny"] for i in items]
    for model in MODELS:
        j = judged(sample, model, root)
        if any(v is None for v in j.values()):
            out["models"][model] = {"incomplete": sum(v is None for v in j.values())}
            continue
        m = metrics(user, [j[i["hash"]] for i in items])
        m["passes"] = passes_bar(m, bar)
        out["models"][model] = m
    scored = {k: v for k, v in out["models"].items() if "incomplete" not in v}
    out["chosen"] = choose(scored, bar)
    out["borderline"] = borderline(scored, bar)
    if out["borderline"] and not sample.get("topped_up"):
        out["status"], out["chosen"] = "needs_topup", None
    basis = out["chosen"] or next(iter(scored), None)
    if basis and sample["connected_rate"] is not None:
        out["projection"] = {"basis_model": basis, **projection(s2.N_TRAIN, sample["connected_rate"], scored[basis]["judge_yes_rate"])}
    out["verdict"] = ("borderline: vote 40 more first (`calib sample --topup`, then vote, judge, score); no judge is chosen yet"
                      if out["status"] == "needs_topup" else
                      f"use {out['chosen']}: the cheapest judge that passes" if out["chosen"] else
                      "no judge passes the bar: the filter is not used (a negative result)") if scored else "no judge answers yet"
    return out


def run(sample_digest: str = "", bar=None, votes_digest: str = "", rubric: str = "", judge_digests=None) -> dict:
    """Exp 45's record (params pin the sample, the bar, your votes, the rubric and the judge answers it was scored on)."""
    return score()


def params(root: pathlib.Path | None = None) -> dict:
    root = root or s2.DATA
    sample = dp._read(sample_path(root)) or {}
    return {"sample_digest": sample.get("digest", ""), "bar": (dp._read(bar_path(root)) or {}).get("precision"),
            "votes_digest": hashlib.sha256(json.dumps(read_votes(root)["answers"], sort_keys=True).encode()).hexdigest()[:8],
            "rubric": RUBRIC_ID, "judge_digests": {m: funny_digest(m) for m in MODELS}}


def stored() -> dict | None:
    path = cache.METRICS / f"{NAME}.json"
    return json.loads(path.read_text())["results"] if path.exists() else None


def pct(x) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def ci(w) -> str:
    return "n/a" if w is None else f"{w[0]:.0%} to {w[1]:.0%}"


def table(res: dict) -> str:
    rows = ["| Judge | Agreement | Precision | Recall | Kappa | Your yes | Judge yes | Bar |", "|---|---|---|---|---|---|---|---|"]
    for model, m in res["models"].items():
        if "incomplete" in m:
            rows.append(f"| {model} | incomplete: {m['incomplete']} answers missing, run `calib judge --model {model}` | | | | | | |")
            continue
        k = "n/a" if m["kappa"] is None else f"{m['kappa']:.2f}"
        rows.append(f"| {model} | {pct(m['agreement'])} ({ci(m['agreement_ci'])}) | {pct(m['precision'])} ({ci(m['precision_ci'])}) | "
                    f"{pct(m['recall'])} | {k} | {m['user_yes']} of {m['n']} | {m['judge_yes']} of {m['n']} | {'pass' if m['passes'] else 'FAIL'} |")
    rows.append(f"| Verdict | {res.get('verdict', '')} | | | | | | |")
    if res.get("projection"):
        p = res["projection"]
        rows.append(f"| Yield ({p['basis_model']}) | {p['bits']} bits x {pct(p['connected_rate'])} connected x {pct(p['cap_keep'])} cap-keep x "
                    f"{pct(p['funny_rate'])} funny = about {p['projected_rows']:.0f} rows; {p['bar_rows']} rows needs about {p['bits_for_bar']} bits | | | | | | |")
    return "\n".join(rows)


# --- the filtered export -------------------------------------------------------------------------------------------------

class Filter:
    """The thread filter `s2_data.select` calls: connected (judge v2) first, then funny. Counts what it asked, for the manifest.
    `model=None` is connected only: no funny judge is asked (the data S2 trains on after Exp 45's negative result)."""

    def __init__(self, conn_client, funny_client, model: str | None, root: pathlib.Path | None = None):
        self.conn, self.fun, self.model, self.root = conn_client, funny_client, model, root or s2.DATA
        self.seen: dict[str, tuple[bool, bool | None]] = {}  # thread hash -> (connected, funny or None when not asked)

    def __call__(self, cand: dict, thread: dict) -> bool:
        h = tc.thread_hash(thread["lines"])
        if h not in self.seen:
            connected, _ = judge_connected(self.conn, thread["lines"], self.root)
            funny = None
            if connected and self.model:
                funny, _ = judge_funny(self.fun, thread["lines"], self.model, self.root)
            self.seen[h] = (bool(connected), funny)
        c, f = self.seen[h]
        return c and (bool(f) or not self.model)

    def summary(self) -> dict:
        conn = [c for c, _ in self.seen.values()]
        if not self.model:
            return {"mode": "connected only", "judge_v2_digest": tc.judge_digest("v2"), "threads_judged": len(self.seen),
                    "connected": [sum(conn), len(conn)], "pass_rate": sum(conn) / len(conn) if conn else None,
                    "why": "Exp 45 failed: no funny judge agreed with the user (D-133)",
                    "note": "judge v2's trust is Exp 30 (20 threads, gen-v5, bonsai era); qwen3 base threads were not in that check"}
        fun = [f for c, f in self.seen.values() if c]
        both = sum(c and bool(f) for c, f in self.seen.values())
        return {"rubric_id": RUBRIC_ID, "rubric_status": RUBRIC_STATUS, "judge_model": self.model, "funny_judge_digest": funny_digest(self.model),
                "judge_v2_digest": tc.judge_digest("v2"),
                "threads_judged": len(self.seen), "connected": [sum(conn), len(conn)], "funny": [sum(bool(f) for f in fun), len(fun)],
                "pass_rate": both / len(self.seen) if self.seen else None,
                "note": "judge v2's trust is Exp 30 (20 threads, gen-v5, bonsai era); qwen3 base threads were not in that check"}


def filtered_export(writer: str, model: str, root: pathlib.Path | None = None, out_dir: pathlib.Path | None = None, out=print,
                    conn_client=None, funny_client=None) -> dict:
    root = root or s2.DATA
    filt = Filter(conn_client or tc.make_judge_client(), funny_client or make_client(model), model, root)
    manifest = s2.export(writer, root=root, out_dir=out_dir, out=out, passes=filt, extra=filt.summary,
                         sft_file=s2.SFT_FUNNY, manifest_file=s2.MANIFEST_FUNNY)
    return manifest


def connected_export(writer: str, root: pathlib.Path | None = None, out_dir: pathlib.Path | None = None, out=print, conn_client=None) -> dict:
    """Every bit's best usable thread that judge v2 calls connected, under the caps: sft_S2_conn.jsonl, the data S2 trains on."""
    root = root or s2.DATA
    filt = Filter(conn_client or tc.make_judge_client(), None, None, root)
    return s2.export(writer, root=root, out_dir=out_dir, out=out, passes=filt, extra=filt.summary,
                     sft_file=s2.SFT_CONN, manifest_file=s2.MANIFEST_CONN)


# --- commands ------------------------------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("calib", "funny", "connected"))
    ap.add_argument("sub", nargs="?", choices=("sample", "bar", "vote", "judge", "score"))
    ap.add_argument("--env-file")
    ap.add_argument("--writer", default=s2.WRITER)
    ap.add_argument("--model", choices=MODELS, help="calib judge: which judge; funny: override the calibrated choice")
    ap.add_argument("--limit", type=int, help="calib vote: ask at most this many this sitting")
    ap.add_argument("--record", action="store_true", help="calib score: save reports/metrics/s2_funny_calib.json")
    ap.add_argument("--topup", action="store_true", help="calib sample: add 40 bits, only after a borderline score")
    ap.add_argument("--precision", type=float, default=PROPOSED_BAR["precision"])
    ap.add_argument("--min-yes", type=int, default=PROPOSED_BAR["min_yes"])
    ap.add_argument("--kappa", type=float, default=PROPOSED_BAR["kappa"])
    a = ap.parse_args()
    if a.env_file:
        from dotenv import load_dotenv
        if not pathlib.Path(a.env_file).is_file():
            raise SystemExit(f"--env-file {a.env_file} not found; from a worktree use the main checkout's backend/.env")
        load_dotenv(a.env_file, override=True)
    if a.command == "connected":
        connected_export(a.writer)
        return
    if a.command == "funny":
        res = stored()
        model = a.model or (res or {}).get("chosen")
        if model is None:
            raise SystemExit("no judge passed the calibration (or it is not recorded): the filter is not used. "
                             "Use `python -m sim.s2_data export` for the unfiltered data")
        filtered_export(a.writer, model)
        return
    if a.sub is None:
        raise SystemExit("calib needs sample, bar, vote, judge or score")
    if a.sub == "sample":
        pool, cands = load_cands(a.writer)
        s = (topup_sample if a.topup else build_sample)(pool, cands, tc.make_judge_client())
        print(f"sample {s['digest']}: {len(s['items'])} bits, connected rate of visited bits' best thread {s['connected_rate']:.0%} "
              f"({s['best_thread_connected']} of {s['visited']}); frozen")
    elif a.sub == "bar":
        print(f"bar fixed: {set_bar(precision=a.precision, min_yes=a.min_yes, kappa_=a.kappa)}")
    elif a.sub == "vote":
        sample = dp._read(sample_path())
        if sample is None:
            raise SystemExit("no sample: run `calib sample` first")
        try:
            vote(sample, limit=a.limit)
        except (KeyboardInterrupt, EOFError):
            print("\nstopped; every answer so far is saved.")
    elif a.sub == "judge":
        sample = dp._read(sample_path())
        if sample is None:
            raise SystemExit("no sample: run `calib sample` first")
        if not a.model:
            raise SystemExit("calib judge needs --model haiku or --model opus")
        judge_sample(make_client(a.model), sample, a.model)
    else:
        res = cache.run_or_load(NAME, run, rerun=True, **params()) if a.record else score()
        print(table(res))


if __name__ == "__main__":
    main()
