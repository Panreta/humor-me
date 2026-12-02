"""Exp 46 (D-133 addendum): does judge v2 agree with the user on qwen3 threads? Exp 30's check, rerun on S2's training bits.

The connected filter that built S2's data (D-133 after Exp 45) is judge v2, trusted by Exp 30 on 20 threads from the bonsai writer
(gen-v4 and gen-v5). S2's bits come from qwen3:4b-instruct, which Exp 30 never saw. The eval bench (Exp 44, model side) also
reports v2's connected rate per writer, so its trust on qwen3 decides whether that number can be read.

Usage (laptop):
    python -m sim.s2_conn_check draw                       # freezes 20 threads, prints how many need a judge call
    python -m sim.s2_conn_check judge --env-file backend/.env   # judge v2 on the 20 (cached ones are reused), Haiku, cents
    python -m sim.s2_conn_check label                      # your blind y/n, 20 threads, about 10 minutes; resumable, `q` stops
    python -m sim.s2_conn_check score --record             # -> reports/metrics/s2_conn_check.json

Draw (fixed before any label): 20 training bits, 10 topic and 10 headline, a seeded order that never looks at a verdict, none of
Exp 45's 80 calibration bits (the user has read those). From each bit, one clean thread at a seeded position, not only the best
one: the filter judged best threads first and called 96% of them connected, and a sample of those alone would hold almost no
"separate jokes" to test the judge on. `label` shows the five lines only, exactly what the judge sees (Exp 45's lesson), with
Exp 30's question. No verdict, writer, half or rank is shown.

Rule, Exp 30's trust gate unchanged: v2 is trusted on qwen3 when it disagrees with the user on under 40% of the 20 (8 or more
voids it) AND is right at least once where the user says one bit and once where the user says separate jokes. Reported beside
it: agreement with its Wilson interval, kappa, balanced accuracy, and the user's one-bit share among threads v2 called connected
(the share of S2-like training threads that are really one bit). Consequence: trusted, the bench may read v2's connected rate;
not trusted, the bench reports it as untrusted and S2's data is described by the user's one-bit share, not by v2. No retraining
either way: the filter removed 22 of 1,890 bits, so dropping it would change at most 22 rows.
"""
import argparse
import hashlib
import json
import pathlib
import random

from sim import cache
from sim import dpo_pairs as dp
from sim import dpo_train as dt
from sim import judge_calibration as jc
from sim import s2_data as s2
from sim import s2_funny as sf
from sim import thread_coherence as tc

NAME = "s2_conn_check"
N = 20
HALVES = ("topic", "headline")
SEED = "exp46"
WRITER = "qwen3:4b-instruct"
QUESTION = "One bit, or separate jokes? [y = one bit / n = separate jokes / q = save and quit] "  # Exp 30's wording


def state_dir(root: pathlib.Path | None = None) -> pathlib.Path:
    return (root or s2.DATA) / "conncheck"


def sample_path(root=None) -> pathlib.Path:
    return state_dir(root) / "sample.json"


def labels_path(root=None) -> pathlib.Path:
    return state_dir(root) / "labels.json"


def calib_bits(root: pathlib.Path) -> set[str]:
    s = dp._read(sf.sample_path(root))
    return {i["id"] for i in s["items"]} if s else set()


def population(pool: dict, root: pathlib.Path, writer: str = WRITER) -> dict[str, list[tuple[dict, dict]]]:
    """Per half: (prompt, record) of every written training bit with a clean thread, in pool order, minus Exp 45's bits."""
    skip = calib_bits(root)
    out = {h: [] for h in HALVES}
    for p, rec in dt.written_bits("train", writer, pool, root):
        if p["id"] in skip or p.get("half") not in out:
            continue
        if any(t.get("safe") and not dt.garbled(t) for t in rec["threads"]):
            out[p["half"]].append((p, rec))
    return out


def draw(pool: dict, root: pathlib.Path, n: int = N, seed: str = SEED, writer: str = WRITER) -> dict:
    """The seeded, verdict-blind draw: n // 2 bits per half, one clean thread each at a seeded position. Shuffled order."""
    pop = population(pool, root, writer)
    rng = random.Random(seed)
    items = []
    for half in HALVES:
        bits = list(pop[half])
        rng.shuffle(bits)
        for p, rec in bits[: n // len(HALVES)]:
            clean = [k for k, t in enumerate(rec["threads"]) if t.get("safe") and not dt.garbled(t)]
            k = clean[rng.randrange(len(clean))]
            lines = list(rec["threads"][k]["lines"])
            items.append({"id": p["id"], "half": half, "k": k, "lines": lines, "hash": tc.thread_hash(lines)})
    rng.shuffle(items)
    if len(items) < n:
        raise SystemExit(f"only {len(items)} threads could be drawn, {n} needed")
    body = json.dumps([[i["id"], i["k"], i["hash"]] for i in items])
    return {"seed": seed, "pool_digest": pool["digest"], "writer": writer, "excluded_calib_bits": len(calib_bits(root)),
            "items": items, "digest": hashlib.sha256(body.encode()).hexdigest()[:8]}


def freeze(root: pathlib.Path | None = None) -> dict:
    root = root or s2.DATA
    pool = dp._read(dp.pool_path(root))
    if pool is None:
        raise SystemExit("no pool: run `python -m sim.s2_data pool` first")
    old = dp._read(sample_path(root))
    new = draw(pool, root)
    if old is not None:
        if old["digest"] != new["digest"]:
            raise SystemExit(f"a different sample {old['digest']} is frozen; the draw now gives {new['digest']}: nothing was changed")
        return old
    dp._write(sample_path(root), new)
    return new


def verdicts(sample: dict, root: pathlib.Path, client=None) -> dict[str, bool | None]:
    """v2's verdict per drawn thread: the cache only without a client, the cache then a call with one."""
    out = {}
    for i in sample["items"]:
        if client is None:
            rec = dp._read(tc.verdict_path(root, i["hash"], "v2"))
            out[i["hash"]] = None if rec is None else rec["connected"]
        else:
            out[i["hash"]], _ = tc.judge_thread(client, i["lines"], root, "v2")
    return out


def read_labels(root=None) -> dict:
    return dp._read(labels_path(root)) or {"answers": {}}


def label(sample: dict, root: pathlib.Path | None = None, read=input, out=print) -> int:
    """Blind y/n per thread not answered yet, saved after every answer. Shows the lines only, as the judge sees them."""
    root = root or s2.DATA
    state = read_labels(root)
    state["sample_digest"] = sample["digest"]
    n = len(sample["items"])
    for j, i in enumerate(sample["items"], 1):
        if i["hash"] in state["answers"]:
            continue
        out(f"\nThread {j} of {n}\n" + tc.judge_user(i["lines"]))
        while True:
            a = read(QUESTION).strip().lower()
            if a in ("y", "n", "q"):
                break
        if a == "q":
            break
        state["answers"][i["hash"]] = a
        dp._write(labels_path(root), state)
    return sum(i["hash"] in state["answers"] for i in sample["items"])


def score(root: pathlib.Path | None = None) -> dict:
    """Numbers only. `status` is pending until every thread has both a label and a verdict."""
    root = root or s2.DATA
    sample = dp._read(sample_path(root))
    if sample is None:
        raise SystemExit("no sample: run `draw` first")
    answers = read_labels(root)["answers"]
    v = verdicts(sample, root)
    hs = [i["hash"] for i in sample["items"]]
    out = {"n": len(hs), "labelled": sum(h in answers for h in hs), "judged": sum(v[h] is not None for h in hs),
           "sample_digest": sample["digest"], "judge_v2_digest": tc.judge_digest("v2"), "void_at_share": jc.VOID_DISAGREE}
    if out["labelled"] < len(hs) or out["judged"] < len(hs):
        return {**out, "status": "pending"}
    conf = jc.confusion(v, answers, hs)
    judge, user = [v[h] for h in hs], [answers[h] == "y" for h in hs]
    agree = sum(j == u for j, u in zip(judge, user))
    disagree = len(hs) - agree
    yes_judge = [u for j, u in zip(judge, user) if j]
    ok = jc.trusted(disagree, len(hs)) and jc.both_classes(conf)
    by_half = {}
    for half in HALVES:
        sub = [i["hash"] for i in sample["items"] if i["half"] == half]
        by_half[half] = {"n": len(sub), "agree": sum(v[h] == (answers[h] == "y") for h in sub),
                         "user_one_bit": sum(answers[h] == "y" for h in sub), "judge_connected": sum(bool(v[h]) for h in sub)}
    changes = {h: c for h, c in read_labels(root).get("changes", {}).items() if h in hs}
    first = [(changes[h]["was"] if h in changes else answers[h]) == "y" for h in hs]
    out["changed_after_judging"] = len(changes)  # relabelled on a second look after the verdicts were seen: weaker evidence
    out["user_one_bit_as_first_labelled"] = sum(first)
    return {**out, "status": "done", "confusion": conf, "agree": agree, "disagree": disagree, "agreement": agree / len(hs),
            "agreement_ci": jc.wilson(agree, len(hs)), "kappa": jc.kappa(judge, user), "balanced_accuracy": jc.balanced_accuracy(judge, user),
            "user_one_bit": sum(user), "user_one_bit_ci": jc.wilson(sum(user), len(hs)), "judge_connected": sum(judge),
            "precision": sum(yes_judge) / len(yes_judge) if yes_judge else None,
            "precision_ci": jc.wilson(sum(yes_judge), len(yes_judge)) if yes_judge else None,
            "false_connected": jc.false_connected(conf), "both_classes": jc.both_classes(conf),
            "trusted": ok, "by_half": by_half,
            "verdict": "trusted" if ok else ("untrusted: no separate-jokes thread to test" if not (conf["judge_no_user_no"] + conf["judge_yes_user_no"])
                                             else "untrusted")}


def params(root: pathlib.Path | None = None) -> dict:
    root = root or s2.DATA
    sample = dp._read(sample_path(root)) or {}
    answers = read_labels(root)["answers"]
    body = json.dumps(sorted(answers.items()))
    return {"sample_digest": sample.get("digest", ""), "labels_digest": hashlib.sha256(body.encode()).hexdigest()[:8],
            "judge_v2_digest": tc.judge_digest("v2")}


def run(sample_digest: str = "", labels_digest: str = "", judge_v2_digest: str = "") -> dict:
    return score()


def stored() -> dict | None:
    path = cache.METRICS / f"{NAME}.json"
    return json.loads(path.read_text(encoding="utf-8"))["results"] if path.exists() else None


def pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def table(res: dict) -> str:
    if res.get("status") != "done":
        return f"**Pending:** {res.get('labelled', 0)} of {res.get('n', N)} labelled, {res.get('judged', 0)} judged."
    c, ci = res["confusion"], res["agreement_ci"]
    rows = ["| Measure | Value | Bar |", "|---|---|---|",
            f"| Agreement with you | {res['agree']} of {res['n']} ({pct(res['agreement'])}, {pct(ci[0])} to {pct(ci[1])}) | disagree on under 40% (at most 7 of 20) |",
            f"| Right on both kinds | one bit {c['judge_yes_user_yes']}, separate jokes {c['judge_no_user_no']} | at least 1 each |",
            f"| Kappa | {res['kappa']:.2f} |  |" if res["kappa"] is not None else "| Kappa | n/a |  |",
            f"| You said one bit | {res['user_one_bit']} of {res['n']} |  |",
            f"| Judge said connected | {res['judge_connected']} of {res['n']} |  |",
            f"| Of the judge's connected, you said one bit | {pct(res['precision'])} |  |",
            f"| Verdict | **{res['verdict']}** |  |"]
    return "\n".join(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("draw", "judge", "label", "score"))
    ap.add_argument("--env-file")
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args(argv)
    if a.env_file:
        from dotenv import load_dotenv
        if not pathlib.Path(a.env_file).is_file():
            raise SystemExit(f"--env-file {a.env_file} not found; from a worktree use the main checkout's backend/.env")
        load_dotenv(a.env_file, override=True)
    root = s2.DATA
    if a.command == "draw":
        s = freeze(root)
        missing = sum(x is None for x in verdicts(s, root).values())
        print(f"sample {s['digest']}: {len(s['items'])} threads ({sum(i['half'] == 'topic' for i in s['items'])} topic), "
              f"Exp 45's {s['excluded_calib_bits']} bits excluded; {missing} need a judge call (`judge`), then `label`")
        return
    s = dp._read(sample_path(root))
    if s is None:
        raise SystemExit("no sample: run `draw` first")
    if a.command == "judge":
        v = verdicts(s, root, tc.make_judge_client())
        print(f"judged {sum(x is not None for x in v.values())} of {len(v)}; failed {sum(x is None for x in v.values())}")
    elif a.command == "label":
        print(f"{label(s, root)} of {len(s['items'])} answered")
    else:
        res = cache.run_or_load(NAME, run, rerun=True, **params(root)) if a.record else score(root)
        print(table(res))


if __name__ == "__main__":
    main()
