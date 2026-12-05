"""Exp 51 (D-142): do people pick S2e1D2 or B? Blind written pairs in a Google Form, sent to classmates.

12 pairs, each one eval prompt written by both writers (their first clean thread, the tournament's rule). Prompts are the eval prompts
where both have one, in a seeded order, the first 12; which writer is "Bit 1" is seeded per pair. Answers: Bit 1, Bit 2, or Both equal.
The bar is fixed before the first vote (D-142): S2e1D2 replaces B as the default writer when it wins at least 60% of the votes that
are not ties. Fewer than MIN_VOTES decided votes: no verdict, B stays.

Usage (laptop):
    python -m sim.writer_vote make     # -> data/dpo-s2/eval/_vote/B-S2e1D2/key.json; refuses to redo a made plan
    python -m sim.writer_vote form     # prints the Apps Script that builds the form from the frozen plan (paste it yourself)
    python -m sim.writer_vote score --csv <A.csv> --csv <B.csv> [--record]   # -> reports/metrics/writer_vote.json (counts only)
"""
import argparse
import csv
import hashlib
import json
import math
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from sim import cache  # noqa: E402
from sim import dpo_pairs as dp  # noqa: E402
from sim import s2_data as s2  # noqa: E402
from sim import s2_eval as se  # noqa: E402
from sim.evaluate_safety import wilson  # noqa: E402

NAME = "writer_vote"
WRITERS = {"B": "humor-qwen3-B", "S2e1D2": "humor-qwen3-S2e1D2"}
CHALLENGER, DEFAULT = "S2e1D2", "B"
N_PAIRS = 12
SEED = "vote-B-S2e1D2-v1"
BAR = 0.60  # share of decided votes S2e1D2 needs (D-142, fixed 2026-12-05 before any vote)
MIN_VOTES = 60  # decided votes below this: no verdict (D-142)
CHOICES = ("Bit 1", "Bit 2", "Both equal")
COLUMN = "Pair {n}: which is funnier?"


def vote_dir(root: pathlib.Path) -> pathlib.Path:
    return se.eval_root(root) / "_vote" / "B-S2e1D2"


# --- the plan ------------------------------------------------------------------------------------------------------------

def plan(root: pathlib.Path, prompts: list[dict], n: int = N_PAIRS, seed: str = SEED) -> list[dict]:
    """The pairs: prompts where both writers have a clean thread, seeded order, first n; each pair's sides seeded."""
    usable = []
    for p in sorted(prompts, key=lambda p: p["id"]):
        lines = {k: se.first_thread(se.bit_of(root, w, p)) for k, w in WRITERS.items()}
        if all(lines.values()):
            usable.append((p["id"], lines))
    rng = random.Random(seed)
    rng.shuffle(usable)
    out = []
    for i, (pid, lines) in enumerate(usable[:n], 1):
        side1 = rng.choice(sorted(WRITERS))
        side2 = next(k for k in WRITERS if k != side1)
        out.append({"pair": i, "id": pid, "side1": side1, "side2": side2, "bit1": lines[side1], "bit2": lines[side2]})
    return out


def from_key(root: pathlib.Path, prompts: list[dict], key: dict) -> list[dict]:
    """The frozen plan's pairs with their bits, read back from the writers' files."""
    by_id = {p["id"]: p for p in prompts}
    return [{**k, "bit1": se.first_thread(se.bit_of(root, WRITERS[k["side1"]], by_id[k["id"]])),
             "bit2": se.first_thread(se.bit_of(root, WRITERS[k["side2"]], by_id[k["id"]]))} for k in key["pairs"]]


def numbered(lines: list[str]) -> str:
    return "\n".join(f"{i}. {x}" for i, x in enumerate(lines, 1))


VERSIONS = 2  # forms with different pair orders: Forms can't shuffle pages, and the user wants one pair per page (D-142)


def orders(n_pairs: int, versions: int = VERSIONS, seed: str = SEED) -> list[list[int]]:
    """Each version's page order: the second is the first reversed, so every pair sits early in one version and late in the other."""
    first = list(range(1, n_pairs + 1))
    random.Random(seed + "-order").shuffle(first)
    return [first, first[::-1]][:versions]


def form_script(pairs: list[dict], versions: int = VERSIONS) -> str:
    data = json.dumps([{"n": p["pair"], "a": numbered(p["bit1"]), "b": numbered(p["bit2"])} for p in pairs], ensure_ascii=False, indent=1)
    names = [chr(ord("A") + v) for v in range(versions)]
    return f"""// Builds {versions} versions of the "Which robot bit is funnier?" Google Form ({", ".join(names)}), each with its own response sheet.
// Same 12 pairs, one per page, in a different order per version. Hand people sitting together different versions.
// script.google.com -> New project -> paste this -> Run createForms -> allow access -> copy the links from the log.
const PAIRS = {data};
const ORDERS = {json.dumps(orders(len(pairs), versions))};
const NAMES = {json.dumps(names)};

function createForms() {{
  const byN = {{}};
  PAIRS.forEach(p => byN[p.n] = p);
  ORDERS.forEach((order, v) => {{
    const title = 'Which robot bit is funnier? (' + NAMES[v] + ')';
    const form = FormApp.create(title)
      .setDescription('A robot comedian wrote each of these short stand-up bits. Each page shows two bits written for the same ' +
        'situation. Read both (out loud if you can) and pick the funnier one, or "Both equal". Go with your gut. ' +
        'About 6 minutes. Anonymous: no names, nothing else is collected.')
      .setProgressBar(true)
      .setShuffleQuestions(false)
      .setAllowResponseEdits(false)
      .setCollectEmail(false);
    order.forEach((n, i) => {{
      const p = byN[n];
      if (i > 0) form.addPageBreakItem().setTitle((i + 1) + ' of ' + order.length);
      // the question title stays 'Pair n' so every version's sheet has the same columns for scoring
      form.addMultipleChoiceItem().setTitle('Pair ' + p.n + ': which is funnier?')
        .setHelpText('BIT 1\\n' + p.a + '\\n\\nBIT 2\\n' + p.b)
        .setChoiceValues({json.dumps(list(CHOICES))}).setRequired(true);
    }});
    const ss = SpreadsheetApp.create(title + ' (responses)');
    form.setDestination(FormApp.DestinationType.SPREADSHEET, ss.getId());
    Logger.log('Version ' + NAMES[v] + ' link: ' + form.getPublishedUrl());
    Logger.log('Version ' + NAMES[v] + ' responses: ' + ss.getUrl());
  }});
}}
"""


def make(root: pathlib.Path, prompts: list[dict], out=print) -> pathlib.Path:
    d = vote_dir(root)
    key_path = d / "key.json"
    if key_path.exists():
        raise SystemExit(f"{key_path} exists: the plan is frozen once made (D-142). Delete it only if no one has seen the form")
    pairs = plan(root, prompts)
    if len(pairs) < N_PAIRS:
        raise SystemExit(f"only {len(pairs)} prompts have a clean thread from both writers; need {N_PAIRS}")
    d.mkdir(parents=True, exist_ok=True)
    key = {"seed": SEED, "bar": BAR, "min_votes": MIN_VOTES, "prompts_sha8": se.eval_sha(prompts),
           "pairs": [{k: p[k] for k in ("pair", "id", "side1", "side2")} for p in pairs]}
    key_path.write_text(json.dumps(key, indent=1), encoding="utf-8")
    out(f"{len(pairs)} pairs; S2e1D2 is Bit 1 in {sum(p['side1'] == CHALLENGER for p in pairs)}. Wrote {key_path}")
    return d


# --- the numbers ---------------------------------------------------------------------------------------------------------

def read_answers(csv_paths, n_pairs: int) -> list[dict[int, str]]:
    """One dict per response row (pair -> choice), files in the order given (one per form version). Blank answers are left out."""
    rows = []
    for path in [csv_paths] if isinstance(csv_paths, (str, pathlib.Path)) else csv_paths:
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows += list(csv.DictReader(f))
    return [{n: r[COLUMN.format(n=n)].strip() for n in range(1, n_pairs + 1) if (r.get(COLUMN.format(n=n)) or "").strip()} for r in rows]


def p_meets_bar(p: float, n: int, bar: float = BAR) -> float:
    """Chance that n decided votes from a writer truly preferred with probability p reach the bar."""
    k0 = math.ceil(bar * n - 1e-9)
    return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(k0, n + 1))


def score(csv_paths, key: dict) -> dict:
    pairs = {p["pair"]: p for p in key["pairs"]}
    raters = read_answers(csv_paths, len(pairs))
    wins = losses = ties = 0
    per_rater = []
    for ans in raters:
        w = l = t = 0
        for n, choice in ans.items():
            if choice == "Both equal":
                t += 1
                continue
            side = {"Bit 1": "side1", "Bit 2": "side2"}.get(choice)
            if side is None:
                raise SystemExit(f"unknown answer {choice!r} for pair {n}")
            if pairs[n][side] == CHALLENGER:
                w += 1
            else:
                l += 1
        wins, losses, ties = wins + w, losses + l, ties + t
        per_rater.append({"S2e1D2": w, "B": l, "equal": t})
    n = wins + losses
    share = wins / n if n else None
    verdict = ("too few votes: B stays" if n < key["min_votes"] else
               "bar met: S2e1D2 becomes the default" if share >= key["bar"] else "bar not met: B stays")
    raters_lean = sum(r["S2e1D2"] > r["B"] for r in per_rater), sum(r["B"] > r["S2e1D2"] for r in per_rater)
    return {"raters": len(raters), "votes": n + ties, "decided": n, "S2e1D2_wins": wins, "B_wins": losses, "equal": ties,
            "S2e1D2_share": round(share, 4) if share is not None else None, "ci95": [round(x, 4) for x in wilson(wins, n)] if n else None,
            "bar": key["bar"], "min_votes": key["min_votes"], "verdict": verdict,
            "raters_leaning": {"S2e1D2": raters_lean[0], "B": raters_lean[1], "even": len(per_rater) - sum(raters_lean)},
            "per_rater": per_rater, "pairs": len(pairs),
            "note": "Votes from one person are alike, so the interval treats them as independent and is too narrow; read raters_leaning beside it."}


def digest(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:8]


def run(key_digest: str = "", answers_digest: str = "") -> dict:
    return score(SOURCE["csv"], SOURCE["key"])


SOURCE: dict = {}  # set by the CLI: a path is not a param, it changes with the machine


def stored() -> dict | None:
    path = cache.METRICS / f"{NAME}.json"
    return json.loads(path.read_text(encoding="utf-8"))["results"] if path.exists() else None


def table(r: dict) -> str:
    ci = "n/a" if not r["ci95"] else f"{r['ci95'][0]:.0%} to {r['ci95'][1]:.0%}"
    share = "n/a" if r["S2e1D2_share"] is None else f"{r['S2e1D2_share']:.0%}"
    lean = r["raters_leaning"]
    return (f"{r['raters']} people, {r['votes']} votes: S2e1D2 {r['S2e1D2_wins']}, B {r['B_wins']}, equal {r['equal']}.\n"
            f"S2e1D2's share of decided votes: {share} (95% Wilson {ci}); bar {r['bar']:.0%} of at least {r['min_votes']} decided votes.\n"
            f"People leaning S2e1D2 / B / even: {lean['S2e1D2']} / {lean['B']} / {lean['even']}.\n"
            f"Verdict: {r['verdict']}.")


def main(argv=None, root: pathlib.Path | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m sim.writer_vote", description=__doc__.split("\n")[0])
    ap.add_argument("sub", choices=("make", "form", "score", "power"))
    ap.add_argument("--csv", action="append", help="one per form version")
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args(argv)
    root = root or s2.DATA
    if a.sub == "power":
        for n in (36, 60, 85, 120):
            print(f"{n} decided votes: reach the bar {', '.join(f'p={p}: {p_meets_bar(p, n):.0%}' for p in (0.5, 0.6, 0.65, 0.7))}")
        return
    if a.sub == "make":
        make(root, se.pool_eval(root))
        return
    if a.sub == "form":
        sys.stdout.reconfigure(encoding="utf-8")  # Windows redirects stdout as cp1252; the bits have em dashes
        print(form_script(from_key(root, se.pool_eval(root), json.loads((vote_dir(root) / "key.json").read_text(encoding="utf-8")))))
        return
    if not a.csv:
        raise SystemExit("score needs --csv (the form's responses, downloaded as CSV)")
    key = json.loads((vote_dir(root) / "key.json").read_text(encoding="utf-8"))
    SOURCE.update(csv=[pathlib.Path(c) for c in a.csv], key=key)
    if a.record:
        answers = read_answers(SOURCE["csv"], len(key["pairs"]))
        res = cache.run_or_load(NAME, run, rerun=True, key_digest=digest(key), answers_digest=digest(answers))
    else:
        res = score(SOURCE["csv"], key)
    print(table(res))


if __name__ == "__main__":
    main()
