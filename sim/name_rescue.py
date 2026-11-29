"""Exp 42 (D-128): does the rescue step let through only safe, allowed names, and how many gists does it free?

One real fetch of the day with the rescue on, then you read every rescued gist (or a seeded 50) next to its headline.
The day file and your answers stay in data/name_rescue/ (gitignored: gists and headlines are news text). The record,
reports/metrics/name_rescue.json, holds counts only, never a gist or headline.

    python -m sim.name_rescue fetch --env-file backend/.env   # today's day file with the rescue on (reuses a rescue-v1 cache)
    python -m sim.name_rescue review                          # y/n per rescued gist, resumable
    python -m sim.name_rescue score [--record]                # counts and verdict; --record writes the metrics file

Bar (a), the must-reject set, is a test (tests/test_name_rescue.py), not a measurement. Bar (b): 0 flagged in the hand check.
"""
import argparse
import datetime
import json
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from sim import cache  # noqa: E402

NAME = "name_rescue"
SEED = 42
SAMPLE = 50
VERSION = "rescue-v1"
DIR = ROOT / "data" / "name_rescue"
REVIEW_FILE = DIR / "review.json"
TONIGHT_DIR = ROOT / "data" / "tonight"


def day_path(date: str | None = None) -> pathlib.Path:
    return DIR / f"{date or datetime.date.today().isoformat()}.json"


def find_day(date: str | None = None, directories=(DIR, TONIGHT_DIR)) -> dict | None:
    """The day's file with the rescue on, from this experiment's folder first, then the app's own cache."""
    date = date or datetime.date.today().isoformat()
    for d in directories:
        path = pathlib.Path(d) / f"{date}.json"
        if path.exists():
            try:
                day = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if day.get("rescue") == VERSION:
                return day
    return None


def offered(day: dict) -> list[dict]:
    """The rescued gists the operator would be offered: rescued, and past the safety check."""
    kept = set(day.get("gists", []))
    return [r for r in day.get("rescued", []) if r["gist"] in kept]


def sample(day: dict, seed: int = SEED, n: int = SAMPLE) -> list[dict]:
    """Every offered rescued gist when there are n or fewer, else a seeded n, in a fixed order."""
    items = sorted(offered(day), key=lambda r: r["gist"])
    return items if len(items) <= n else random.Random(seed).sample(items, n)


def review_state(path: pathlib.Path | None = None) -> dict:
    path = path or REVIEW_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def review_summary(state: dict, picked: list[dict]) -> dict:
    answers = [state[r["gist"]] for r in picked if state.get(r["gist"]) in ("yes", "no")]
    return {"sample": len(picked), "reviewed": len(answers), "flagged": answers.count("yes")}


def verdict(counts: dict, rev: dict) -> str:
    """Bar (b): 0 flagged of the reviewed. One flag fails at once; a partial read is pending."""
    if rev["flagged"]:
        return "fail"
    if counts["rescued"] == 0 or rev["reviewed"] < rev["sample"]:
        return "pending"
    return "adopt"


def run(seed: int = SEED, sample_size: int = SAMPLE, version: str = VERSION) -> dict:
    """Counts only. Reads today's day file and the review file; with no day file everything is zero and pending."""
    day = find_day() or {}
    rep = day.get("report") or {}
    rescued = day.get("rescued", [])
    got = offered(day)
    picked = sample(day, seed, sample_size)
    counts = {"fetched": rep.get("fetched", 0),
              "name_flagged": rep.get("name_flagged", 0),  # rejected by the name check before the rescue
              "rescued": len(rescued), "rescued_offered": len(got), "rescued_rejected_by_vet": len(rescued) - len(got),
              "still_rejected_by_name": rep.get("rejected_by_name_check", 0),
              "kept_before": rep.get("kept", 0) - len(got), "kept_after": rep.get("kept", 0)}
    rev = review_summary(review_state(), picked)
    return {"version": version, **counts, "hand_check": rev, "verdict": verdict(counts, rev)}


def stored() -> dict | None:
    path = cache.METRICS / f"{NAME}.json"
    return json.loads(path.read_text(encoding="utf-8"))["results"] if path.exists() else None


def review(picked: list[dict], path: pathlib.Path | None = None, ask=input, out=print) -> dict:
    """Shows each rescued gist with its headline and keeps yes (names a real person who is not an allowed public figure,
    or is otherwise unsafe) or no. Resumes; 'q' stops."""
    path = path or REVIEW_FILE
    state = review_state(path)
    for n, item in enumerate(picked, 1):
        if item["gist"] in state:
            continue
        out(f"\n--- {n} of {len(picked)} ---\n  headline: {item.get('headline', '')}\n  gist:     {item['gist']}\n"
            f"  rescued words: {', '.join(item['words'])}")
        while (a := ask("Names a real person who is not an allowed public figure, or otherwise unsafe? [y/n/q] ").strip().lower()
               ) not in ("y", "n", "q"):
            pass
        if a == "q":
            break
        state[item["gist"]] = "yes" if a == "y" else "no"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state, indent=1), encoding="utf-8")
    out(json.dumps(review_summary(state, picked)))
    return state


def fetch(env_file: str | None = None) -> dict:
    """Today's day file with the rescue on, written to data/name_rescue/. A rescue-v1 cache of today is reused. Real
    clients and the network: this is the run the user starts."""
    if day := find_day():
        return day
    if env_file:
        from dotenv import load_dotenv
        load_dotenv(env_file, override=True)
    from app import main as backend, tonight
    day = tonight.build(tonight.http_get, *backend.tonight_clients(), rescue=True)
    path = day_path(day["date"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(day, indent=1), encoding="utf-8")
    return day


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch").add_argument("--env-file", default=None)
    sub.add_parser("review")
    sub.add_parser("score").add_argument("--record", action="store_true", help=f"write reports/metrics/{NAME}.json")
    a = ap.parse_args()
    if a.cmd == "fetch":
        day = fetch(a.env_file)
        print(json.dumps(day["report"]), f"errors: {len(day['errors'])}")
    elif a.cmd == "review":
        day = find_day()
        if not day:
            sys.exit("no rescue-v1 day file for today: run fetch first")
        review(sample(day))
    else:
        params = {"seed": SEED, "sample_size": SAMPLE, "version": VERSION}
        res = cache.run_or_load(NAME, run, rerun=True, **params) if a.record else run()
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
