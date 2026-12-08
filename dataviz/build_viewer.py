"""Build the joke score explorer: score chart, jokes at each score, and a blind pair test.

Writes out/joke_viewer.html, which holds joke text, so it stays local (rJokes terms; out/ is gitignored).

Usage (from the repo root):  python dataviz/build_viewer.py [path/to/dpo_state.jsonl]
"""
import bisect
import collections
import json
import pathlib
import random

import sys

HERE = pathlib.Path(__file__).parent
SRC = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "NewlyData/dpo_state.jsonl")
OUT = HERE / "out" / "joke_viewer.html"
rng = random.Random(0)

rows = [json.loads(l) for l in SRC.open()]
counts = collections.Counter(r["score"] for r in rows)
safe = lambda r: not any(r["safety"].values())

# Browse: up to 60 jokes per score.
by_score = collections.defaultdict(list)
for r in rows:
    by_score[r["score"]].append(r)
browse = {}
for s, rs in by_score.items():
    pick = rng.sample(rs, min(60, len(rs)))
    browse[s] = [{"t": r["text"], "m": r["mode"], "p": r["pct"], "safe": safe(r)} for r in pick]

# Pairs: a high joke (score >= 6) vs a low joke (score 0) of similar length, both safe,
# so length can't give the answer away.
high = [r for r in rows if r["score"] >= 6 and safe(r) and len(r["text"]) < 400]
low = [r for r in rows if r["score"] == 0 and safe(r) and len(r["text"]) < 400]
low.sort(key=lambda r: len(r["text"]))
lens = [len(r["text"]) for r in low]
pairs = []
for h in rng.sample(high, min(300, len(high))):
    i = bisect.bisect_left(lens, len(h["text"]))
    cands = low[max(0, i - 20): i + 20]
    l = rng.choice(cands)
    pairs.append({"hi": h["text"], "his": h["score"], "lo": l["text"], "los": l["score"], "m": h["mode"]})

data = {"counts": [counts.get(s, 0) for s in range(12)], "total": len(rows), "browse": browse, "pairs": pairs}
html = (HERE / "templates" / "joke_viewer.html").read_text()
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(html.replace("/*DATA*/null", json.dumps(data)))
print(OUT, len(pairs), "pairs")
