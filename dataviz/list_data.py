"""List every data file on this laptop: name, rows, and the fields in each row. Writes dataviz/data-list.md.

Only names, counts and field names go in the list, never joke text, so the list itself is safe to commit.

Usage (from the repo root):  python3 dataviz/list_data.py
"""
import csv
import datetime
import gzip
import io
import json
import pathlib

ROOTS = ["NewlyData", "llm_judgments.jsonl", "data"]
EXTS = (".jsonl", ".csv", ".tsv", ".json")
SKIP = ("data/models/", "/rJokesData/analysis/", "/rJokesData/plots/", "/interim/", "/.git/")
OUT = pathlib.Path(__file__).with_name("data-list.md")

# One short line per file (or per group of same-shape files), in plain words.
DESCRIBE = {
    "NewlyData/dpo_state.jsonl": "Jokes with score, mode, safety flags and best room. Input to dataviz/",
    "NewlyData/state.jsonl": "Best room (venue, energy, age) per joke id, no text",
    "llm_judgments.jsonl": "A headline, two punchlines, which one llama3.1:8b picked",
    "data/processed/rjokes/judge_check/test_judge_pairs.jsonl": "Pairs for the blind check: one upvoted joke, one not",
    "data/processed/rjokes/judge_check/test_hand_check.csv": "The blind check sheet with your picks",
    "data/processed/rjokes/judge_check/test_hand_check_KEY.csv": "Answer key for the blind check",
    "data/processed/rjokes/judge_check/dev_fewshot_candidates.csv": "Candidate example pairs for the judge prompt",
    "data/ogrpo/bits_": "Judge verdicts on robot bits: which of two systems won",
    "data/ogrpo/eval_": "Judge verdicts on one-liner prompts: which of two systems won",
    "data/ogrpo/gen/": "Jokes each writer made for the comparison",
    "data/sessions/": "Event log of one show, for replay",
    "data/labels/rjokes_hand_check.csv": "Hand check of mode and safety labels (Exp 9), no text",
    "data/labels/": "Bit start lines for one transcript",
    "data/examples/": "A few quoted example rows for the report",
    "data/judge_redo/": "New judge work (made 2026-12-08)",
    "data/judge_redo/form_key.json": "Answer key for the 3-part Google Form vote (form.gs builds the forms)",
    "data/judge_redo/pairs.jsonl": "200 joke pairs for the human vote, with how far apart the judge ranked them",
    "data/judge_redo/ranked.jsonl": "Each prompt's 24 candidate jokes ranked by the judge (Elo), with persona and teacher",
    "data/judge_redo/robot_tags.jsonl": "Robot bit prompts with premise, theme, lines and opening persona",
    "data/judge_redo/robot_train.jsonl": "Robot bit prompts for training",
    "data/judge_redo/semeval_train.jsonl": "News headlines used as joke prompts (SemEval)",
    "data/judge_redo/stats.json": "Sizes of the SFT, DPO and GRPO sets and their persona mix",
    "data/judge_redo/tryout_prompts.jsonl": "200 prompts for a tryout run",
    "data/judge_redo/tryout_cands.jsonl": "Candidate jokes for the tryout prompts",
    "data/DPO_set/data/processed/rjokes/train.jsonl": "rJokes training split",
    "data/DPO_set/data/processed/rjokes/dev.jsonl": "rJokes dev split",
    "data/DPO_set/data/processed/rjokes/test.jsonl": "rJokes test split",
    "data/DPO_set/data/processed/rjokes/modes.jsonl": "90k jokes with mode and safety labels",
    "data/DPO_set/data/processed/rjokes/modes_30k.jsonl": "Older 30k copy of modes.jsonl",
    "data/DPO_set/data/processed/rjokes/dpo_": "Judge training pairs: chosen and rejected joke",
    "data/DPO_set/data/processed/rjokes/hand_check": "Hand check sheet (Exp 9)",
    "data/DPO_set/data/processed/laugh_labeled/": "Transcripts split into lines, beats and bits with laugh marks",
    "data/DPO_set/data/processed/structure_only/": "Transcripts split into lines, beats and bits, no laughs",
    "data/DPO_set/data/external/rJokesData/data/": "The original rJokes download",
    "data/DPO_set/": "Older copy from the cluster",
}


def describe(p):
    hits = [k for k in DESCRIBE if p == k or (k.endswith(("/", "_")) or not k.endswith(EXTS)) and p.startswith(k)]
    return DESCRIBE[max(hits, key=len)] if hits else "Not documented"


def opener(p):
    return io.TextIOWrapper(gzip.open(p), encoding="utf-8-sig", errors="replace") if p.suffix == ".gz" else \
        open(p, encoding="utf-8-sig", errors="replace")


def fields_of(v):
    if isinstance(v, dict):
        return [k + ("{" + ", ".join(v[k]) + "}" if isinstance(v[k], dict) and len(v[k]) <= 6 else "") for k in v]
    return [type(v).__name__]


def inspect(p):
    kind = p.suffixes[-2] if p.suffix == ".gz" else p.suffix
    if kind == ".jsonl":
        with opener(p) as f:
            first, n = None, 0
            for line in f:
                if line.strip():
                    n += 1
                    if first is None:
                        first = json.loads(line)
        return n, fields_of(first) if first is not None else []
    if kind in (".csv", ".tsv"):
        with opener(p) as f:
            r = csv.reader(f, delimiter="\t" if kind == ".tsv" else ",")
            head = next(r, [])
            n = sum(1 for _ in r)
        # No header row (e.g. rJokes' score<TAB>joke files): the first row is data, so count it and don't print it.
        if any(c.strip().isdigit() or " " in c.strip() or len(c) > 40 for c in head):
            return n + 1, [f"no header row, {len(head)} columns" + (": score, joke" if "rJokesData" in str(p) else "")]
        return n, head
    try:
        with opener(p) as f:
            d = json.load(f)
    except json.JSONDecodeError:  # some ".json" files hold one object per line
        with opener(p) as f:
            n, first = 0, None
            for line in f:
                if line.strip():
                    n += 1
                    first = first if first is not None else json.loads(line)
        return n, fields_of(first)
    if isinstance(d, list):
        return len(d), fields_of(d[0]) if d else []
    return 1, list(d)[:12] + (["…"] if len(d) > 12 else [])


files = []
for root in ROOTS:
    r = pathlib.Path(root)
    for p in ([r] if r.is_file() else sorted(r.rglob("*"))):
        s = p.as_posix()
        if p.is_file() and s.removesuffix(".gz").endswith(EXTS) and not any(x in s for x in SKIP):
            files.append(p)

rows = []
for p in files:
    try:
        n, fields = inspect(p)
    except Exception as e:  # a broken or odd file still gets a row
        n, fields = "?", [f"could not read: {type(e).__name__}"]
    rows.append((p.as_posix(), n, fields))
    print(p, n)

lines = [
    "# Data list",
    "",
    f"Every data file on the laptop, made by `python3 dataviz/list_data.py` on {datetime.date.today()}.",
    "Rows means data rows (a CSV header is not counted). A `.json` file that holds one object counts as 1 row and lists its",
    "top-level keys. Fields in `{}` are the keys inside that field. What each file is for, and the sharing rules: "
    "[data-guide.md](data-guide.md).",
    "",
    "",
    "## Folders",
    "",
    "| Folder | Files | Rows in all |",
    "|---|---|---|",
]
groups = {}
for path, n, fields in rows:
    groups.setdefault(path.rsplit("/", 1)[0] if "/" in path else "(repo root)", []).append((path, n, fields))
for g, items in groups.items():
    total = sum(n for _, n, _ in items if isinstance(n, int))
    lines.append(f"| [`{g}`](#{g.lower().replace('/', '').replace('(', '').replace(')', '').replace(' ', '-')}) "
                 f"| {len(items)} | {total:,} |")
for g, items in groups.items():
    lines += ["", f"## {g}", "", "| File | Rows | Fields | What it is |", "|---|---|---|---|"]
    for path, n, fields in items:
        nn = f"{n:,}" if isinstance(n, int) else n
        name = path.rsplit("/", 1)[-1]
        lines.append(f"| `{name}` | {nn} | {', '.join(f'`{x}`' for x in fields) or 'none'} | {describe(path)} |")
OUT.write_text("\n".join(lines) + "\n")
print("wrote", OUT, len(rows), "files")
