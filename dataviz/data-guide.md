# Data guide

What joke data is on the laptop right now (2026-12-08), where each file came from, and what it is for.
Most of it is local only and must never be committed or shared.

## The sharing rules

- **rJokes** (Reddit jokes): use it locally and never share the dataset. Quoting a few rows in a doc is fine.
- **Transcripts** (stand-up specials): local only, never shared or published. Only numbers may leave the laptop.
- **Permission emails** hold personal email addresses. Keep them private.

## The files

| Path | Size | One row holds | Made by | Used for | In git? |
|---|---|---|---|---|---|
| `NewlyData/dpo_state.jsonl` | 89,924 rows | Joke text, score 0 to 11 (about ln upvotes), year rank, mode, 5 safety flags, best room (venue, energy, age) | `explorer/label_state.py --export` | Input to everything in `dataviz/` | No. **Has rJokes text** |
| `NewlyData/state.jsonl` | 90,000 rows | Joke id and best room only, no text | `explorer/label_state.py` | Room labels for DPO tests (D-89) | No |
| `llm_judgments.jsonl` | 28 rows | A headline, two punchlines, which one llama3.1:8b picked | No script found | A quick A/B judge test | No |
| `data/processed/rjokes/judge_check/` | 100 pairs | Pairs of jokes (one upvoted, one not) with your blind pick and an answer key | No script found | Checking the judge against a person | No (ignored). Has rJokes text |
| `data/ogrpo/bits_*.jsonl`, `eval_*.jsonl` | 1,800 and 10,800 rows per file | Two systems' jokes for one prompt and which one the judge preferred | Explorer jobs | Comparing writers (`OGRPO/analyze.py`) | No (ignored) |
| `data/ogrpo/gen/` | 450 jokes per system | Jokes each writer made (base, ours, paper, qwen32, qwen80n) | Explorer jobs | The jokes being compared | No (ignored) |
| `data/sessions/*.jsonl` | 22 events | Everything that happened in one show: candidates, chosen joke, reactions | Backend or sim | Replaying a show | No (ignored) |
| `data/models/dpo_judge_v1/` | 169 MB | A small add-on to Qwen2.5-7B that trains it to judge jokes | DPO training on Explorer | The trained judge | No |
| `data/DPO_set/data/` | 747 MB | An older copy of `data/`: raw rJokes, transcript PDFs, DPO pairs (chosen and rejected joke) | Copied from the cluster | Source data for the judge | No. **Has rJokes, transcripts and an email** |
| `data/DPO_set/results/` | 2 logs | The judge training log | The judge training job | Checking that run | No |
| `data/labels/`, `data/examples/` | Small | Hand checks and a few quoted example rows | By hand | Exp 9 and the report | Yes |
| `data/markers.yaml`, `data/body_overrides.yaml` | Small | Settings for the transcript pipeline | By hand | Transcript pipeline (paused) | Yes |

## Things to know

- **Four paths are not covered by `.gitignore`:** `NewlyData/`, `data/DPO_set/`, `data/models/` and
  `llm_judgments.jsonl`. Running `git add .` would push rJokes and transcripts to a public repo. Add them one file at
  a time, or add those paths to `.gitignore`.
- **`data/DPO_set/data/` is old.** Its settings files differ from the current ones in `data/`, so trust the top-level
  files.
- **The room labels hardly vary.** 85 to 96% of rows share the same venue, energy or age, so they say little
  ([status](../docs/status.md)).
- **The score is not funniness.** It is about the log of Reddit upvotes. The same joke posted twice often gets about
  7 times more upvotes on one post than the other ([rJokes wiki](../docs/wiki/rjokes-dataset.md)).
- **The safety flags miss things.** They are an AI's guess. Offensive jokes still get through with the filter on.
