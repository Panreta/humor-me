# How to use the DPO joke judge

The judge reads two jokes and says which one is funnier. It is the model trained in Exp 17: Qwen2.5-7B-Instruct plus a
DPO-trained LoRA adapter, taught on rJokes upvote pairs. On 5,318 held-out test pairs it picked the higher-upvoted
joke 69.5% of the time (untrained: 52.7%).

## What you need

| Item | Where | Size |
|---|---|---|
| Base model `Qwen/Qwen2.5-7B-Instruct` | Hugging Face cache, `~/.cache/huggingface/hub/` | 14 GB |
| DPO adapter | `data/models/dpo_judge_v1/` | 169 MB |
| Script | `scripts/judge_two.py` | small |
| Memory | Mac with Apple Silicon, 32 GB is enough | about 16 GB used |
| Python packages | `torch`, `transformers`, `peft` (`uv` fetches them) | about 1 GB |

The base model and adapter are already on this laptop. If the base model is missing, the first run downloads it.

### Get the adapter on another computer

The adapter is too big for the repo (GitHub's limit is 100 MB per file), so it is attached to the GitHub release
`judge-v1` on `Panreta/humor-me`. From the repo root:

```bash
gh release download judge-v1 --repo Panreta/humor-me --pattern dpo_judge_v1.zip && unzip dpo_judge_v1.zip -d data/models
```

| Part | What it does |
|---|---|
| `gh` | GitHub's command-line tool (`brew install gh`, then `gh auth login` once) |
| `release download` | Downloads files attached to a release |
| `judge-v1` | The release's name (its tag) |
| `--repo Panreta/humor-me` | The GitHub repo that holds the release |
| `--pattern dpo_judge_v1.zip` | Downloads only this file |
| `&&` | Runs the next command only if the download worked |
| `unzip dpo_judge_v1.zip` | Unpacks the zip file |
| `-d data/models` | Unpacks it into `data/models/`, giving `data/models/dpo_judge_v1/` |

## Scores on the 60 blind pairs (2026-11-29)

`NewlyData/judge_scores/adapter.json` (DPO judge) and `base.json` (untrained) hold one score per record of
`NewlyData/pairs_blind.jsonl`, in file order. `scripts/score_pairs.py` made them. Comparing against the human votes
is the teammate's step.

| Measure | Untrained | DPO judge |
|---|---|---|
| Pairs with the same pick in both orders | 19 of 60 | 38 of 60 |
| Share of answers that are "A" (fair is 50%) | 82.5% | 65% |

## Run it

Run every command from the repo root (`humor-me/`).

### Judge one pair

```bash
uv run --with torch --with transformers --with peft python scripts/judge_two.py "first joke" "second joke"
```

How it works, word by word:

| Part | What it does |
|---|---|
| `uv` | A Python package and environment tool, installed with Homebrew |
| `run` | Tells `uv` to run a command inside a temporary Python environment |
| `--with torch` | Adds PyTorch to that environment; it runs the model's math on the Mac's GPU |
| `--with transformers` | Adds Hugging Face Transformers; it loads Qwen and its tokenizer |
| `--with peft` | Adds PEFT; it attaches the DPO LoRA adapter to the base model |
| `python` | Starts Python inside that environment |
| `scripts/judge_two.py` | The script to run: it loads the judge and compares the jokes |
| `"first joke"` | Joke 1. The quotes keep the whole joke as one input, spaces and all |
| `"second joke"` | Joke 2, in quotes for the same reason |

`uv` caches the packages after the first run, so later runs start faster.

### Judge many pairs in one session

The model then loads only once.

```bash
uv run --with torch --with transformers --with peft python scripts/judge_two.py
```

How it works, word by word:

| Part | What it does |
|---|---|
| `uv run --with torch --with transformers --with peft python` | Same as above: a Python with the three packages it needs |
| `scripts/judge_two.py` | The same script |
| (no jokes given) | With no jokes after the script name, it starts interactive mode and asks you for them |

Type joke 1, press Enter, type joke 2, press Enter. Press Enter on an empty line to quit.

### Optional flags

| Flag | Default | Use it to |
|---|---|---|
| `--adapter` | `data/models/dpo_judge_v1` | try a different trained adapter |
| `--base` | `Qwen/Qwen2.5-7B-Instruct` | point at a local copy of the base model |

Example with a flag:

```bash
uv run --with torch --with transformers --with peft python scripts/judge_two.py --adapter data/models/my_new_adapter "first joke" "second joke"
```

| Part | What it does |
|---|---|
| `uv run --with torch --with transformers --with peft python scripts/judge_two.py` | Same as above |
| `--adapter` | Says the next word is the adapter folder to load |
| `data/models/my_new_adapter` | The folder holding the other adapter (an example name) |
| `"first joke" "second joke"` | The two jokes to compare |

### Stay offline

Once the base model is cached, you can stop the script from checking Hugging Face online:

```bash
HF_HUB_OFFLINE=1 uv run --with torch --with transformers --with peft python scripts/judge_two.py "first joke" "second joke"
```

| Part | What it does |
|---|---|
| `HF_HUB_OFFLINE=1` | Sets a setting for this one command only; `1` means "don't contact the Hugging Face website, use the local cache" |
| the rest | Same as the one-pair command |

## Read the output

```
Funnier: joke 1   P(joke 1 funnier) = 0.812   same answer in both orders: yes
```

| Field | Meaning |
|---|---|
| Funnier | The judge's pick |
| P(joke 1 funnier) | How sure it is, from 0 to 1. Near 0.5 means it can't tell |
| Same answer in both orders | It asks twice, swapping which joke is shown first. "no" means the order swayed it, so treat the pick as weak |

## How it decides

1. It shows the model the prompt `Which joke is funnier? Joke A: ... Joke B: ... Answer with A or B.`, the same
   prompt as Exp 17.
2. It reads the model's chance of answering A versus B. It doesn't generate any text.
3. It asks again with the jokes swapped and averages the two answers.

## Testing it against your own taste

This is the check my teammate asked for.

1. Collect pairs of jokes our writer generated.
2. Vote on each pair yourself before running the judge, so its answer can't sway you.
3. Run every pair through the judge.
4. Keep only the pairs where it gives the same answer in both orders.
5. Count how often it picks your joke. Report the share with a 95% interval.

To pass, the low end of that interval must be above 50% (the D-121 bar). Claude Haiku scored 52% and Opus 47% on
the same kind of test, and neither passed.

## Limits

- It learned Reddit upvotes, not a live audience's laughs.
- It has only been tested on single rJokes jokes, never on our writer's bits.
- Longer jokes may win because they are longer, so compare lengths when you report results.
