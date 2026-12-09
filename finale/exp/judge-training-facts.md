# Facts for planning SFT/DPO training of Qwen2.5-72B as the joke judge

Collected Dec 8, 2026. Facts only; anything not found is marked NOT FOUND.

## 1. Datasets with human votes

| Dataset | Where | Size | Vote field | License notes |
|---|---|---|---|---|
| rJokes (processed) | Laptop: `data/DPO_set/data/processed/rjokes/` (not in git) | Jokes: train 323,573, dev 39,764, test 39,644 | `score`: integer 0–11, log-scaled Reddit upvotes; also `pct`, `score_spread` | Reddit terms: local use only, never redistribute (`docs/data-sources.md`) |
| rJokes judge pairs | Laptop: same folder; cluster: `/scratch/tingyu.z/dpo/` | train 91,522, dev 10,872, test 10,636 pairs | `chosen` / `rejected` = "A" / "B"; prompt "Which joke is funnier? Joke A … Joke B … Answer with A or B." | Same as rJokes |
| rJokes raw | `data/DPO_set/data/external/rJokesData/` | **NOT FOUND**: the clone is there, its `data/` folder is empty | — | — |
| The user's 120 ranked pairs (Exp 36/37 teach and test sets) | **NOT FOUND** on the laptop or the cluster (`~/humor-me/data/dpo/` on the cluster is empty) | 120 pairs | the user's pick | — |
| SemEval 2026 MWAHAHA | Cluster: `~/humorgen/external/semeval/` | 1,200 training prompts, test prompts, baseline jokes | **No votes** in the downloaded files (prompts and baselines only) | NOT FOUND |
| Oogiri-GO | **NOT FOUND** | — | — | — |
| SemEval 2021 Task 7 (HaHackathon) | **NOT FOUND** | — | — | — |
| Judge-redo blind vote form | `data/judge_redo/form.gs` (laptop) | 150 pairs in 3 parts | Joke A / Joke B / Both equal | — |

Earlier judge training: `data/models/dpo_judge_v1` is a LoRA (r 16, alpha 32, all attention and MLP layers) on
Qwen2.5-7B-Instruct, trained with DPO. Its log (`data/DPO_set/results/dpo_judge.11878130.out`) shows 1,998 train and
199 dev records, 0.32 epochs, reward accuracy 0.44–0.54.

## 2. Training code for the writer (`~/humorgen/train/` on the cluster, no git)

| Item | SFT (`sft.py`) | DPO (`dpo.py`) |
|---|---|---|
| Framework | Hugging Face `Trainer` + PEFT (custom weighted loss, also used for O-GRPO) | TRL `DPOTrainer` + PEFT |
| LoRA | r 16, alpha 16, dropout 0, all linear layers | Same |
| Max length | 1,024 tokens | 1,024 (TRL 1.x has no separate prompt limit) |
| Loss on the answer only | Yes: prompt tokens labelled -100 | DPO compares chosen vs rejected answers |
| Learning rate | 2e-4, linear, 3 epochs, warmup 0.03 | 5e-7 constant, 5 epochs, warmup 0.1, beta 0.1 |
| Batch | global 16, bf16, gradient checkpointing, early stopping (patience 2) | Same |
| Precision of the base | bf16 full weights | bf16 full weights |

Installed in the cluster venv (`/scratch/tingyu.z/humorgen/venv`): torch 2.13.0+cu129, transformers 5.19.0,
trl 1.19.0, peft 0.22.0, datasets 5.2.0, accelerate 1.16.0, vllm 0.32.0, compressed-tensors 0.17.0.
**Not installed: bitsandbytes (so no QLoRA), unsloth, deepspeed.**

## 3. Qwen2.5-72B weights on the cluster

- Only `RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic` (71 GB, 16 files, `quant_method: compressed-tensors`).
- **No BF16 copy.** `Qwen/Qwen2.5-72B-Instruct` in BF16 would be about 145 GB to download.

## 4. The judge prompt (`~/humorgen/train/judge.py`, copied in `judge_redo/openrouter_judge.py`)

- `JUDGE_SYSTEM`: "You are an expert comedy judge with a great sense of humor."
- `JUDGE_USER`: "{context}\n\nJoke A: {a}\n\nJoke B: {b}\n\nWhich joke is funnier? Judge only how funny it is:
  surprise, punchline, wit. Do not reward length. Answer with a single letter: A, B, or T for a tie."
- `context_of`: one line per prompt kind (headline, word pair, HTB prompt, robot line with premise, bit so far and
  role, whole robot bit). Exact text in `judge_redo/openrouter_judge.py`.
- **Parsing:** temperature 0, one output token, top 20 log-probabilities. The probabilities of the tokens "A", " A",
  "B", " B", "T", " T" are summed per letter and renormalized; the largest wins. No letter in the top 20 → tie.
  The OpenRouter version does the same from the top 5 (case and spaces ignored); without log-probabilities it uses
  the answer letter.

## 5. Cluster limits (Northeastern Explorer)

| Item | Value |
|---|---|
| GPUs per job | 1 (`gpu` and `gpu-interactive` queues, `QOSMaxGRESPerJob`) |
| GPUs per user at once | 4 (`gpu`); jobs running 4, queued 8. `gpu-interactive`: 2 running, 4 queued |
| Max job time | 8 h (`gpu`), 2 h (`gpu-interactive`) |
| GPU types | H200 (141 GB), A100 (80 GB on nodes tagged `a100@80g`; other A100 nodes untagged: size NOT FOUND), V100 (32 GB SXM2; PCIe NOT FOUND), T4 (16 GB), P100 (course queue) |
| Multi-GPU queue | `multigpu`: V100 only; our account has no access to it (only the `normal` association) |
| `/scratch` quota | **NOT FOUND** (no quota tool on the login node). The shared `/scratch` is 1.5 PB, 93% full, 118 TB free |
| Current usage | **NOT FOUND** (`du` on the project folder timed out). Known: Qwen2.5-72B FP8 71 GB |
| Queue wait | Recently long: jobs submitted Dec 6 had not started by Dec 8; A100 jobs failed at start with "CUDA driver initialization failed" |

## 6. Human vote form

Not sent. 0 votes (`data/judge_redo/votes/` doesn't exist).

## 7. Deadline

CS 5180 (RL course) final project: demo Dec 8, 2026; **final presentation (≤ 15 min, team) and final report due
Dec 14, 2026** (`README.md`, `docs/status.md`, `docs/roadmap.md`).
