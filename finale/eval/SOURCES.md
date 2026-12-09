# Sources for 4.6 Evaluation

Every step, from the trained models to Table 2, with its code, command and files. "Cluster" is Northeastern's
Explorer (`tingyu.z`). Cluster code is in `~/humorgen/train/` (no git); cluster data is in
`/scratch/tingyu.z/humorgen/` (written `$H` below). Commands are copied from the job logs in `~/humorgen/logs/`.

## 1. The nine models

| Name in the data | Model | Where it comes from |
|---|---|---|
| `base` | Qwen2.5-7B-Instruct, untrained | Hugging Face `Qwen/Qwen2.5-7B-Instruct` |
| `ours_sft` | Our SFT | `$H/runs/sft/merged`, trained by `python -m train.sft --data $H/data/sets/sft --out $H/runs/sft` |
| `ours_dpo` | Our DPO, from our SFT | `$H/runs/dpo/merged`, `python -m train.dpo --data $H/data/sets/dpo --base $H/runs/sft/merged --out $H/runs/dpo` |
| `ours_grpo` | Our O-GRPO, from our SFT | `$H/runs/grpo/merged`, `python -m train.sft --data $H/data/sets/grpo --weighted --base $H/runs/sft/merged --out $H/runs/grpo --lr 1e-6 --scheduler constant_with_warmup --epochs 5 --warmup_steps 10 --weight_decay 0` |
| `paper_sft`, `paper_dpo`, `paper_grpo` | HumorGen's released models | Base Qwen2.5-7B-Instruct with the LoRA adapters `Jayi2424/HumorGen_SFT_7B`, `_DPO_7B`, `_GRPO_7B` |
| `qwen32` | Qwen2.5-32B-Instruct, a writer of our training jokes | Hugging Face `Qwen/Qwen2.5-32B-Instruct` |
| `qwen80n` | Qwen3-Next-80B-A3B-Instruct, the other writer | Hugging Face `Qwen/Qwen3-Next-80B-A3B-Instruct-FP8` |

- **Training recipe** (paper §4, Table 19; `train/sft.py`, `train/dpo.py`): LoRA r 16, alpha 16, all linear layers,
  bf16, max length 1,024, global batch 16, early stopping. SFT: lr 2e-4, 3 epochs. DPO: lr 5e-7, 5 epochs, beta 0.1.
  O-GRPO: weighted SFT, lr 1e-6, 5 epochs.
- **Training data** (`$H/data/sets/`, built by `train/build_datasets.py`): 24 candidate jokes per prompt for 2,630
  prompts, ranked by Llama-3.3-70B (725,601 pairwise matches, `$H/data/matches/s1_*`, `s2_*`).
  SFT: top 10 per prompt (24,890 train + 1,410 held out). DPO: 13,804 + 774 pairs. O-GRPO: all candidates, weighted.
- **"Qwen3-Next-80B wrote 77% of our SFT training jokes":** counted from `$H/data/sets/ranked.jsonl` (the top 10 of
  each prompt: 20,335 from Qwen3-Next-80B, 5,965 from Qwen2.5-32B; the full pool is split evenly).

## 2. The jokes being judged

- **Prompts:** `$H/data/prompts/htb.jsonl` (400, Humor Transfer Bench) and `semeval_test50.jsonl` (the first 50 English
  SemEval 2026 MWAHAHA test headlines), built by `train/build_prompts.py` from downloads in `~/humorgen/external/`.
- **Generation** (`train/eval_generate.py`; temperature 0.9, top-p 0.95, max 300 tokens, seed 0; one joke per prompt,
  plain format, no persona, as in paper §5.4). For example:

  ```
  python -m train.eval_generate --name ours_dpo --model $H/runs/dpo/merged \
    --prompts $H/data/prompts/htb.jsonl $H/data/prompts/semeval_test50.jsonl --out $H/data/eval/gen
  python -m train.eval_generate --name paper_dpo --model Qwen/Qwen2.5-7B-Instruct --lora Jayi2424/HumorGen_DPO_7B \
    --prompts $H/data/prompts/htb.jsonl $H/data/prompts/semeval_test50.jsonl --out $H/data/eval/gen
  ```

  The same for the other seven names. Output: `$H/data/eval/gen/<name>.jsonl`, 450 rows each.
- **Words per joke:** the joke text split on spaces.

## 3. The judging

- **Judge code:** `train/judge.py`. Same prompt for every judge, temperature 0, one output token; the A / B / T answer
  is read from the first token's log-probabilities. The prompt is copied in `judge_redo/openrouter_judge.py`.
- **Commands** (sharded over 3 GPU jobs, i = 0, 1, 2):

  ```
  python -m train.judge --model RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic --judge qwen72 \
    --prompts $H/data/prompts/htb.jsonl $H/data/prompts/semeval_test50.jsonl \
    --cands $H/data/eval/gen/[a-z]*[a-z0-9].jsonl --both_orders --shard i --nshards 3 --out $H/data/matches/eval_qwen72_i.jsonl
  python -m train.judge --model RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic --judge llama70 ... --out $H/data/matches/eval_llama70_i.jsonl
  ```

- **Output:** 32,400 calls per judge (16,200 pairs × 2 orders), `$H/data/matches/eval_{qwen72,llama70}_{0,1,2}.jsonl`.
- **On the laptop:** copied to `data/ogrpo/` (not in git) with the command in `OGRPO/README.md`, section 4.
- **Why Qwen2.5-72B:** the judge tryout in [../exp/README.md](../exp/README.md): 200 pairs, both orders. Qwen2.5-72B
  picked the same joke in both orders in 83.0% of pairs (pass mark 80%); Llama-3.3-70B 58.5%, Qwen3-Next-80B 52.5%.

## 4. The analysis (Table 2)

- **Code:** `judge_redo/length_check.py`; CPU only, no judge calls; about 4 seconds.
- **Command:** `python -m judge_redo.length_check` (needs numpy) → `results/judge_redo/length_check.md` and `.json`,
  copied here to `results/`.
- **Combining orders:** both orders pick the same joke = 1 win; they disagree or either is a tie = 0.5 each.
- **Bradley–Terry** (*Original*, *Length-matched*, *Llama*): the MM algorithm (Hunter, 2004) with a prior of 0.01
  wins per pair, as the cluster's `train/bt.py`; Elo scale `1000 + 400·log10(strength)`, centred on 1000.
- **Length-matched:** only pairs whose jokes differ by at most 5 words; 2,845 pairs. Counts per model pair are in
  `results/length_check.md`.
- **Length-adjusted:** maximum likelihood for $\sigma(s_i - s_j + \gamma(L_i - L_j))$ with fractional wins, all $s$
  and one $\gamma$ fitted together by Newton's method; scores converted to Elo by $1000 + (400/\ln 10)\,s$.
- **Intervals:** 1,000 bootstrap resamples of the 450 prompts, seed 0 (numpy `default_rng`), 2.5th and 97.5th
  percentiles. "Clearly separated" = the two intervals don't overlap.
- **Kendall's τ:** over the nine models' point scores, Llama against Qwen2.5-72B (*Original*): 32 pairs in the same
  order, 4 reversed, τ = (32 − 4) / 36 = 0.78.

## 5. Known limits

- The judges see compressed (FP8) copies of Qwen2.5-72B and Llama-3.3-70B.
- Ratings describe AI judges' taste, not people's. The blind human vote (150 pairs, `judge_redo/make_form.py`) has not
  been run.
- Some model pairs have few length-matched pairs (base vs ours_dpo: 14).
- Our training differs from the paper in its writer models (Qwen2.5-32B and Qwen3-Next-80B) and in the DPO rule for
  robot prompts (`../exp/judge-training-facts.md`).
