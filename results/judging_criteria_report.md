# Judging criteria report

Thresholds were fixed before any result. Every check is listed, pass or fail. NOT RUN means its inputs are missing.

## 1. Summary

| ID | Judge | Value | 95% CI | n | Threshold | Status | Note |
|---|---|---|---|---|---|---|---|
| J1 | Llama-3.3-70B | — | — | — | ≥ 0.80 | NOT RUN | judge has not run yet (job waiting in the Explorer queue) |
| J2 | Llama-3.3-70B | — | — | — | 0.40–0.60 | NOT RUN | judge has not run yet (job waiting in the Explorer queue) |
| J3 | Llama-3.3-70B | — | — | — | ≤ 0.50 | NOT RUN | judge has not run yet (job waiting in the Explorer queue) |
| J4 | Llama-3.3-70B | — | — | — | ≥ 0.57 | NOT RUN | judge has not run yet (job waiting in the Explorer queue) |
| J6 | Llama-3.3-70B | — | — | — | |diff| ≤ 0.05 | NOT RUN | judge has not run yet (job waiting in the Explorer queue) |
| J1 | Qwen2.5-72B | — | — | — | ≥ 0.80 | NOT RUN | judge has not run yet (job waiting in the Explorer queue) |
| J2 | Qwen2.5-72B | — | — | — | 0.40–0.60 | NOT RUN | judge has not run yet (job waiting in the Explorer queue) |
| J3 | Qwen2.5-72B | — | — | — | ≤ 0.50 | NOT RUN | judge has not run yet (job waiting in the Explorer queue) |
| J4 | Qwen2.5-72B | — | — | — | ≥ 0.57 | NOT RUN | judge has not run yet (job waiting in the Explorer queue) |
| J6 | Qwen2.5-72B | — | — | — | |diff| ≤ 0.05 | NOT RUN | judge has not run yet (job waiting in the Explorer queue) |
| J1 | Qwen3-235B | — | — | — | ≥ 0.80 | NOT RUN | needs two GPUs in one job; the account's GPU queue allows one, and the multi-GPU queue has only V100s (too little memory, no FP8) |
| J2 | Qwen3-235B | — | — | — | 0.40–0.60 | NOT RUN | needs two GPUs in one job; the account's GPU queue allows one, and the multi-GPU queue has only V100s (too little memory, no FP8) |
| J3 | Qwen3-235B | — | — | — | ≤ 0.50 | NOT RUN | needs two GPUs in one job; the account's GPU queue allows one, and the multi-GPU queue has only V100s (too little memory, no FP8) |
| J4 | Qwen3-235B | — | — | — | ≥ 0.57 | NOT RUN | needs two GPUs in one job; the account's GPU queue allows one, and the multi-GPU queue has only V100s (too little memory, no FP8) |
| J6 | Qwen3-235B | — | — | — | |diff| ≤ 0.05 | NOT RUN | needs two GPUs in one job; the account's GPU queue allows one, and the multi-GPU queue has only V100s (too little memory, no FP8) |
| J1 | Qwen3-Next-80B | — | — | — | ≥ 0.80 | NOT RUN | judge has not run yet (job waiting in the Explorer queue) |
| J2 | Qwen3-Next-80B | — | — | — | 0.40–0.60 | NOT RUN | judge has not run yet (job waiting in the Explorer queue) |
| J3 | Qwen3-Next-80B | — | — | — | ≤ 0.50 | NOT RUN | judge has not run yet (job waiting in the Explorer queue) |
| J4 | Qwen3-Next-80B | — | — | — | ≥ 0.57 | NOT RUN | judge has not run yet (job waiting in the Explorer queue) |
| J6 | Qwen3-Next-80B | — | — | — | |diff| ≤ 0.05 | NOT RUN | judge has not run yet (job waiting in the Explorer queue) |
| J1 | Qwen2.5-32B | — | — | — | ≥ 0.80 | NOT RUN | judge has not run yet (job waiting in the Explorer queue) |
| J2 | Qwen2.5-32B | — | — | — | 0.40–0.60 | NOT RUN | judge has not run yet (job waiting in the Explorer queue) |
| J3 | Qwen2.5-32B | — | — | — | ≤ 0.50 | NOT RUN | judge has not run yet (job waiting in the Explorer queue) |
| J4 | Qwen2.5-32B | — | — | — | ≥ 0.57 | NOT RUN | judge has not run yet (job waiting in the Explorer queue) |
| J6 | Qwen2.5-32B | — | — | — | |diff| ≤ 0.05 | NOT RUN | judge has not run yet (job waiting in the Explorer queue) |
| J5 | people | — | — | 0 | report only | NOT RUN | no human votes yet (data/judge_redo/votes/ is empty) |
| K1 | — | — | — | — | mean τ ≥ 0.50 | NOT RUN | needs a chosen training and evaluation judge first |
| K2 | — | — | — | — | τ ≥ 0.80 | NOT RUN | needs a chosen training and evaluation judge first |
| P1 | — | 0.067 | — | 630954 | τ > 0 | PASS | current training judge (Llama-3.3-70B); win rates: {'observer': 0.59, 'cynic': 0.541, 'absurdist': 0.532, 'neurotic': 0.462, 'wordsmith': 0.445, 'optimist': 0.429} |
| P2 | — | — | — | — | SFT and DPO CIs overlap; both above O-GRPO | NOT RUN | needs the evaluation judge, which isn't chosen yet (the paper's models are downloaded on Explorer: Jayi2424/HumorGen_SFT_7B, _DPO_7B, _GRPO_7B) |
| P3 | — | {"frac_negative": 0.489, "median": 0.029, "mean_skewness": -0.102, "mean_elo_spread": 1605.6, "median_elo_spread": 1608.2, "prompts": 2630, "candidates": 63106} | — | — | paper: {'frac_negative': 0.505, 'median': -0.479, 'elo_spread': 107} | REPORT | report only: no pass mark was set; Elo from the current training judge (Llama-3.3-70B) |
| M1 | — | — | — | — | no trained model worse than base on pass rate or broken outputs | NOT RUN | run only after Parts 1–2 pass and the models are retrained with the chosen training judge |
| M2 | — | — | — | — | a trained model's CI entirely above base's | NOT RUN | same |
| M3 | — | — | — | — | one-sided binomial p < 0.05 | NOT RUN | same, and needs a blind human vote |
| M4 | — | — | — | — | report only | NOT RUN | same, and needs live shows |

**Totals:** NOT RUN 32, PASS 1, REPORT 1.

## 2. Chosen judges

- Training judge: **none**
- Evaluation judge: **none**
- Reason: the paper's judges (Llama-3.3-70B trains, Qwen2.5-72B evaluates) are not cleared (Llama-3.3-70B not passed: J1, J2, J3, J4, J6; Qwen2.5-72B not passed: J1, J2, J3, J4); stop before re-ranking

## 3. Failed checks and likely cause

- None.

## 4. Counts used

- Pairs: 200 (150 shown to people). Voters: 0. Votes: 0.
- Pairs with a human majority: 0; left out: none (no votes).
- Llama-3.3-70B: not run (judge has not run yet (job waiting in the Explorer queue)).
- Qwen2.5-72B: not run (judge has not run yet (job waiting in the Explorer queue)).
- Qwen3-235B: not run (needs two GPUs in one job; the account's GPU queue allows one, and the multi-GPU queue has only V100s (too little memory, no FP8)).
- Qwen3-Next-80B: not run (judge has not run yet (job waiting in the Explorer queue)).
- Qwen2.5-32B: not run (judge has not run yet (job waiting in the Explorer queue)).
- P3: 2630 prompts, 63106 candidates.
