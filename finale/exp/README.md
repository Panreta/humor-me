# Final experiment: choosing the joke judge

**Main result: the judge is Qwen2.5-72B-Instruct.** It is the only tested judge that keeps its pick when the two jokes
swap places and doesn't favor either position. **Next, and the only remaining work: train this model as a judge with
SFT and DPO.** The training plan is still to be written; the facts it needs are in
[judge-training-facts.md](judge-training-facts.md).

## Why

- The writer is trained on jokes ranked by a judge: a model that sees two jokes and says which is funnier.
- We follow the HumorGen paper (Ajayi & Mitra 2026, App. B): it ranks its training jokes with Llama-3.3-70B and checks
  the ranking with Qwen2.5-72B.
- Before trusting a judge, we tested it against fixed checks.

## Setup

- **Pairs:** 200 pairs of jokes, each from a different prompt's pool of 24 candidates (100 SemEval headlines and word
  pairs, 50 robot openers, 50 robot tags or closers). The two jokes are picked at random, not by any judge's ranking.
  Both pass the show's safety rules. Half the pairs mix the two writer models (Qwen2.5-32B and Qwen3-Next-80B).
  Code: `judge_redo/make_pairs.py`.
- **Judging:** every pair shown twice, once in each order, so 400 calls per judge. Same judge prompt as the cluster's
  ranking run, temperature 0, answers A / B / tie. Code: `judge_redo/openrouter_judge.py` (OpenRouter, hosted FP8
  copies) and `judge_redo/tryout.sh` (the Northeastern cluster).
- **Checks and pass marks, fixed before any result** (`judge_redo/criteria.py`, tested in `tests/test_judging_criteria.py`):

  | Check | Pass mark |
  |---|---|
  | J1: picks the same joke in both orders | at least 80% of pairs |
  | J2: picks the joke shown second | 40–60% of answers |
  | J3: picks the longer joke where people picked the shorter | at most 50% (needs votes) |
  | J4: agrees with the people's majority | at least 57% (needs votes) |
  | J6: favors jokes from its own model family, compared with Llama | within 5 points |

## Results (Dec 8, 2026)

| Check | Llama-3.3-70B | **Qwen2.5-72B** | Qwen3-Next-80B |
|---|---|---|---|
| J1 (≥ 80%) | 58.5% (51.5–65.5%), fail | **83.0% (77.5–88.0%), pass** | 52.5% (45.0–60.0%), fail |
| J2 (40–60%) | 69.8%, fail | **53.5%, pass** | 73.8%, fail |
| J6 (within 5 points) | pass (no Llama-written jokes) | **pass (0 points)** | pass (0.5 points) |
| J3, J4 | not run: no votes | not run | not run |
| For reference: picks the longer joke | 56% | 71% | 52% |

Ranges in brackets are 95% ranges over pairs. Full table: [results/judging_criteria_report.md](results/judging_criteria_report.md).

- **The cluster agrees with OpenRouter.** The cluster's own Llama copy, the one that ranked the training jokes, gave
  the same answer as OpenRouter's on 392 of 400 calls.
- **Not tested:** Qwen3-235B needs two GPUs in one job, and our account allows one. Qwen2.5-32B isn't on OpenRouter
  and was still waiting in the cluster queue.
- **Cost:** $0.06 on OpenRouter.

## What it means

1. **The paper's main judge fails the order checks.** Llama changes its pick in about 4 of 10 pairs just because the
   order flips, and it favors the joke shown second.
2. **Qwen2.5-72B, the paper's second judge, passes them.** So it becomes our judge.
3. **One open risk:** Qwen2.5-72B picks the longer joke 71% of the time. Whether that disagrees with people needs the
   human votes (J3, J4). The 150-pair blind form is built (`judge_redo/make_form.py`) but not yet sent.
4. **The Qwen2.5-72B answers came without probabilities.** OpenRouter's only provider for it doesn't return them, so
   the answer letter alone decided. That doesn't affect J1, J2 or J6.

## Next: train Qwen2.5-72B as the judge with SFT and DPO

To be planned. The facts for the plan (data with human votes, training code, weights, cluster limits, deadline) are in
[judge-training-facts.md](judge-training-facts.md).

## How to rerun

```
backend/.venv/bin/python -m judge_redo.make_pairs                        # the 200 pairs (data/judge_redo/, not in git)
python3 -m judge_redo.openrouter_judge run --judge qwen72 --yes          # needs OPENROUTER_API_KEY in backend/.env
python3 -m judge_redo.criteria                                           # -> results/judging_criteria_report.md
```
