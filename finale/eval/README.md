# 4.6 Evaluation

Where every number comes from: [SOURCES.md](SOURCES.md). Numbers: [results/length_check.md](results/length_check.md)
and [results/length_check.json](results/length_check.json).

## Trial 1: Pairwise leaderboard

**Used:** Qwen2.5-72B-Instruct as the judge, the only one of the three judges we tested that passed our order checks
([../exp/README.md](../exp/README.md)). Nine models:

- the untrained base (Qwen2.5-7B-Instruct);
- our SFT, DPO and O-GRPO models, trained on Qwen2.5-7B-Instruct with the HumorGen recipe;
- the three models released by HumorGen (Ajayi & Mitra, 2026);
- the two writer models that produced our training jokes (Qwen2.5-32B-Instruct and Qwen3-Next-80B-A3B-Instruct).

**Procedure:** each model wrote one joke for each of 450 prompts (400 from the Humor Transfer Bench and 50 SemEval test
headlines). For every prompt, the judge compared all 36 model pairs, each in both orders, giving 16,200 judged pairs.
A pair counts as a win when both orders pick the same joke, and as half a win for each side otherwise (2,517 pairs, 15.5%).

**Metric:** Bradley–Terry ratings on the Elo scale, with 95% intervals from 1,000 bootstrap resamples of prompts (fixed
seed). Two models differ clearly when their intervals do not overlap.

**Result:** 31 of the 36 model pairs are clearly separated (Table 2, *Original*).

- Every trained model clearly outranks the base.
- Our DPO model ranks first, and our SFT and O-GRPO models are indistinguishable.
- All three of our models clearly outrank all three released HumorGen models.
- Among the released models, SFT and DPO are indistinguishable, as the paper reports.

## Trial 2: Controlling for joke length

**Used:** the same 16,200 judged pairs; no new judge calls.

**Procedure:**

- (a) a length-matched leaderboard, using only pairs whose two jokes differ by at most five words (2,845 pairs);
- (b) a Bradley–Terry model with a length term,

$$
P(i \succ j) = \sigma\big(s_i - s_j + \gamma\,(L_i - L_j)\big),
$$

where $L$ is the joke's word count and $\gamma$ is fitted jointly with the model strengths $s$.

**Metric:** the same ratings and intervals as Trial 1, plus the fitted $\gamma$.

**Result:**

- The judge strongly prefers longer jokes: $\gamma = 0.049$ per word (95% interval 0.045–0.054), so a joke ten words
  longer gains about 0.5 in log-odds of winning.
- Our DPO model writes the longest jokes (61.4 words on average) and loses most of its lead. After adjustment it ties
  Qwen3-Next-80B (25.9 words), which wrote 77% of our SFT training jokes; in the length-matched comparison,
  Qwen3-Next-80B is clearly ahead.
- Our DPO model remains clearly above our SFT and O-GRPO models, which stay indistinguishable.
- Our three models still clearly outrank the three released ones.
- In the length-matched comparison, the released HumorGen models are no longer clearly separated from the base,
  although few pairs remain for some model combinations.

## Trial 3: A second judge

**Used:** Llama-3.3-70B-Instruct on the same 16,200 pairs, with both orders combined as in Trial 1, which cancels its
preference for the second-shown joke.

**Metric:** Kendall's $\tau$ (Kendall, 1938) between the two judges' rankings of the nine models.

**Result:** $\tau = 0.78$: the two judges order 32 of the 36 model pairs the same way (Table 2, *Llama*).

- Llama agrees that every trained model clearly outranks the base, that our three models clearly outrank the three
  released ones, that our DPO model is clearly above our SFT and O-GRPO models, and that those two are
  indistinguishable.
- Llama puts Qwen3-Next-80B clearly first, above our DPO model, as Qwen2.5-72B does once length is controlled
  (Trial 2), not as in its original ranking (Trial 1).
- Unlike the length-matched comparison, Llama clearly separates all three released HumorGen models from the base.

## Table 2

Pairwise leaderboard on 450 prompts. Scores are Bradley–Terry ratings (Elo scale) with 95% bootstrap intervals over
prompts. *Original*, *Length-matched* and *Length-adjusted* use Qwen2.5-72B as the judge; *Llama* uses Llama-3.3-70B.
*Words* is the mean joke length.

| Model | Words | Original | Length-matched | Length-adjusted | Llama |
|---|---|---|---|---|---|
| Ours, DPO | 61.4 | 1322 (1301–1345) | 1167 (1128–1206) | 1202 (1179–1225) | 1204 (1188–1221) |
| Ours, SFT | 48.0 | 1112 (1094–1132) | 1039 (1010–1067) | 1058 (1038–1076) | 1061 (1046–1076) |
| Ours, O-GRPO | 47.7 | 1110 (1090–1131) | 1039 (1008–1070) | 1056 (1036–1075) | 1048 (1032–1064) |
| Qwen3-Next-80B (writer) | 25.9 | 1092 (1076–1108) | 1276 (1241–1311) | 1211 (1190–1231) | 1251 (1234–1267) |
| HumorGen DPO | 45.3 | 974 (957–991) | 895 (865–921) | 910 (891–928) | 930 (915–945) |
| HumorGen SFT | 44.5 | 949 (931–965) | 868 (840–892) | 889 (869–908) | 907 (892–921) |
| HumorGen O-GRPO | 40.3 | 927 (910–946) | 893 (865–918) | 900 (881–918) | 927 (912–944) |
| Qwen2.5-32B (writer) | 19.5 | 795 (777–814) | 974 (947–1005) | 933 (912–954) | 900 (885–915) |
| Qwen2.5-7B (base) | 20.7 | 720 (697–741) | 850 (816–881) | 843 (822–866) | 771 (754–788) |
