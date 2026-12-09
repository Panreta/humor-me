# Data list

Every data file on the laptop, made by `python3 dataviz/list_data.py` on 2026-12-08.
Rows means data rows (a CSV header is not counted). A `.json` file that holds one object counts as 1 row and lists its
top-level keys. Fields in `{}` are the keys inside that field. What each file is for, and the sharing rules: [data-guide.md](data-guide.md).


## Folders

| Folder | Files | Rows in all |
|---|---|---|
| [`NewlyData`](#newlydata) | 2 | 179,924 |
| [`(repo root)`](#repo-root) | 1 | 28 |
| [`data/DPO_set/data/examples`](#datadpo_setdataexamples) | 1 | 8 |
| [`data/DPO_set/data/external/rJokesData/data`](#datadpo_setdataexternalrjokesdatadata) | 6 | 3,135,696 |
| [`data/DPO_set/data/labels`](#datadpo_setdatalabels) | 1 | 105 |
| [`data/DPO_set/data/processed`](#datadpo_setdataprocessed) | 2 | 2 |
| [`data/DPO_set/data/processed/laugh_labeled`](#datadpo_setdataprocessedlaugh_labeled) | 3 | 16,249 |
| [`data/DPO_set/data/processed/rjokes`](#datadpo_setdataprocessedrjokes) | 11 | 636,223 |
| [`data/DPO_set/data/processed/structure_only`](#datadpo_setdataprocessedstructure_only) | 3 | 11,469 |
| [`data/examples`](#dataexamples) | 1 | 8 |
| [`data/judge_redo`](#datajudge_redo) | 9 | 6,062 |
| [`data/labels`](#datalabels) | 1 | 105 |
| [`data/ogrpo`](#dataogrpo) | 8 | 68,400 |
| [`data/ogrpo/gen`](#dataogrpogen) | 15 | 4,410 |
| [`data/processed/rjokes/judge_check`](#dataprocessedrjokesjudge_check) | 4 | 1,730 |
| [`data/sessions`](#datasessions) | 1 | 22 |

## NewlyData

| File | Rows | Fields | What it is |
|---|---|---|---|
| `dpo_state.jsonl` | 89,924 | `id`, `text`, `score`, `pct`, `mode`, `mode2`, `safety{targets_group, about_bodies, sexual, alcohol_drugs, slur}`, `venue`, `energy`, `age` | Jokes with score, mode, safety flags and best room. Input to dataviz/ |
| `state.jsonl` | 90,000 | `id`, `model`, `seed`, `venue`, `energy`, `age` | Best room (venue, energy, age) per joke id, no text |

## (repo root)

| File | Rows | Fields | What it is |
|---|---|---|---|
| `llm_judgments.jsonl` | 28 | `prompt`, `shown_first`, `shown_second`, `answer`, `raw`, `model` | A headline, two punchlines, which one llama3.1:8b picked |

## data/DPO_set/data/examples

| File | Rows | Fields | What it is |
|---|---|---|---|
| `rjokes_hand_check_examples.csv` | 8 | `n`, `joke`, `judge_mode`, `verdict`, `human_mode`, `what_it_shows`, `upvote_pct`, `year`, `id` | Older copy from the cluster |

## data/DPO_set/data/external/rJokesData/data

| File | Rows | Fields | What it is |
|---|---|---|---|
| `dev.tsv.gz` | 43,245 | `no header row, 2 columns: score, joke` | The original rJokes download |
| `fullrjokes.json.gz` | 1,064,928 | `id`, `selftext`, `title`, `downs`, `ups`, `score`, `name`, `created_utc` | The original rJokes download |
| `preprocessed.csv.gz` | 573,449 | `joke`, `body`, `punchline`, `score`, `date` | The original rJokes download |
| `submissions.json.gz` | 1,064,928 | `created_utc`, `id` | The original rJokes download |
| `test.tsv.gz` | 43,245 | `no header row, 2 columns: score, joke` | The original rJokes download |
| `train.tsv.gz` | 345,901 | `no header row, 2 columns: score, joke` | The original rJokes download |

## data/DPO_set/data/labels

| File | Rows | Fields | What it is |
|---|---|---|---|
| `rjokes_hand_check.csv` | 105 | `n`, `id`, `judge_mode`, `judge_mode2`, `judge_flags`, `marked`, `verdict`, `human_mode`, `human_flags` | Older copy from the cluster |

## data/DPO_set/data/processed

| File | Rows | Fields | What it is |
|---|---|---|---|
| `datasets.json` | 1 | `density_threshold_words_per_laugh`, `laugh_labeled`, `structure_only` | Older copy from the cluster |
| `eval_bits.json` | 1 | `set_id`, `lines`, `bits{ref, llm_count, llm, even_baseline}`, `threads{ref, llm_count, llm, even_baseline}`, `callbacks{ref, hyp, precision, recall}` | Older copy from the cluster |

## data/DPO_set/data/processed/laugh_labeled

| File | Rows | Fields | What it is |
|---|---|---|---|
| `beats.jsonl` | 2,659 | `set_id`, `span`, `text`, `words`, `label`, `flags`, `reaction`, `interrupt`, `split`, `act_outs`, `song`, `rel_pos`, `beat_idx` | Transcripts split into lines, beats and bits with laugh marks |
| `bits.jsonl` | 195 | `set_id`, `bit_idx`, `thread_idx`, `continues`, `start_line`, `end_line`, `n_lines`, `words`, `position`, `type`, `mode`, `techniques`, `premise`, `hook`, `callback_to`, `laugh_lines`, `max_level`, `laugh_rate` | Transcripts split into lines, beats and bits with laugh marks |
| `lines.jsonl` | 13,395 | `set_id`, `beat_idx`, `span`, `text`, `words`, `label`, `flags`, `interrupt`, `context`, `rel_pos`, `line_idx` | Transcripts split into lines, beats and bits with laugh marks |

## data/DPO_set/data/processed/rjokes

| File | Rows | Fields | What it is |
|---|---|---|---|
| `dev.jsonl` | 39,764 | `id`, `split`, `text`, `score`, `pct`, `year`, `n_words`, `n_posts`, `score_spread`, `flags` | rJokes dev split |
| `dpo_dev.jsonl` | 10,872 | `prompt`, `chosen`, `rejected` | Judge training pairs: chosen and rejected joke |
| `dpo_test.jsonl` | 10,636 | `prompt`, `chosen`, `rejected` | Judge training pairs: chosen and rejected joke |
| `dpo_train.jsonl` | 91,522 | `prompt`, `chosen`, `rejected` | Judge training pairs: chosen and rejected joke |
| `hand_check.csv` | 106 | `no header row, 9 columns` | Hand check sheet (Exp 9) |
| `hand_check_with_text.csv` | 105 | `n`, `joke`, `judge_mode`, `judge_mode2`, `verdict`, `human_mode`, `judge_flags`, `human_flags`, `notes`, `upvote_pct`, `year`, `id` | Hand check sheet (Exp 9) |
| `modes.jsonl` | 90,000 | `id`, `score`, `pct`, `model`, `seed`, `mode`, `mode2`, `safety{targets_group, about_bodies, sexual, alcohol_drugs, slur}` | 90k jokes with mode and safety labels |
| `modes_30k.jsonl` | 30,000 | `id`, `score`, `pct`, `model`, `seed`, `mode`, `mode2`, `safety{targets_group, about_bodies, sexual, alcohol_drugs, slur}` | Older 30k copy of modes.jsonl |
| `stats.json` | 1 | `rows_in`, `after_dedupe`, `after_length`, `no_year`, `per_split`, `flag_rate`, `unflagged_rate`, `score_hist`, `reposted`, `repost_spread_median` | Older copy from the cluster |
| `test.jsonl` | 39,644 | `id`, `split`, `text`, `score`, `pct`, `year`, `n_words`, `n_posts`, `score_spread`, `flags` | rJokes test split |
| `train.jsonl` | 323,573 | `id`, `split`, `text`, `score`, `pct`, `year`, `n_words`, `n_posts`, `score_spread`, `flags` | rJokes training split |

## data/DPO_set/data/processed/structure_only

| File | Rows | Fields | What it is |
|---|---|---|---|
| `beats.jsonl` | 1,058 | `set_id`, `span`, `text`, `words`, `label`, `flags`, `reaction`, `interrupt`, `split`, `act_outs`, `song`, `rel_pos`, `beat_idx` | Transcripts split into lines, beats and bits, no laughs |
| `bits.jsonl` | 0 | none | Transcripts split into lines, beats and bits, no laughs |
| `lines.jsonl` | 10,411 | `set_id`, `beat_idx`, `span`, `text`, `words`, `label`, `flags`, `interrupt`, `context`, `rel_pos`, `line_idx` | Transcripts split into lines, beats and bits, no laughs |

## data/examples

| File | Rows | Fields | What it is |
|---|---|---|---|
| `rjokes_hand_check_examples.csv` | 8 | `n`, `joke`, `judge_mode`, `verdict`, `human_mode`, `what_it_shows`, `upvote_pct`, `year`, `id` | A few quoted example rows for the report |

## data/judge_redo

| File | Rows | Fields | What it is |
|---|---|---|---|
| `form_key.json` | 1 | `part1`, `part2`, `part3` | Answer key for the 3-part Google Form vote (form.gs builds the forms) |
| `pairs.jsonl` | 200 | `pair_id`, `kind`, `human`, `prompt_id`, `item{id, kind, headline}`, `a{cand_id, persona, teacher, joke}`, `b{cand_id, persona, teacher, joke}`, `cross_writer`, `llama_gap`, `words` | 200 joke pairs for the human vote, with how far apart the judge ranked them |
| `ranked.jsonl` | 2,630 | `prompt_id`, `ranked` | Each prompt's 24 candidate jokes ranked by the judge (Elo), with persona and teacher |
| `robot_tags.jsonl` | 715 | `id`, `kind`, `role`, `premise`, `theme`, `lines`, `opener_persona` | Robot bit prompts with premise, theme, lines and opening persona |
| `robot_train.jsonl` | 715 | `id`, `kind`, `role`, `theme`, `premise` | Robot bit prompts for training |
| `semeval_train.jsonl` | 1,200 | `id`, `kind`, `headline` | News headlines used as joke prompts (SemEval) |
| `stats.json` | 1 | `sizes`, `persona_composition`, `grpo_advantage` | Sizes of the SFT, DPO and GRPO sets and their persona mix |
| `tryout_cands.jsonl` | 400 | `prompt_id`, `cand_id`, `joke` | Candidate jokes for the tryout prompts |
| `tryout_prompts.jsonl` | 200 | `id`, `kind`, `headline` | 200 prompts for a tryout run |

## data/labels

| File | Rows | Fields | What it is |
|---|---|---|---|
| `rjokes_hand_check.csv` | 105 | `n`, `id`, `judge_mode`, `judge_mode2`, `judge_flags`, `marked`, `verdict`, `human_mode`, `human_flags` | Hand check of mode and safety labels (Exp 9), no text |

## data/ogrpo

| File | Rows | Fields | What it is |
|---|---|---|---|
| `bits_llama70_0.jsonl` | 1,800 | `prompt_id`, `a`, `b`, `judge`, `winner`, `pa`, `pb`, `pt` | Judge verdicts on robot bits: which of two systems won |
| `bits_qwen72_0.jsonl` | 1,800 | `prompt_id`, `a`, `b`, `judge`, `winner`, `pa`, `pb`, `pt` | Judge verdicts on robot bits: which of two systems won |
| `eval_llama70_0.jsonl` | 10,800 | `prompt_id`, `a`, `b`, `judge`, `winner`, `pa`, `pb`, `pt` | Judge verdicts on one-liner prompts: which of two systems won |
| `eval_llama70_1.jsonl` | 10,800 | `prompt_id`, `a`, `b`, `judge`, `winner`, `pa`, `pb`, `pt` | Judge verdicts on one-liner prompts: which of two systems won |
| `eval_llama70_2.jsonl` | 10,800 | `prompt_id`, `a`, `b`, `judge`, `winner`, `pa`, `pb`, `pt` | Judge verdicts on one-liner prompts: which of two systems won |
| `eval_qwen72_0.jsonl` | 10,800 | `prompt_id`, `a`, `b`, `judge`, `winner`, `pa`, `pb`, `pt` | Judge verdicts on one-liner prompts: which of two systems won |
| `eval_qwen72_1.jsonl` | 10,800 | `prompt_id`, `a`, `b`, `judge`, `winner`, `pa`, `pb`, `pt` | Judge verdicts on one-liner prompts: which of two systems won |
| `eval_qwen72_2.jsonl` | 10,800 | `prompt_id`, `a`, `b`, `judge`, `winner`, `pa`, `pb`, `pt` | Judge verdicts on one-liner prompts: which of two systems won |

## data/ogrpo/gen

| File | Rows | Fields | What it is |
|---|---|---|---|
| `base.bits.jsonl` | 60 | `prompt_id`, `cand_id`, `mode`, `lines`, `joke` | Jokes each writer made for the comparison |
| `base.jsonl` | 450 | `prompt_id`, `cand_id`, `joke` | Jokes each writer made for the comparison |
| `ours_dpo.bits.jsonl` | 60 | `prompt_id`, `cand_id`, `mode`, `lines`, `joke` | Jokes each writer made for the comparison |
| `ours_dpo.jsonl` | 450 | `prompt_id`, `cand_id`, `joke` | Jokes each writer made for the comparison |
| `ours_grpo.bits.jsonl` | 60 | `prompt_id`, `cand_id`, `mode`, `lines`, `joke` | Jokes each writer made for the comparison |
| `ours_grpo.jsonl` | 450 | `prompt_id`, `cand_id`, `joke` | Jokes each writer made for the comparison |
| `ours_sft.bits.jsonl` | 60 | `prompt_id`, `cand_id`, `mode`, `lines`, `joke` | Jokes each writer made for the comparison |
| `ours_sft.jsonl` | 450 | `prompt_id`, `cand_id`, `joke` | Jokes each writer made for the comparison |
| `paper_dpo.jsonl` | 450 | `prompt_id`, `cand_id`, `joke` | Jokes each writer made for the comparison |
| `paper_grpo.jsonl` | 450 | `prompt_id`, `cand_id`, `joke` | Jokes each writer made for the comparison |
| `paper_sft.jsonl` | 450 | `prompt_id`, `cand_id`, `joke` | Jokes each writer made for the comparison |
| `qwen32.bits.jsonl` | 60 | `prompt_id`, `cand_id`, `mode`, `lines`, `joke` | Jokes each writer made for the comparison |
| `qwen32.jsonl` | 450 | `prompt_id`, `cand_id`, `joke` | Jokes each writer made for the comparison |
| `qwen80n.bits.jsonl` | 60 | `prompt_id`, `cand_id`, `mode`, `lines`, `joke` | Jokes each writer made for the comparison |
| `qwen80n.jsonl` | 450 | `prompt_id`, `cand_id`, `joke` | Jokes each writer made for the comparison |

## data/processed/rjokes/judge_check

| File | Rows | Fields | What it is |
|---|---|---|---|
| `dev_fewshot_candidates.csv` | 30 | `n`, `upvoted_joke`, `other_joke`, `pct_up`, `pct_other`, `keep`, `why` | Candidate example pairs for the judge prompt |
| `test_hand_check.csv` | 100 | `pair`, `joke_A`, `joke_B`, `valid`, `problem`, `my_pick`, `notes` | The blind check sheet with your picks |
| `test_hand_check_KEY.csv` | 100 | `pair`, `id_A`, `id_B`, `upvoted`, `pct_A`, `pct_B`, `year`, `len_bin` | Answer key for the blind check |
| `test_judge_pairs.jsonl` | 1,500 | `pair`, `hi_id`, `lo_id`, `hi_pct`, `lo_pct`, `year`, `len_bin` | Pairs for the blind check: one upvoted joke, one not |

## data/sessions

| File | Rows | Fields | What it is |
|---|---|---|---|
| `2011eecd1613.jsonl` | 22 | `schema`, `session`, `at`, `event`, `room`, `context{venue, energy, age}`, `policy{name, epsilon, alpha, prior, seed}`, `generator_id`, `selector_id`, `git_sha`, `pick_rule`, `operator`, `audio{consent, path}` | Event log of one show, for replay |
