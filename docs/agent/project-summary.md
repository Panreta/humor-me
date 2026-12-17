# humor-me: full project summary (for Claude to read)

Written 2026-12-17 from the repo on branch `OGRPO` (last commit `2974f4d`). It sums up `docs/status.md`,
`docs/design.md`, `docs/decisions.md`, `docs/agent/decisions-detail.md`, `paper-experiments.md`, `OGRPO/`,
`judge-redo-summary.md`, `openrouter-judge-run.md` and `results/judge_redo/`. When this file and those disagree,
those win. Read `CLAUDE.md` for the rules every agent must follow.

---

## 1. What the project is

humor-me is a research project and an RL course final project (Northeastern). It builds a **robot that performs
stand-up comedy by voice only**. It reads how the room reacts, changes its comedy style to suit the room, and carries
what it learns from one show to the next.

- **Identity:** one fixed character, a self-aware, slightly anxious robot that knows it is on display.
- **Styles ("modes"):** six comedy styles taken from the HumorGen paper: Neurotic, Cynic, Observer, Wordsmith,
  Optimist, Absurdist. The robot stays one character and borrows a style for each bit.
- **Show shape:** 8 bits of 5 jokes each (about 10 minutes). A *bit* is 5 jokes on one premise: an opener, tags and
  a closer.
- **On screen:** a moving wave of the robot's voice. Joke text is hidden from the audience by default (a debug switch
  shows it like synced song lyrics).

Team: Tingyu Zhang (the user in this repo) and teammates (Supriya Kotturu owns the upstream repo
`supriya-kotturu/humor-me`; Tingyu's fork is `Panreta/humor-me`).

Key dates: demo Dec 8, 2026 (spillover to Dec 12); final presentation (15 minutes, team) and final report Dec 14.
Both have passed; work since then is the HumorGen-style model track (sections 8 and 9).

---

## 2. Hard rules (from `CLAUDE.md`; breaking one needs a new decision entry)

1. Never joke about bodies, looks or protected traits of people present. Joke about the robot itself, the situation,
   and what people *say*, never who they *are*.
2. No camera or face in the live loop. Audio only. At most one snapshot at the start, turned into text, then thrown
   away.
3. One core identity. The six styles are modes of that identity, not separate characters.
4. If someone roasts the robot, it concedes and escalates, never turns hostile.
5. **The operator's rating of each whole bit is the training reward (D-136).** The rating of the whole show is the
   reported outcome. Per-line labels are logged and help guess the next style mid-bit, but are not the reward. Never
   optimise raw laugh counts (joke spam games them, and room size skews them).
6. Log everything needed to replay a show: context, candidates, chosen joke, style, timing, laugh features, ratings.

Paper roles, often mixed up:
- **HumorGen** = six personas → many candidate jokes, an AI judge ranks them (Elo), then the writer is trained on
  them (SFT, DPO, O-GRPO).
- **LoL ("Innovative Thinking, Infinite Humor")** = "thought-leap" reasoning plus a frozen pairwise judge for online
  DPO. It does *not* sort jokes into personas.

Process rules worth knowing:
- Every experiment is a `run(**params)` function called through `sim.cache.run_or_load`, with a section in a decision
  notebook (`notebooks/decisions-data.ipynb`, `-director`, `-live`, `-model`) and an entry in
  `notebooks/decision-plot.ipynb`'s `COVERAGE` table. Experiment numbers (Exp N) are global.
- Every decision gets an ID (D-xx) in both `docs/agent/decisions-detail.md` (full record) and `docs/decisions.md`
  (one plain line). `tests/test_docs.py` fails if the two lists differ.
- "Measure before cut": name the number that would change the decision before running; work out the best possible
  gain first; check the code before believing a result; compare policies on the same random seeds; measure at about
  5 shows (the demo length), not 300; say which made-up simulator values a result rests on.
- Human-facing docs are short and plain with no jargon (team rule, and Tingyu's strong preference). Agent-only detail
  goes in `docs/agent/`.

---

## 3. How a live show works

```
Operator's browser (Next.js)          Laptop backend (FastAPI, one show at a time)
-------------------------------       -----------------------------------------------
Setup form: venue, energy, ages  -->  Show loop: 8 bits x 5 jokes
Consent box for recording             Director (LinUCB) picks a style for the next bit
Voice wave, hidden lines              Writer (local model on Ollama) writes 3 candidate threads
Reaction keys (per line)              Safety filter: word rules, then a Claude Haiku check
Whole-bit rating key                  Voice: Kokoro text-to-speech on the CPU
Show rating 1-5 at the end            Log: one JSONL file per show, plus room audio (WAV) if consented
```

Step by step:
1. The operator fills in the room: `venue` (bar, company event, showcase), `energy` (low, normal, high) and `age`
   (teens, young adults, mixed). Teens always get a stricter safety filter; that is a fixed rule, not learned.
2. At show start the director rebuilds what it knows by replaying all saved show logs (D-56).
3. Before each bit the **director** picks a style. It is a contextual bandit (a method that picks among options
   using the situation and past rewards, trying new options now and then) called **LinUCB**, with an extra 20% of
   random picks so the logs can test other directors later (D-58, D-67).
4. The **writer** writes the bit: 3 calls in parallel on the same prompt, each returning one thread of 5 jokes
   (D-110). The show plays one thread. The prompt carries the style, the robot identity and, on bits 2 and 6,
   "tonight's context": a news summary or the S&P 500's last move, approved by the operator (D-119, D-120). Other
   bits can take an everyday topic so the robot stops joking about its battery and chips (D-134).
5. The **safety filter** checks each bit: word rules, a name check, then one Claude Haiku call. If the check can't
   confirm a bit is safe, the bit is blocked (it "fails closed"). A hand-written joke bank is the fallback.
6. **Kokoro** speaks the lines on the CPU. While jokes 4 and 5 play, the show guesses the next style and writes that
   bit ahead (D-115), so waits between bits mostly disappear. Short "bridge" lines fill any remaining gap.
7. The operator presses keys for each line (Big laugh, Laugh, Chuckle, Silence = 3 to 0) and **one rating for the
   whole bit** after its last line. That whole-bit rating is the director's reward (D-136). No rating within 10 s
   means no update.
8. After the show the operator enters the room's 1 to 5 rating (the reported outcome).

Other live features: shows can open with the best bits of earlier shows (D-91); pauses are logged and a joke playing
during a pause is left out of the reward (D-92); every bit logs where its wait time went (D-113); a show ledger
records every show (`python -m sim.show_ledger --record`, D-116).

Not built: a laugh detector that hears the room. Today the operator's keys are the reward. Banter and roast replies
were cut from the demo (D-45).

### Models in use (live)

| Job | Model | Notes |
|---|---|---|
| Joke writer | A writer the operator picks per show, served by Ollama on the laptop GPU (RTX 4060). Default `humor-qwen3-B` | All writers are fine-tuned from `Qwen/Qwen3-4B-Instruct-2507`. The show refuses to start unless the model is fully on the GPU, so the CPU stays free for the voice |
| Safety check | Claude Haiku 5.5, thinking off | 95% of bits checked within 3.6 s (limit 7 s); about $0.003 per show |
| Voice | Kokoro, local, CPU | Free, works without internet |
| Fallback writer | Claude Haiku 5.5 through the Anthropic SDK | Set `JOKE_WRITER_PROVIDER=anthropic` |

Config lives in `backend/.env` (gitignored; template `backend/sample.env`).

---

## 4. Repository map

| Folder | What it holds |
|---|---|
| `backend/` | FastAPI server: show loop, director, writer calls, safety filter, voice, recording, websocket |
| `frontend/` | Next.js operator screen |
| `sim/` | The simulated audience (`env.py`, room settings in `audience.yaml`), director policies, and nearly every experiment's code (`evaluate_*.py`, `writer_*.py`, `dpo_*.py`, `s2_*.py`, `tonight.py` …) |
| `notebooks/` | Decision notebooks that re-run each experiment with ✅/❌ claim checks; `decision-plot.ipynb` draws the charts |
| `explorer/` | Jobs for Northeastern's Explorer GPU cluster: rJokes labelling, writer SFT and DPO. `explorer/README.md` is the step-by-step runbook |
| `pipeline/` | Stand-up transcript → beats, bits, sets (paused since Oct 26); rJokes preparation |
| `OGRPO/` | The O-GRPO method write-up and checks on the HumorGen-style models (section 9) |
| `judge_redo/` | Redoing the AI judge the HumorGen way (section 10) |
| `results/` | Judge-redo results and criteria reports |
| `docs/` | Design, status, roadmap, decision logs, metrics, dev log, wiki and glossary, slides, report |
| `data/` | Local data (mostly not in git): show logs, rJokes, DPO sets, models |
| `references/md/` | Markdown copies of the reference papers |
| `tests/` | pytest suite (about 1,000 tests; synthetic data only) |

Data rules: stand-up transcripts teach structure and timing only, never jokes to copy (D-11). rJokes (Reddit) is
used for style statistics and judge testing, never as jokes, and is never redistributed (D-32, D-33, D-51).

---

## 5. The research questions

- **H1:** Does picking the style from live reactions (the bandit) get more laughs and a better show rating than the
  best fixed style (Neurotic, per HumorGen) or a random style per bit?
- **H2 (later):** Does a scorer trained on our own logged reactions and votes predict the audience better than an AI
  judge?
- **Model track:** Does training the writer (SFT, then DPO or O-GRPO) make it funnier?
- A thread running through all of it: **can an AI judge stand in for human taste?** So far, no (section 7).

---

## 6. Results: the director and the simulator

The simulator (`sim/env.py`) is a fast fake audience with no language model in it. Each room has a hidden chance of
laughing for each style, plus noise, tiredness when a style repeats, and a novelty boost early on. **These room
preferences are made up** (seeded from HumorGen's judge scores, D-31). The simulator tests whether the director
*adapts*, not whether jokes are funny.

| Exp | Question | Result |
|---|---|---|
| 3 | Pick a style per joke or per bit? | Per bit: comedians commit to an angle, and 5 jokes give a steadier signal (D-25) |
| 4 | Which director? | LinUCB with no starting preference: 97% of the laughs of a director that knows the room's true taste, 18% more than always Neurotic (D-26) |
| 13 | Does that hold if the room's taste comes from real people (rJokes upvotes)? | Yes: 96% (D-42) |
| 16 | Is "best next bit" the real limit? | Within 1 laugh a show of the true best (D-53) |
| 18 | What does 20% random exploring cost? | Under 1 laugh a show in 5 of 6 rooms (D-67, D-68) |
| 5, 6 | Can it notice the room's mood changing mid-show? | Poorly: 95% → 80% after a shift; longer shows don't help (D-28). Open problem |
| 7, 8 | Feed tonight's record or a per-show correction to the director? | Neither helped (D-27, D-29, D-30) |
| 14, 15 | A show-planning director (linear Q-learning with exploring and tiredness planning)? | Failed three times, including after a bug fix; LinUCB stays (D-47 to D-50) |
| 31 | Decide the next style at joke 3 instead of guessing it? | Deciding early loses about 1.3 laughs a show; guessing is right about 7 in 10 and costs nothing (D-115) |
| 52 | Update the director after each joke instead of each bit? | Slightly worse (50.0 vs 49.1 laughs lost at 5 shows); one update per bit stays (D-143) |

---

## 7. Results: AI judges against human taste (the strongest negative result)

| Exp | Question | Result |
|---|---|---|
| 10 | Do rJokes upvotes and an AI judge rank the six styles the same way? | Only weakly (rank correlation +0.20 to +0.37), and style barely changes upvotes (D-36) |
| 9 | Hand check of AI labels on 105 rJokes jokes | Style labels 92% right; AI safety flags caught 0 of 16 human-flagged jokes (D-32) |
| 36 | Claude Haiku, taught with 60 of Tingyu's ranked pairs: does it pick Tingyu's bit on 60 test pairs? | 52% (range 38–66%); fails (D-121) |
| 37 | Same with Claude Opus | 47%; fails. Haiku and Opus agree with each other 78% of the time, so they share a taste that isn't Tingyu's (D-122) |
| — | Tingyu re-ranked 20 pairs | Same pick 60% of the time, so even a perfect judge could match only about 72–82% |
| 45 | Can an AI funniness judge filter training bits? | No: Haiku agreed with Tingyu's 80 yes/no votes no better than chance; Opus said yes to none (D-133) |
| 30, 46 | A "do the lines connect?" judge | Trusted on the old writer (15 of 20); not on qwen3 |

Ranking 120 pairs took Tingyu 12 to 16 hours, which is why human votes were later dropped (D-139) and then brought
back for one question (D-142).

---

## 8. Results: training the live writer (Qwen3-4B, on Explorer)

The live writer was first `bonsai-2:4b` (picked in Exp 24: Claude Haiku was funnier in 16 of 30 votes, not clearly).
Bonsai has no full-precision weights, so training moved to `qwen3:4b-instruct` (D-124). Training uses LoRA (small
add-on weights instead of changing the whole model), TRL, fp16, on Explorer GPUs. The trained models are served back
through Ollama.

**SFT** (supervised fine-tuning) = show the model good examples and train it to copy them.
**DPO** (direct preference optimisation) = show it pairs (preferred, rejected) and train it to make the preferred one
more likely.

### The writers

| Writer | How it was made |
|---|---|
| A | Base `qwen3:4b-instruct`, untrained |
| B | SFT on Claude Haiku's favourite threads, then DPO on Haiku-labelled pairs. "DPO toward an AI judge's taste", never "the audience's taste" (D-123) |
| C | DPO on Tingyu's own 120 pairs (pairs written by the older bonsai model) |
| S | B after SFT only (D-126) |
| S2 | SFT on rebuilt, varied data: a topic on every bit, no opening phrase above 5% (869 rows, 208 kinds of opener) (D-132) |
| S2e1, S2e4 | S2 after 1 and 4 epochs (passes over the data) |
| S2e1D | S2e1 plus DPO on 2,200 Haiku-labelled bits, epoch 1 (D-137) |
| S2-with-one-epoch-then-DPO | Same DPO run, epoch 2 (renamed from "S2e1D2") |

### What was found

| Exp | Question | Result |
|---|---|---|
| 38 | Is B funnier than A? | B won 11 of 15 blind votes (bar 10). But B's bit was longer in 12 of the 15 pairs. C tied A (5 of 15) |
| 43, 44 | Do prompts or varied data stop repeated openers ("I just…" in 46% of old training data)? | Prompting no (60% repeats); varied data gave varied training rows, but S2 still reused openers in 35% of bits |
| 47 | Do everyday topics stop hardware jokes? | Hardware jokes 47% → 5% for B; funnier 10, worse 3 of 20. Adopted for B |
| 48 | Is it the prompt or SFT that makes lines connect? | Neither: base 67–70% connected, S2 60% (D-135) |
| 49 | Opus judges S2e1 against every writer | Opus prefers B and both DPO writers to S2e1, also at equal length |
| 50 | All 8 writers against each other, Opus judging (Elo-style strengths, length taken out) | Two tiers: S2-with-one-epoch-then-DPO +322 and B +282 (tied), then the rest within about 70 points (S2 +67 … S2e1 0). Safe threads: S2-with-one-epoch-then-DPO 81%, B 76% (D-141) |
| 51 | People pick the default: S2-with-one-epoch-then-DPO or B? | Form built (12 blind pairs, bar 60% of at least 60 votes); 5 responses by Dec 7, not scored. Issue #119 (D-142) |

Caveats that run through these results: AI judges like longer jokes, the DPO runs made even the preferred bits less
likely each epoch (a known DPO pattern), and nearly every judge-based result is Claude's taste, not a person's.

---

## 9. The HumorGen-style model track (Explorer cluster, `~/humorgen/`)

Separate from the live writer, Tingyu rebuilt the HumorGen paper's pipeline on the cluster (code in
`~/humorgen/train/`, not in git; facts in `give-claude.md`). This is where the current branch's work lives.

### Pipeline

1. **Prompts:** 2,630 in all: 1,200 SemEval 2026 "MWAHAHA" prompts (headlines and word pairs), 715 robot openers,
   715 robot tags and closers.
2. **Candidates:** 24 jokes per prompt from two writer models (Qwen2.5-32B and Qwen3-Next-80B) across the six
   personas.
3. **Ranking:** Llama-3.3-70B compares jokes in pairs (about 726,000 matches); a Bradley-Terry fit (a model that
   turns wins and losses into one strength score per joke, on the Elo scale) ranks each group.
4. **Training sets:**
   - SFT: top 10 jokes per prompt (26,300 rows).
   - DPO: 14,578 pairs. SemEval prompts use top 5 against bottom 5, as in the paper. Robot prompts use best against
     worst *within each persona* (6 pairs each), because a robot prompt names the persona. This is the only change
     from the paper.
   - O-GRPO: every candidate, weighted by its score within its group (below).
5. **Training:** base Qwen2.5-7B-Instruct. SFT trains on it; DPO and O-GRPO each start from SFT. LoRA r 16; learning
   rates as in the paper (SFT 2e-4, DPO 5e-7, O-GRPO 1e-6).
6. **Evaluation:** 450 one-line prompts and 60 robot bits per model; Llama-70B and Qwen2.5-72B judge every pair of
   models in both orders.

### O-GRPO (`OGRPO/OGRPO.md`)

Offline group-weighted fine-tuning from HumorGen §4.3. For each prompt's group of 24 jokes: take each joke's judge
strength r_i, turn it into a within-group score A_i = (r_i − group mean) / group spread, turn scores into weights
w_i = softmax(A_i / T) with T = 1, and train with a loss where each joke counts by its weight. No new jokes are
written during training.

Checks on the existing O-GRPO run (`OGRPO/README.md`, not yet a numbered experiment):

| Model | Words per joke | Passes safety rules |
|---|---|---|
| base | 20 | 79% |
| SFT | 47 | 66% |
| DPO | 59 | 60% |
| O-GRPO | 47 | 71% |

- O-GRPO against SFT: a tie by both judges (as in the paper).
- O-GRPO against DPO: loses (Qwen-72B win rate 0.27 on jokes).
- O-GRPO's one gain is safety (71% against DPO's 60%).
- Likely reason it adds nothing: every weight is positive, so bad jokes are learned less but never pushed down.
- Three variants were set up on Explorer (`OGRPO/run_variants.sh`): stacked on DPO, sharper weights (T = 0.5), and
  both. Six fixed funniness standards, length-controlled win rates and Elo ratings are in `OGRPO/standards.py`,
  `analyze.py` and `ogrpo-report.html`.

### Length check on the Dec 6 leaderboard (`results/judge_redo/length_check.md`)

Judge Qwen2.5-72B, 450 prompts, 9 models, 16,200 pairs in both orders. Strengths on the Elo scale:

| Model | Mean words | Original | Length-matched (≤ 5 words apart) | Length-adjusted |
|---|---|---|---|---|
| ours_dpo | 61 | 1322 | 1167 | 1202 |
| ours_sft | 48 | 1112 | 1039 | 1058 |
| ours_grpo | 48 | 1110 | 1039 | 1056 |
| qwen80n (writer model) | 26 | 1092 | 1276 | 1211 |
| paper_dpo | 45 | 974 | 895 | 910 |
| paper_sft | 45 | 949 | 868 | 889 |
| paper_grpo | 40 | 927 | 893 | 900 |
| qwen32 (writer model) | 20 | 795 | 974 | 933 |
| base | 21 | 720 | 850 | 843 |

Reading: much of our DPO model's lead is length. Once length is matched or adjusted, the short Qwen3-Next-80B writer
ranks at or near the top, and our DPO no longer clearly beats it. Our models still beat the paper's released models.
Each extra word raises a joke's log-odds of winning by about 0.05. Llama and Qwen-72B rankings agree closely
(Kendall tau 0.78).

---

## 10. Judge redo (current work, branch `OGRPO`)

Goal: redo the judge the HumorGen way (paper App. B and §6.5) before re-ranking or retraining. Following the paper,
**Llama-3.3-70B ranks the training jokes and Qwen2.5-72B checks the results**; the tests below only decide whether to
go on.

| Step | What | Status |
|---|---|---|
| 0 | Check data sizes | Done (numbers in section 9) |
| 1 | 200 random pairs (100 SemEval, 50 openers, 50 tags/closers); 150 go to people in 3 blind Google Forms of 50 | Built (`judge_redo/make_pairs.py`, `make_form.py` → `data/judge_redo/form.gs`); **waiting for voters** (need at least 3 per part) |
| 2 | Judges try all 200 pairs in both orders | Done for three judges on OpenRouter ($0.06); Qwen2.5-32B still queued on the cluster; Qwen3-235B can't run (needs 2 GPUs in one job) |
| 3 | Pick training and checking judges | Waits for votes |
| 4–7 | Re-rank, rebuild data, retrain, evaluate | Not started |

Criteria (`judge_redo/criteria.py`, tests in `tests/test_judging_criteria.py`, report in
`results/judging_criteria_report.md`): judge checks J1–J6, agreement between judges K1–K2, match with the paper
P1–P3, outcome M1–M4.

Tryout results (`openrouter-judge-run.md`):

| Check | Pass mark | Llama-3.3-70B | Qwen2.5-72B | Qwen3-Next-80B |
|---|---|---|---|---|
| J1: same pick when the two jokes swap places | ≥ 80% | 58.5% fail | 83.0% pass | 52.5% fail |
| J2: picks the joke shown second | 40–60% | 69.8% fail | 53.5% pass | 73.8% fail |
| J6: favours its own model family | within 5 points | pass | pass | pass |
| Picks the longer joke (for reference) | — | 56% | 71% | 52% |

- OpenRouter's Llama matched the cluster's Llama on 392 of 400 calls, so the cloud copy behaves like the one that
  ranked the training jokes.
- P3: our Llama verdicts are far more one-sided than the paper's (spread of strengths within a prompt 1,606 points
  against the paper's 107). Worth explaining before any re-ranking.
- P1: persona order barely matches the paper (Llama puts Observer first, Optimist last; the paper has Neurotic first,
  Wordsmith last).
- Spending guard `judge_redo/cost_guard.py` stops OpenRouter calls at $5 total.

**Open decisions for Tingyu:** Llama, the paper's main judge, fails the order checks. Follow the paper anyway (its
full ranking already exists, so nothing needs re-ranking) or treat that as a finding and stop? Send the voting form to
unlock J3 (length) and J4 (agreement with people). Cancel the leftover cluster jobs.

---

## 11. Data

| Data | Role | Where |
|---|---|---|
| Our show logs (JSONL, schema v2) and consented room audio (WAV) | Main dataset: rewards, replay, future laugh detector | `data/sessions/` (gitignored) |
| rJokes (403k Reddit jokes, scores 0–11) | Style statistics, human-vs-judge ranking, judge pairs (91,522 train pairs); never as jokes | `data/DPO_set/` on the laptop; cluster `/scratch/tingyu.z/` |
| rJokes style labels (90k) | Labelled by Qwen2.5-7B on Explorer | `modes.jsonl` (laptop) |
| SemEval 2026 MWAHAHA | 1,200 training prompts for the HumorGen track | cluster `~/humorgen/external/semeval/` |
| Stand-up transcripts | Structure and timing only; Scraps from the Loft gave permission for local use (D-64) | Pipeline paused |
| Tingyu's 120 ranked pairs | Judge teaching and testing (Exp 36, 37), writer C | Not found on the laptop or cluster as of Dec 8 |

---

## 12. Infrastructure

- **Laptop:** Windows, RTX 4060. Runs the backend, Ollama writers, Kokoro voice. Some work now runs on a Mac.
  Backend Python 3.12 (`backend/.venv`); tooling env at the repo root.
- **Explorer (Northeastern HPC):** SSH as `tingyu.z`; scratch under `/scratch/tingyu.z/`. One GPU per job on this
  account; 8 queued, 4 running at most; queues can take days. Venv `/scratch/tingyu.z/humorgen/venv` with torch 2.13,
  transformers 5.19, trl 1.19, peft 0.22, vllm 0.32. No bitsandbytes, so no QLoRA. Qwen2.5-72B is there only as FP8.
- **OpenRouter:** paid cloud models for judge tryouts, guarded at $5.
- **Claude API:** Haiku 5.5 for safety and fallback writing; Opus 5.5 for offline judging tournaments.

Common commands:
- Tests: `python -m pytest tests -q`
- All notebooks: `python scripts/run_notebook.py`
- Judge criteria: `python3 -m judge_redo.criteria`
- O-GRPO checks: `backend/.venv/bin/python -m OGRPO.analyze`

---

## 13. Words used in this repo (see `docs/wiki/glossary.md` for the full list)

| Word | Meaning |
|---|---|
| Bit | 5 jokes on one premise: opener, tags, closer |
| Thread | One writer reply of 5 jokes; one bit plays one thread; one DPO example is one thread |
| Mode / persona | One of the six comedy styles |
| Director | The bandit that picks the mode for each bit |
| Oracle | A director that knows the room's true taste; used as the best possible score in the sim |
| Bridge line | Filler line played while the next bit is being written |
| Bank | Hand-written fallback jokes |
| Tonight's context | Operator-approved news summaries and market move given to the writer |
| Teach set / test set | The halves of Tingyu's 120 pairs used to teach and test an AI judge |
| Judge gate | The bar an AI judge must pass before its labels may train anything |
| Explorer | Northeastern's GPU cluster |

---

## 14. Where things stand and what's next

- **Live system:** works end to end; default writer B; the people's vote between B and S2-with-one-epoch-then-DPO
  (Exp 51) is unscored.
- **Director:** LinUCB stays. Noticing a mood change mid-show is the main open problem; callbacks (referring back to
  earlier bits) are planned after DPO.
- **Live writer:** training helped by Opus's taste (B and S2-with-one-epoch-then-DPO lead), but length and judge
  taste muddy it.
- **HumorGen track:** our DPO leads the leaderboard, partly from length. O-GRPO ties SFT; its three variants are set
  up.
- **Judge redo:** blocked on human votes and on whether to keep Llama despite failing the order checks.
- **Not built:** laugh detector, banter and roasts, a scorer trained on our own logs (H2).
- **Docs lag:** `docs/status.md` was last updated Dec 7; the O-GRPO checks and judge redo have no decision ID or
  notebook section yet.

Key docs to open next: `docs/status.md`, `docs/decisions.md`, `docs/agent/decisions-detail.md`, `docs/metrics.md`,
`explorer/README.md`, `OGRPO/OGRPO.md`, `judge-redo-summary.md`, `openrouter-judge-run.md`, `paper-experiments.md`.
