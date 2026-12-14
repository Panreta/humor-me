# Status (read this first in a new session)

Last updated: 2026-12-13. **The course project is finished.** The demo ran on Dec 8, and the presentation and
report are due Dec 14. A short summary of the report is in [report.md](report.md).

The full history of how we got here is in [decisions.md](decisions.md) (D-01 to D-148) and
[metrics.md](metrics.md) (Exp 1 to 52). IDs D-145 to D-147 and experiments from Exp 53 on belong to the webcam (computer-vision) fork, [humor-me-vision](https://github.com/supriya-kotturu/humor-me-vision), which shares this numbering. This repo stays audio-only. Learning the material from scratch: [study-guide.md](study-guide.md).

## Where we are

| Area | State |
|---|---|
| **Director** | Done. LinUCB starting from equal guesses keeps 96 to 97% of an oracle's laughs under both simulated tastes and beats every fixed persona (Exp 4, 13, 16). It cannot follow a room that turns mid-show (Exp 5); every fix tried missed its bar (Exp 7, 8, 14, 15, 18, 52). One update per bit, 20% random exploration live |
| **Simulator** | Done. `sim/env.py`, room's taste in `sim/audience.yaml`; 8 bits × 5 jokes per show. Two tastes: HumorGen's judge and people's (rJokes upvotes) |
| **Judges** | No AI judge matched the author's taste (Haiku 52%, Opus 47%, a second person 43%; Exp 36, 37, 39). Writers are trained toward Claude Haiku's taste, and every result says so |
| **Writer** | Live default is **writer B** (SFT then DPO on Haiku's labels): beat the untrained base 11 of 15 blind votes (Exp 38). Opus ranks B and S2e1D2 joint first of eight (Exp 50); people found them a tie, 47% for S2e1D2 against a 60% bar (Exp 51), so B stays |
| **Live show** | Runs end to end on the laptop: operator screen, director, writer (Ollama), safety filter, voice, rating keys, logs. Every live bit gets an everyday topic (D-134); tonight's news is optional and approved by the operator (D-119, D-148). Lines are hidden from the audience; a debug view shows them with the bit number (D-138, D-144) |
| **Safety** | Word rules, then a Claude Haiku check per bit; fails closed. Caught 29 of 30 fresh offensive lines (Exp 19) |
| **Reward** | The operator's one rating of each whole bit (D-136). The laugh detector is not built: one listener rarely laughs aloud and the laptop's noise cancellation removes laughter |
| **Decision notebooks** | `decisions.ipynb` indexes every decision; `decisions-data`, `decisions-director`, `decisions-live` and `decisions-model` re-run the experiments with claim checks. Charts: `decision-plot.ipynb`. Run `python scripts/run_notebook.py` before committing |
| **Tests** | `.venv/Scripts/python -m pytest tests -q` (the backend has its own venv; see [backend/README.md](../backend/README.md)) |
| **Transcript pipeline** | Paused since 2026-10-26. Used only for set structure, never as joke text |
| **Slides** | Earlier decks in `docs/slides/` (`humor-me.pptx`, `slides.md`); the final talk deck is separate |

## Open PRs

| PR | What |
|---|---|
| #127 | This summary report and status rewrite |
| #117 | O-GRPO method notes from HumorGen |
| #37 | Judge API (teammate), not merged |

## Models in use

| Use | Model | Notes |
|---|---|---|
| Live writer | `humor-qwen3-B` on Ollama (default); others in the setup dropdown | Qwen3-4B-Instruct, LoRA-trained on Explorer, 4-bit GGUF. Needs `OLLAMA_NUM_PARALLEL=3` and `OLLAMA_CONTEXT_LENGTH=8192` |
| Writer fallback | Claude Haiku (`JOKE_WRITER_PROVIDER=anthropic`) | Not clearly funnier than the local model (Exp 24) |
| Safety check | Claude Haiku, thinking off | p95 3.6 s per bit |
| AI judges (offline) | Claude Haiku (DPO labels), Claude Opus (writer ranking) | Neither matches the author's taste |
| rJokes labels | Qwen2.5-7B-Instruct on Explorer | 90k jokes labelled by persona |
| Config | `backend/.env` (gitignored), template `backend/sample.env` | |

## Evaluation rules (don't break these)

- Pass bars are fixed **before** a run; notebook checks assert every adoption and rejection.
- Policies are compared on the same seeds with paired intervals.
- Judge labels count only when the judge picks the same bit in both orders.
- Transcripts: tuned on Nate Bargatze's *Hello World*; Mike Birbiglia's special held out.

## Next steps (after the course)

1. **Better reward:** a smile score as the reward, logged beside the operator's rating first. This lives in the
   separate computer-vision fork; the live show here stays audio-only.
2. **Stronger writer data:** large models write bits in every persona and the best are distilled into the small writer.
3. **Learn from shows:** a reward model fitted to logged ratings from more than one person, replacing the AI judge.
4. **Topics as actions:** the director picks topics as well as personas.
5. **Callbacks and show structure:** need planning beyond a bandit.

Backlog: [explore-next.md](explore-next.md).
