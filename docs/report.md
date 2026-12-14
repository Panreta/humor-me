# Reading the Room: a robot comedian that learns its audience

**Authors:** Supriya Kotturu, Tingyu Zhang

A short summary of our RL course final project report (December 2026). It covers the question, the method, the main
results and the limits. The numbers behind every claim are in [decisions.md](decisions.md) and [metrics.md](metrics.md).

## The question

Language models can write jokes, but they tend to repeat the same safe one-liners. A stand-up comedian works
differently. They try a bit, hear how the room reacts, and change the next one. Over many shows they learn what each
kind of room likes.

That loop is reinforcement learning. Choosing a bit is the **action**, the room's reaction is the **reward**, the room
itself (venue, energy, age) is the **context**, and each show is an **episode**. We asked two questions:

1. Does a director that adapts to the room beat performing one fixed style everywhere?
2. Can preference training make the writer's jokes funnier to people?

![The comedian's loop as reinforcement learning](slides/img/04-the-comedian-s-loop-is-rl.png)

## How the robot works

The robot is a self-aware, slightly anxious comedian with one personality. Before each **bit** (five lines on one
premise), it picks one of six comedic **personas** from the HumorGen paper: Neurotic, Cynic, Observer, Wordsmith,
Optimist or Absurdist. A show is 8 bits.

![The units of a set: jokes make a bit, bits make a show](figures/units-of-a-set.png)

*A bit is the unit of decision and of reward; a show of 8 bits is one episode.*

![The anatomy of one bit](figures/anatomy-of-a-bit.png)

- **The director** picks the persona. It is a contextual bandit (LinUCB) that sees the venue, energy and age group,
  and shares what it learns in one room with similar rooms.
- **The writer** writes the bit. It is a small local model (Qwen3-4B), trained first with supervised fine-tuning (SFT)
  and then with DPO on pairs of "this bit is better than that one".
- **The reward** is the operator's single rating of each whole bit. Raw laugh counts are not used, because many short
  jokes would game them.
- **A safety filter** checks every bit with word rules and then an LLM check. If the check fails or times out, the bit
  is blocked.

![One decision of the director](figures/director-step.png)

*One decision: the director reads the room, scores each persona with LinUCB, the writer performs the chosen persona, and the operator's rating of the bit updates that persona's model.*

![The live system at a glance](figures/architecture-report.png)

*The live system at a glance.*

![The detailed architecture](figures/design-architecture.png)

*The detailed architecture: every component of the live show, what crosses each boundary, and where logs and training feed back. Source and explanation: [design.md](design.md).*

![The two loops](figures/pipeline-loops.png)

*The two loops: the live loop updates the director after every bit; the offline loop turns preference pairs into a new writer.*

## Results

### 1. The director learns the room

We tested directors in a simulated room over 300-show careers. The room's taste came from two sources: an AI judge's
ratings of the personas, and persona labels on 90,000 Reddit jokes with their upvotes.

![The judge's win rate per persona](../reports/figures/decision-plot/14-judge-modes.png)

*Taste 1: the AI judge's win rate for each persona.*

![People's taste against the judge's](figures/people-vs-judge.png)

*Taste 2 against taste 1: people and the judge agree only in part (Spearman rho 0.20 to 0.37).*

![Length moves upvotes more than persona](../reports/figures/decision-plot/30-length-confound.png)

*Joke length moves upvotes about twice as much as persona, so personas are compared within length groups.*

![Best persona in each kind of room](../reports/figures/decision-plot/15-best-mode-by-room.png)

*The best persona changes with the room; four personas are best somewhere.*


LinUCB kept **96 to 97% of the laughs** of an oracle that knows the room's taste, under both tastes. Under the judge's
taste it got **18% more laughs** than always performing as the Neurotic, the persona the judge rates funniest. It was
ahead within the first 10 shows, which matters for a demo of a few shows. Directors that share learning across rooms
lost less than a third as many laughs as one that learns each room alone.

![Directors under both tastes](figures/directors-two-tastes.png)

![LinUCB against the oracle and the planning optimum](figures/director-yardsticks.png)

*LinUCB against the oracle and the best possible plan, under both tastes.*

### 2. No AI judge shared one person's taste

Before training on a judge's labels, we tested whether any judge agreed with the author on held-out pairs. None did.
Claude Haiku agreed on 52% of pairs and Claude Opus on 47%, both near a coin flip. A second person agreed with the
author on 43%. The author agreed with their own earlier picks only 60% of the time, so humor preference is noisy even
for one person.

The two AI judges agreed with each other on 78% of pairs. They share a taste, but it is not the author's. We trained
toward Claude Haiku anyway, because the author ranked Haiku's own jokes funniest. Every trained writer below therefore
learned an AI judge's taste, not the audience's.

### 3. Training helped by the AI's measure, not by people's

Before training, the author ranked three candidate writers blind. Claude Haiku led but not clearly, so the small local model was chosen: only it can be trained.

![Blind ranking of three candidate writers](figures/writer-pick-funniness.png)

*The author's blind ranking of three writers on 30 prompts (1 = funniest).*

- **The first trained writer (B) beat the untrained model** in 11 of 15 blind votes by the author (bar: 10). Its bits
  were longer, and longer bits won most votes, so part of the win may be length.
- **Claude Opus ranked the two DPO writers first** among eight writers. SFT alone did not lift a writer by Claude's
  measure.
- **People saw the two best writers as a tie.** Seven people voted on 12 blind pairs. The newer writer won 32 of 68
  decided votes (47%), short of the 60% bar, so writer B stays the live default.
- **DPO cost some safety.** The DPO writers passed the safety filter less often than the untrained model.

![Blind votes, writer B against the base](figures/blind-votes.png)

*Writer B beat the untrained base in 11 of 15 blind votes.*

![DPO agreement with Haiku during training](figures/dpo-agreement.png)

*How often each DPO writer ranked Haiku's preferred bit higher during training.*

![Likelihood of preferred and rejected bits](figures/dpo-likelihood.png)

*Both preferred and rejected bits became less likely during DPO, a known side effect.*

![Claude Opus's ranking of the eight writers](figures/writer-tournament.png)

![People's vote between the two top writers](figures/people-vote.png)

### 4. The training data shaped the writer most

Writer B learned mostly from prompts without a topic, so in live shows it kept joking about its own battery and chips
(17 of 36 bits). A writer trained with a topic on every bit did this in 2 of 40. Giving B an everyday topic at show
time fixed most of it, so every live bit now gets a topic. Asking for lines that build on each other made bits more
connected; training did not add to that. Training longer overfit: over four epochs the training loss fell while the
held-out loss rose.

![Training and held-out loss per epoch](figures/s2-loss-per-epoch.png)

*Second training round: training loss falls while held-out loss rises, the sign of overfitting.*

### 5. The full loop runs live on a laptop

The live show runs end to end: operator screen, director, writer, safety filter, voice, rating keys and logs. The next
bit is written while the current one plays, so there is no wait between bits. The safety filter caught all 71 held-out
rule-breaking lines and rejected 2 of 60 clean ones.

![One bit in the live show](figures/bit-sequence-v2.png)

*One bit live: the writer drafts three versions, the safety filter passes the safe ones, and the operator's single rating of the whole bit is the director's reward.*

## What did not work

- **The director cannot follow a room that turns mid-show.** When the room's taste changes halfway, LinUCB drops from
  95% to 80% of the oracle for the rest of the show. Several fixes, including show-long planning, failed their bars.
- **Reading laughter from audio failed at this scale.** One listener alone rarely laughs out loud, and the laptop's
  noise cancellation removes laughter. The operator's rating stays the reward.
- **Three writer fixes missed their bars:** extra robot facts per bit, telling the writer which openings were used,
  and an AI filter for funny training bits.

![When the room's taste turns mid-show](figures/room-turns.png)

## Limitations

- The simulated room is not a human room. Its base taste comes from an AI judge or from upvotes, and its room offsets
  were set by hand. The simulation shows the loop can be learned, not that the robot is funny.
- Most live shows had one listener, the author.
- The writers learned an AI judge's taste, which matched neither the author nor a second person.
- Human preference was the scarcest resource. Ranking 120 pairs took the author 12 to 16 hours.

## Future work

- **Stronger training data.** Have several large models write bits in every persona and distil the best into the small
  writer, as HumorGen did.
- **A better reward.** A smile score could stand in for laughter when a listener is alone. It would be logged beside the
  operator's rating first and used only once it predicts that rating.
- **Learn from shows.** Fit a reward model to logged ratings from many people and replace the AI judge.
- **Choose topics, not only personas,** so the director learns, for example, that a company event likes office jokes.

## Safety and data

The robot never jokes about the bodies, appearance or protected attributes of people present. The live loop is audio
only and never stores images or faces. The Reddit jokes (rJokes) and stand-up transcripts are used only for
statistics and structure, never as joke text, and are not redistributed.

## Acknowledgements

Compute came from Northeastern Research Computing (Explorer cluster). Stand-up transcripts came from Scraps from the
Loft, used locally with the site's permission. Claude (Anthropic) wrote most of the code under the authors' direction,
and wrote this summary from the authors' full report.
