# Study guide: humor-me from first principles to expert

**What this is:** one dense page to get from "I built it" to "I can defend every choice in it".
It condenses the repo's docs (decisions, metrics, dev-log, wiki) into a learning path and points
to them for depth. **Snapshot: 2026-12-13**: sections 1 to 8 are written as of 2026-10-31 (through Exp 16 / D-31);
sections 9 to 14 extend the story through Exp 43 / D-129, and section 15 covers Exp 44 to 52 (to D-143, Dec 12). Source of truth for current state is
[status.md](status.md); if they disagree, status.md wins. Architecture: [design.md](design.md).

## How to use this page

Each RL topic is written in four layers. Read top to bottom the first time; later, jump to the
layer you need.

| Layer | Question it answers | Level |
|---|---|---|
| **Intuition** | What's the idea in one picture? | Intermediate |
| **Mechanism** | What does the math/code actually do? | Intermediate → advanced |
| **In this repo** | Where does it live, what did we measure? | Advanced |
| **Expert edge** | Where does it break, what would a reviewer ask? | Expert |

Sections:
1. [Architecture: done vs to do](#1-architecture-done-vs-to-do)
2. [RL concept ladder](#2-rl-concept-ladder): foundations first, Silver-course order (agent/environment → state/Markov → MDP/Bellman → solving → bandits), then LinUCB/TS → priors → non-stationarity → back to MDPs
3. [Experiments: the chain of evidence](#3-experiments-the-chain-of-evidence)
4. [Decision digest](#4-decision-digest) (design + debugging decisions, D-xx style)
5. [Explorer HPC: how we got one job to run](#5-explorer-hpc-how-we-got-one-job-to-run)
6. [Command reference](#6-command-reference)
7. [Resources by level](#7-resources-by-level)
8. [Self-test: interview questions](#8-self-test-interview-questions)
9. [The live show: one bit, step by step](#9-the-live-show-one-bit-step-by-step) (Nov update, D-55 to D-115)
10. [Exploration with logged probabilities, and off-policy evaluation](#10-exploration-with-logged-probabilities-and-off-policy-evaluation) (D-58, D-67)
11. [Training the writer: SFT, DPO, and the judges that failed](#11-training-the-writer-sft-dpo-and-the-judges-that-failed) (Exp 36 to 39, D-121 to D-126)
12. [Generation decisions, Exp 19 to 43](#12-generation-decisions-exp-19-to-43)
13. [Honest limits](#13-honest-limits)
14. [FAQ](#14-faq)
15. [The last round: Exp 44 to 52](#15-the-last-round-exp-44-to-52) (D-132 to D-143)

---

## 1. Architecture: done vs to do

Legend: **solid box = built**, **dashed box = not started / in progress**, dashed arrow = planned
data flow. Colours: green = RL/decision, purple = models/LLM, yellow = data, blue = infra/jobs,
pink = UI/audio I/O.

```mermaid
%%{init: {"theme": "default"}}%%
flowchart LR
    subgraph LAPTOP["Laptop (RTX 4060): offline"]
        RJ["rJokes prep R1<br/>403k jokes, pct per year"]:::dataDone
        AUD["sim/audience.yaml<br/>room's hidden truth"]:::dataDone
        ENV["sim/env.py<br/>8 bits x 5 jokes, 0-3 laughs"]:::rlDone
        POL["sim/policies.py<br/>fixed, random, eps-greedy,<br/>LinUCB, LinTS"]:::rlDone
        NB["notebooks/decisions*.ipynb<br/>Exp 1-16 and 18, all checks pass"]:::infraDone
        SSB["Show state B<br/>two timescales"]:::rlTodo
        SSC["Show state C<br/>MDP + callbacks"]:::rlTodo
        PIPE["Transcript pipeline S0-S6<br/>paused, bits F1 0.80"]:::dataDone
        PRIOR["rJokes-derived base<br/>+ human vs judge ranking"]:::dataTodo
    end

    subgraph EXPLORER["Explorer HPC (V100, Slurm)"]
        LAB["label_modes.py<br/>Qwen2.5-7B, fp16<br/>R2 running"]:::infraTodo
        MODES["modes.jsonl<br/>ids + mode + safety"]:::dataTodo
    end

    subgraph LIVE["Live demo (browser + FastAPI): weeks 3-5"]
        MIC["mic recording (done)<br/>-> VAD (todo)"]:::uiTodo
        LAUGH["operator keys (done)<br/>+ laughter detector (todo)"]:::uiTodo
        ASR["ASR -> banter/roast"]:::uiTodo
        DIR["Director<br/>LinUCB per bit"]:::rlDone
        GEN["Bit writer: Gemini now<br/>identity x mode, K candidates"]:::modelDone
        SAFE["safety filter<br/>teens = strict"]:::modelDone
        TTS["TTS -> waveform UI"]:::uiDone
        LOG["episode log"]:::dataDone
    end

    subgraph API["External API"]
        GEM["Gemini flash-lite<br/>TTFT ~0.6 s measured"]:::modelDone
    end

    RJ -->|"30k sample"| LAB
    LAB --> MODES
    MODES -.->|"per-mode percentiles"| PRIOR
    PRIOR -.->|"replaces base"| AUD
    AUD --> ENV
    ENV -->|"reward = level/3"| POL
    POL -->|"run() + cache"| NB
    POL -.-> SSB -.-> SSC
    PIPE -.->|"aggregate structure stats"| GEN
    POL -.->|"same policy, live"| DIR
    MIC -.-> LAUGH -.->|"reward"| DIR
    MIC -.-> ASR -.-> DIR
    DIR -.->|"mode"| GEN
    GEN -.-> GEM
    GEN -.-> SAFE -.-> TTS
    DIR -.-> LOG

    classDef rlDone fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef rlTodo fill:#d4f4dd,stroke:#2e7d32,stroke-dasharray:5 5,color:#000
    classDef modelDone fill:#e8dcf8,stroke:#6a1b9a,color:#000
    classDef modelTodo fill:#e8dcf8,stroke:#6a1b9a,stroke-dasharray:5 5,color:#000
    classDef dataDone fill:#fff4c2,stroke:#b8860b,color:#000
    classDef dataTodo fill:#fff4c2,stroke:#b8860b,stroke-dasharray:5 5,color:#000
    classDef infraDone fill:#d6e9fb,stroke:#1565c0,color:#000
    classDef infraTodo fill:#d6e9fb,stroke:#1565c0,stroke-dasharray:5 5,color:#000
    classDef uiDone fill:#fbdce8,stroke:#ad1457,color:#000
    classDef uiTodo fill:#fbdce8,stroke:#ad1457,stroke-dasharray:5 5,color:#000
```

*This diagram is the Oct 31 plan. For the system as it runs today (trained writer, safety check on Claude Haiku,
next-bit guess, tonight's context) see [section 9](#9-the-live-show-one-bit-step-by-step) and [design.md](design.md).*

**Why this shape** (the three load-bearing choices):
- **RL is proven in simulation, shown live.** The grade can't depend on a noisy mic in a classroom.
  The sim answers "does the algorithm adapt?"; it cannot answer "are the jokes funny?".
- **Explorer is optional infrastructure.** Nothing on the laptop waits for it: the sim runs on
  placeholder priors until `modes.jsonl` arrives.
- **Hierarchy of decisions:** set planner (before show) → director (per bit, the RL part) → bit
  writer (per beat). Length and coherence come from the plan, not from tokens.

### Show-state ladder (the open research thread)

```mermaid
%%{init: {"theme": "default"}}%%
flowchart LR
    S0["LinUCB, career only<br/>95% oracle steady<br/>80% after a turn"]:::done
    A["A: tonight's record<br/>as 2 features<br/>FAILED both criteria"]:::rejected
    B["B: career estimate<br/>+ per-show correction<br/>sweep 'how fast to believe tonight'"]:::todo
    C["C: MDP over bits<br/>show state + callbacks"]:::todo
    S0 -->|"Exp 5-6: reads rooms,<br/>not turns"| A
    A -->|"Exp 7: hedges, one weight<br/>serves both room types"| B
    B -.->|"Exp 8 pass: gain >= 0.05,<br/>steady >= -0.01"| C
    classDef done fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef rejected fill:#f8d7d7,stroke:#c62828,color:#000
    classDef todo fill:#d4f4dd,stroke:#2e7d32,stroke-dasharray:5 5,color:#000
```

---

## 2. RL concept ladder

Taught in the order of David Silver's UCL course: what RL is → states and the Markov property →
MDPs and Bellman equations → how they're solved → exploration (bandits) as the special case where
there's only one state. Our project lives in that last case and keeps being pushed back up the
ladder. Each foundation ends with **"In the stand-up agent"** so the abstraction lands on
something concrete, and a **check** question to answer before moving on.

| Part | Silver lecture | This guide |
|---|---|---|
| What RL is, agent/environment, state | L1 Introduction | F1–F4 |
| MDPs, return, value, Bellman | L2 Markov Decision Processes | F5–F6 |
| Solving with a model / without one | L3 DP, L4–5 model-free, L6 function approx., L8 planning | F7 |
| Exploration vs exploitation, bandits | L9 Exploration and Exploitation | F8, then 2.1–2.6 |
| Sequential decisions again (callbacks) | back to L2–L8 | 2.7 |

### Foundations

#### F1. What makes RL different from other learning

Supervised learning gets the right answer for each example. RL never does: it only gets a
**reward**, a number saying how good the outcome was, often late. Four properties set RL apart:

1. No supervisor, only a reward signal.
2. Feedback can be delayed (the payoff of an action shows up steps later).
3. Time matters: data are sequential, not i.i.d.
4. **The agent's actions change the data it sees next.**

**In the stand-up agent:** nobody labels "the right mode for this room"; we only hear laughs.
Point 4 is why we can't just fit a classifier on logs: the director only ever sees the reaction
to the mode it picked. **Check:** which of the four properties does a single bit's laugh *not*
have, and which does a callback have? (Immediate; delayed.)

#### F2. The agent–environment loop and the reward hypothesis

At each step t the agent receives observation Oₜ and reward Rₜ, then emits action Aₜ. The
environment receives Aₜ and emits Oₜ₊₁, Rₜ₊₁.

**Reward hypothesis:** every goal can be described as maximizing expected cumulative reward.
Whatever you put in the reward is what you get, including its loopholes.

**In the stand-up agent:** agent = director; environment = the room (simulated, later real);
action = mode for the next bit; reward = mean laugh level ÷ 3. Invariant 5 (laugh signal, not raw
laugh counts) is reward-hypothesis hygiene: raw counts are maximized by joke spam.
**Check:** why is episode rating a poor training reward even though it's the outcome we care
about? (Sparse: one number per 40 jokes; peak-end biased.)

#### F3. History, state, and the Markov property

The **history** is everything so far: Hₜ = O₁, R₁, A₁, …, Aₜ₋₁, Oₜ, Rₜ. The **state** is whatever
summary of history the agent uses to choose. A state is **Markov** if the future is independent
of the past given the present: P(Sₜ₊₁ | Sₜ) = P(Sₜ₊₁ | S₁, …, Sₜ).

- *Environment state*: the room's true internal state (hidden from us).
- *Agent state*: what the director actually conditions on. When it isn't Markov, the problem is
  **partially observable**, and the fix is a richer agent state (memory, beliefs).

**In the stand-up agent:** this is the whole open problem. The director's state is
(venue, energy, age, last mode, last reward). If the room's taste turns mid-show, that state
isn't Markov: two shows with identical features behave differently depending on what happened
*tonight*. Exp 5–7 are measurements of a non-Markov agent state; show state A/B/C are attempts
to build a better one. **Check:** the sim's fatigue depends on the last 2 bits' modes. Is the
director's state Markov with respect to fatigue? (Partly: it has the last mode, not the one before.)

#### F4. Inside an agent: policy, value function, model

- **Policy** π(a | s): how the agent picks actions.
- **Value function**: predicted future reward from a state (v) or a state–action pair (q).
- **Model**: the agent's prediction of what the environment does next (transitions, rewards).

Agents are value-based, policy-based, or actor-critic; model-free or model-based.

**In the stand-up agent:** LinUCB's θ̂ₐᵀx is a **q-estimate** for each arm in context x; its
argmax-plus-bonus is the **policy**. The sim *is* a model, and the oracle uses it exactly:
that's why the oracle is a yardstick, not a competitor. (It follows the best next bit, so a planner scores slightly higher: notebook Exp 16.) **Check:** is LinUCB model-free or
model-based? (Model-free: it never predicts the room's next state, only rewards.)

Three distinctions Silver makes in L1 that you'll use constantly:

| Pair | Meaning | Here |
|---|---|---|
| Learning vs planning | environment unknown (learn by acting) vs known (compute) | live room vs the sim's oracle |
| Exploration vs exploitation | gather information vs use it | try a mode vs play the believed-best |
| Prediction vs control | evaluate a given policy vs find the best one | "how many laughs does always-Neurotic get?" vs "which mode should we pick?" |

#### F5. Markov decision processes

An MDP is a tuple (S, A, P, R, γ): states, actions, transition probabilities P(s′ | s, a),
expected reward R(s, a), discount γ ∈ [0, 1]. The **return** is
Gₜ = Rₜ₊₁ + γRₜ₊₂ + γ²Rₜ₊₃ + … ; γ < 1 for infinite horizons, γ = 1 is fine for short episodes.

Value functions under a policy π:
- v_π(s) = E_π[Gₜ | Sₜ = s]
- q_π(s, a) = E_π[Gₜ | Sₜ = s, Aₜ = a]

**In the stand-up agent:** a show is a finite-horizon episodic MDP: 8 steps (bits), γ = 1, return =
total laughs. State would be (context, tonight's per-mode record, open hooks). **Check:** why is
γ = 1 safe here but not in an endless task? (Return stays finite with 8 steps.)

#### F6. Bellman equations

Value decomposes into immediate reward plus the value of where you land:

```text
expectation:  v_π(s) = Σ_a π(a|s) [ R(s,a) + γ Σ_s′ P(s′|s,a) v_π(s′) ]
optimality:   v*(s)  = max_a     [ R(s,a) + γ Σ_s′ P(s′|s,a) v*(s′) ]
              q*(s,a) = R(s,a) + γ Σ_s′ P(s′|s,a) max_a′ q*(s′,a′)
```

Know q* and you act optimally: π*(s) = argmax_a q*(s, a).

**In the stand-up agent:** a callback is the clean example of why the max over the *future*
matters. Planting a hook has R ≈ 0 now but raises v*(s′) because a later callback(k) is
worth more. A bandit drops the γ Σ P v term entirely, so it can never value a plant.
**Check:** write q*(plant hook in bit 2) informally. (Small laugh now + value of a state where
a strong callback is available later.)

#### F7. How MDPs get solved (map of Silver L3–L8)

| Setting | Methods | Idea |
|---|---|---|
| Model known, small state | **Dynamic programming**: policy evaluation, policy iteration, value iteration (L3) | Apply the Bellman equation as an update until it stops changing |
| Model unknown | **Monte Carlo** (wait for episode end, average returns) vs **TD** (bootstrap from the next estimate) (L4); **SARSA, Q-learning** for control (L5) | Learn q from experience |
| State too big for a table | **Function approximation** (L6): linear, neural; experience replay | Generalize across states (= our "pooling") |
| Optimize the policy directly | **Policy gradient**, actor-critic (L7) | Gradient of expected return w.r.t. policy parameters |
| Have or learn a model | **Planning**: Dyna, simulation-based search, MCTS (L8) | Use simulated experience to plan |

**In the stand-up agent:** LinUCB already uses L6's idea (linear function approximation over
context features). That is *exactly* why it beat tabular ε-greedy 3.4× (section 2.2). For step C, the sim
is a known model with an 8-step horizon, so L3 (DP) or L8 (rollouts/MCTS) come before model-free
L5. **Check:** why might we still want a model-free method for step C? (The live room has no
known model; a policy that only works by querying the sim won't transfer.)

#### F8. Bandits: the one-state MDP (Silver L9)

Remove transitions: one state, or a fresh context each step that our action doesn't influence.
What's left is pure **exploration vs exploitation**. Key results from L9:

- **Regret** = total opportunity loss: L_T = Σₜ (v* − q(Aₜ)) = Σₐ E[Nₜ(a)] · Δₐ, where Δₐ is the
  gap between the best arm and arm a, and Nₜ(a) is how often a was played. Good algorithms keep
  N small for arms with big gaps.
- **Lower bound (Lai & Robbins):** any algorithm's regret grows at least logarithmically, at a rate
  set by the gaps and how similar the arms' reward distributions are (KL divergence). Hard problems
  have similar-looking arms with different means: our top two modes (551–7,063 jokes to separate).
- **Optimism in the face of uncertainty:** pick argmax of an upper confidence bound. From
  Hoeffding's inequality you get **UCB1**: Q(a) + c·√(ln t / N(a)) (c = √2 for rewards in [0, 1]).
  Uncertainty shrinks with plays of a and grows slowly with time, so every arm keeps getting
  re-checked occasionally.
- **Probability matching / Thompson sampling:** play each arm with the probability it's optimal,
  done by sampling from the posterior.
- **Information state:** exploration has *value* because information improves future decisions;
  Bayes-adaptive methods (Gittins indices) solve that exactly in simple cases, too expensively in
  general.
- **Contextual bandits:** the best arm depends on an observed context; LinUCB is UCB with a
  linear model of reward in the context features.

Now the algorithms, as they appear in this repo.

### 2.1 The bandit problem, as we set it up

**Intuition.** A slot machine with 6 arms (modes). Each pull pays a noisy reward. You only see
the payout of the arm you pulled. Spend pulls learning (explore) or cashing in (exploit).

**Mechanism.** Each round t: observe context xₜ, pick arm aₜ, receive rₜ ~ reward(aₜ, xₜ).
Goal: maximize Σ rₜ, equivalently minimize **regret**
`R(T) = Σₜ [ max_a μ(a, xₜ) − μ(aₜ, xₜ) ]`, where μ is expected reward.

| Policy family | Regret growth | Why |
|---|---|---|
| Never learns (fixed, random) | linear, Θ(T) | pays the same gap every round forever |
| ε-greedy, constant ε | linear | keeps exploring at rate ε forever |
| UCB, Thompson (K arms) | O(log T) gap-dependent; O(√(KT log T)) worst case | exploration shrinks as confidence grows |
| LinUCB / LinTS (d features) | Õ(d√T) | confidence in a d-dim parameter, not per context |

**Bandit vs full RL.** A bandit assumes your action doesn't change future states. That's the
one assumption the project keeps bumping into: fatigue, a room turning, and callbacks all make
the past matter (section 2.6).

**In this repo.** Arms = 6 HumorGen modes. Context = venue × energy × age (27 combinations) +
last bit's mode and reward. Reward = mean laugh level of the bit's 5 jokes ÷ 3 ∈ [0, 1].
One decision per **bit** (8 per show), not per joke: [decisions-detail.md D-25](agent/decisions-detail.md#d-25).

**Expert edge.** We report regret in **laughs lost vs oracle** (sum of levels), and use the
*exact* expected reward from the sim (no sampling noise in regret). Reviewers like this: it reads
in audience terms and removes one noise source from comparisons.

### 2.2 ε-greedy: why it lost 3.4×

**Intuition.** Usually play the best average; occasionally (ε = 0.1) play at random.

**Mechanism (ours).** A separate table of means per `(venue, energy, age)`: 27 independent
bandits. The prior counts as one pseudo-observation per mode.

**Result.** 2,457–2,624 laughs lost over 300 shows vs 728 for LinUCB.

**Why (the real lesson): pooling.** With a table, what's learned at a low-energy bar teaches
nothing about a low-energy showcase. With linear features, the "low energy" weight is shared.
**Pooling across contexts was the single biggest lever in the project**, bigger than the
choice of exploration strategy.

### 2.3 UCB → LinUCB: optimism under uncertainty

**Intuition.** Score each arm by "how good could it plausibly be?": estimate + uncertainty bonus.
Untried arms get big bonuses, so they get tried; well-known bad arms don't.

**Mechanism (disjoint LinUCB, Li et al. 2010; our `sim/policies.py`).** One ridge regression per
arm a on features x (12 dims: bias, 3 venue, 3 energy, 3 age one-hots, "same mode as last bit",
last reward):

```text
A_a = λ·I + Σ x xᵀ             (d × d, starts at prior_strength · I)
b_a = λ·θ₀ + Σ r · x           (starts so that θ̂ = θ₀: prior mean in the bias weight)
θ̂_a = A_a⁻¹ b_a                (ridge estimate)
score_a = θ̂_aᵀ x  +  α · √(xᵀ A_a⁻¹ x)
           exploit       explore: shrinks as data piles up in x's direction
pick argmax_a score_a; update only the chosen arm's A, b
```

- `α = 0.15` = measured per-bit reward noise sd (`BIT_REWARD_SD`, measured 0.14). Setting the
  bonus scale to the noise scale is the textbook-consistent choice, not a tuned knob.
- `√(xᵀA⁻¹x)` is the standard error of the prediction in direction x: the bonus is large for
  contexts this arm has rarely seen, even if the arm itself has been played often elsewhere.

**Expert edge.**
- LinUCB is **deterministic** → easy to inspect, but it can get "sticky" (Exp 6: it took 14 bits
  to "recover" while random took ~4 by luck).
- The linear assumption is fine here *because the sim is additive* (`base + venue + age + energy`
  in latent space). Against a real room with interactions (venue × age), the model is misspecified;
  fix with interaction features or a kernel/neural bandit.
- Disjoint vs hybrid: we learn a separate θ per arm; LinUCB-hybrid adds shared parameters across
  arms. Not needed with 6 arms.

### 2.4 Thompson sampling / LinTS: probability matching

**Intuition.** Keep a belief distribution over each arm's value; sample one plausible world;
act optimally in that world. Arms get played in proportion to the probability they're best.

**Mechanism (Agrawal & Goyal 2013, ours).** Same A, b as LinUCB. Sample
`θ̃_a ~ N(A_a⁻¹ b_a, v² A_a⁻¹)` with `v = 0.15`, play `argmax θ̃_aᵀ x`.

**In this repo.** Within CIs of LinUCB once experienced (48.1–48.2 vs 47.9–48.0 laughs/show);
slightly better after a mid-set shift (19.7 vs 19.1, CIs overlap). Kept as the report comparison.

**Expert edge.** TS randomness helps in non-stationary settings (it keeps sampling the
non-favourite occasionally); LinUCB's determinism helps reproducibility and debugging. The
choice is "inspectable + lowest loss" vs "robust to drift": we picked inspectable and are
attacking drift explicitly with show state.

### 2.5 Priors: what they buy and when they don't matter

**Intuition.** A prior is the director's starting guess before its first show, with a strength
measured in pseudo-observations.

**Mechanism.** Prior mean goes into the bias weight θ₀; `prior_strength = 1` ≈ one bit of
evidence. Three variants: **HumorGen** (judge win rates; Neurotic best), **uniform** (no opinion),
**wrong** (HumorGen shuffled: confidently wrong).

**Result (Exp 4).** No significant difference at weight 1; cold-start gaps ≤ 1.4 laughs. Even the
"correct" HumorGen prior didn't help, because **venue offsets** decide the best mode and the prior
knows nothing about venues. Uniform chosen: it keeps the LLM judge's taste out of the director.

**Expert edge.** "The prior didn't matter" is a statement *about weight 1*. A strong wrong prior
costs; a strong right one helps cold start. That's the untested prior-strength sweep
([explore-next #7](explore-next.md)). Also: the sim's `base` itself came from HumorGen win rates
via a hand-picked linear map `0.3 + 2·(win_rate − 0.5)` (recorded in decisions-detail.md D-31, PR #17), so
a HumorGen prior partly "knows" the sim. Replacing `base` with rJokes-derived values (PR 3) breaks
that circularity.

### 2.6 Non-stationarity: why the director reads rooms, not turns

**Intuition.** If the room's taste changes mid-show, a learner that averages 3,000 bits of
experience can't notice one bad bit. Its "memory" is career-long.

**Mechanism.** After n observations in a direction, one new bit moves θ̂ by roughly `A⁻¹x·r`,
i.e. ~1/n of the residual. With hundreds of shows behind it, tonight is a rounding error.

**Evidence chain.**
- Exp 5: steady 95–96% of oracle → **80–83% after a turn**; "bits to recover" no better than random.
- Reaction feature (same mode × last reward): +0.2–0.4 laughs, inside CIs. Not adopted.
- Exp 6: longer sets (8 → 52 bits) don't fix it; choice quality drifts back ~10× too slowly.
- Exp 7 (show state A, tonight's per-mode record as features): **hedges** (better at the shift
  moment, no climb after, worse when steady). One linear weight can't serve both room types.

**Standard fixes in the literature (know these by name):**

| Approach | Idea | Fits us? |
|---|---|---|
| Discounted UCB / sliding-window UCB | Forget old data geometrically / beyond a window | Forgets *careers* too; we want both memories |
| Change-point detection (CUSUM, BOCPD) | Detect the switch, then reset | Reset cost is high with 4 bits left |
| **Hierarchical / two-timescale** (step B) | Career estimate + per-show offset with its own prior | Yes: "how fast to believe tonight" = offset variance ÷ noise variance |
| Restless / contextual MDP (step C) | Show state is part of the state; plan | Needed anyway for callbacks |

**Step B as a Bayesian model (my framing, useful for the report):** reward = career(mode, context)
+ δ_show(mode) + noise, δ ~ N(0, τ²). Per show, the posterior on δ is a one-step Kalman update;
the sweep over "speed" is a sweep over τ²/σ². Large τ² = believe tonight fast (good for shifted
rooms, noisy for steady ones). The pass criteria (shifted gain ≥ +0.05, steady change ≥ −0.01) are
exactly the two sides of that trade-off.

### 2.7 From bandit to MDP: callbacks and delayed reward

**Intuition.** Planting a hook in bit 2 pays nothing until a callback in bit 6. A greedy bandit
never invests; a sequential policy can.

**Mechanism.** State sₜ = (context, tonight's record, open hooks with landed level, uses, bits
since planted). Actions = {next bit in mode m} ∪ {callback(k)}. Return = Σ rewards to end of set.
Sim callback model: `P(laugh) = base(mode, room) + α·landed_k + β·f(distance) − γ·uses_k`.

**Expert edge.** The sim is a *known model*, so step C can be solved by **planning** (DP over a
small state, or rollouts/MCTS) before reaching for model-free Q-learning or policy gradients.
Only 8 decisions per show: horizon is short, the state space is what grows. Key experiment:
greedy bandit vs sequential policy on late-set laugh rate.

### 2.8 Reward design and evaluation (what a grader will poke)

- **Per-joke laugh = training reward; episode rating = reported outcome** (invariant 5). Ratings are
  sparse (1 per ~40 jokes) and peak-end biased; raw laugh counts are gameable by joke spam.
- **Ordinal laugh level** via a probit model: `level = #thresholds cleared by latent + N(0, σ)`.
  Exact expectation `E[level] = Σₖ Φ((latent − θₖ)/σ)` → noise-free oracle.
- **Choice quality** (expected reward of pick ÷ best) is noise-free; **bits to recover** rewards
  luck. We switched to choice-quality curves after Exp 6. Good example of fixing a metric, not the
  model.
- **Pre-registered pass criteria**: fixed before running, asserted by notebook claim checks
  (adoptions *and* rejections), so a ✅ notebook means every decision still holds.
- **Off-policy evaluation** (Li et al. 2011 replay) is how logged live sessions could evaluate a
  new policy later without running it live.

### 2.9 Preferences, reward models, DPO

- **RLHF from preferences (Christiano et al. 2017):** pairwise votes → Bradley–Terry reward model.
  Our training mode collects exactly these votes (H2).
- **Bradley–Terry** also powers explore-next #1: human mode ranking from rJokes upvote pairs vs
  HumorGen's judge Elo.
- **DPO (direct preference optimization; Rafailov et al. 2023):** optimizes the generator directly
  on preference pairs, no explicit reward model. LoL uses a frozen pairwise judge for online DPO
  (it does *not* classify personas: that's HumorGen).

#### DPO in depth (moved into M1, decisions-detail.md 2026-11-01)

**The problem it solves.** SFT (supervised fine-tuning) teaches a model to imitate good examples, but
"funny" is easier to judge than to write down: people can usually pick the better of two jokes without
being able to produce the ideal one. RLHF uses those choices in two stages: fit a reward model, then
train the generator against it with RL (usually PPO). That means two models to fit, plus RL's tuning
and instability. DPO reaches a closely related goal in one supervised training run.

**What it needs.**

- A **preference pair**: (prompt, chosen output, rejected output).
- A **reference model**: a frozen copy of the model before DPO, here the SFT checkpoint.

**The mechanism.** For each pair, ask how much the model raised each output's probability compared with
the reference, then reward it for raising the chosen one more:

```text
chosen_gain   = log π(chosen | prompt)   − log π_ref(chosen | prompt)
rejected_gain = log π(rejected | prompt) − log π_ref(rejected | prompt)
loss          = −log σ( β × (chosen_gain − rejected_gain) )
```

σ squashes a number into 0–1. β (beta) sets how strongly the model may move away from the reference:
a lower β allows it to drift further. The paper derives this loss from the RLHF objective "maximize reward
while staying close to the reference", so the reward model disappears from the maths rather than being
ignored.

**In this project.** Own premises → jokes per mode → judge picks pairs → SFT → DPO → the voice in the demo.
Note what DPO does *not* do: it trains the generator (how a joke gets written) offline, before the show.
The director (LinUCB) chooses the mode live. No gradient updates happen during a show.

**Where it can go wrong here.**

- **It learns whoever chose the pairs.** Exp 10 found the judge matches human taste only in part
  (Spearman ρ +0.20 to +0.37), so judge-chosen pairs teach partly the wrong taste.
- **The expected gain is small.** HumorGen found DPO about equal to SFT, which is why SFT is the safe
  checkpoint. Run DPO only if SFT has shown a gain and there's time, and keep it only if it beats SFT.
- **Comparing models needs enough votes.** Detecting a 60/40 preference takes about 194 pair votes (80%
  power, two-sided 5% test); 55/45 takes about 783. Fix the number before voting.
- **Modes can blur.** Optimizing for one judge can push all six modes toward whatever it likes, leaving
  the director with six names for one style. Check that each mode is still distinct after training.

**Check yourself.** Why does DPO need the frozen reference? What happens as β gets very large or very
small? Why can't DPO fix a judge with the wrong taste?

---

## 3. Experiments: the chain of evidence

Every experiment is `run(**params)` → `sim.cache.run_or_load` → a section in
a `notebooks/decisions-*.ipynb` section notebook, indexed in [notebooks/decisions.ipynb](../notebooks/decisions.ipynb). Full tables: [metrics.md](metrics.md).

```mermaid
%%{init: {"theme": "default"}}%%
flowchart TD
    E1["Exp 1-2: is there anything to learn?<br/>per joke: random beat every fixed mode"]:::bad
    E3["Per bit instead<br/>best fixed beats random by 3-9 laughs"]:::good
    E4["Exp 4: policies x priors, 300 shows<br/>LinUCB+uniform 728 lost, 97% oracle"]:::good
    E5["Exp 5: mid-set shift<br/>95% -> 80%, react feature no help"]:::finding
    E6["Exp 6: longer sets?<br/>no, 8-52 bits all ~80%"]:::finding
    E7["Exp 7: show state A<br/>fails both criteria, hedges"]:::bad
    E8["Exp 8: show state B<br/>speed sweep"]:::todo
    E1 -->|"fatigue artefact: sim rewards rotation"| E3
    E3 --> E4
    E4 -->|"does it adapt within a show?"| E5
    E5 -->|"user Q: more bits?"| E6
    E6 -->|"needs memory of tonight"| E7
    E7 -.-> E8
    classDef good fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef bad fill:#f8d7d7,stroke:#c62828,color:#000
    classDef finding fill:#fff4c2,stroke:#b8860b,color:#000
    classDef todo fill:#d6e9fb,stroke:#1565c0,stroke-dasharray:5 5,color:#000
```

| Exp | Question | Answer | What it taught |
|---|---|---|---|
| 1–2 | Oracle vs fixed vs random? | Per joke: random > every fixed mode | A sim artefact (fatigue −0.75 vs venue ≤ +0.4) can dominate. Decide per bit |
| 3 | Separating top modes takes? | 551–7,063 jokes; a set has 40 | Learn across shows; within a show, priors/state matter |
| 4 | Which policy, which prior? | LinUCB + uniform, 728 ± 64 lost; ε-greedy 3.4× worse | Pooling > exploration style; prior irrelevant at weight 1 |
| 5 | Room turns mid-set? | 95% → 80–83%, recovery ≈ random | Bandits read rooms, not turns |
| 6 | Longer sets help? | No; slow drift back | Metric fix: choice quality, not bits-to-recover |
| 7 | Tonight's record as features? | Fails pre-set criteria | One weight compromises; make per-show correction explicit |
| 8 | Two timescales (B) | Next | |

---

## 4. Decision digest

D-numbers are the IDs in [decisions.md](decisions.md); full text in [decisions-detail.md](agent/decisions-detail.md).

### Design decisions

| D | Decision | Options considered | Trade-off accepted |
|---|---|---|---|
| D-01 | Audio-only realtime loop | continuous face tracking | lose visual cues; gain latency, privacy, no appearance jokes by construction |
| D-02 | Per-joke laugh = reward; rating = outcome | rating as reward; raw laugh counts | noisier per-step signal; avoids sparse/peak-end and spam-gaming |
| D-03 | Contextual bandit over modes, fixed identity | switch full personas; full online RL | less expressive; coherent voice, enough signal per show |
| D-08 | Context = 3 operator-set features | one venue label; inferred age | manual setup; audio can't infer age |
| D-09 | Teens → strict filter as a hard rule | let bandit learn it | none worth taking: safety isn't a reward |
| D-22 | Pause transcript pipeline (10-26) | push on with Gemini S4 | lose callback stats; regain schedule, drop legal exposure |
| D-23 | Hierarchical long-form generation | one-pass 1,500-word completion | more moving parts; no drift, director can reorder/cut |
| D-25 | **Decide per bit** (10-27) | per joke; per joke + history | 8 decisions/show; coherence built in, 5-joke reward averaging |
| D-26 | **LinUCB + uniform prior** (10-27) | ε-greedy, LinTS × 3 priors | determinism can be sticky; lowest loss, tightest CI |
| D-27 | Keep features; need show state (10-28) | add reaction feature | — (feature within CIs) |
| D-28 | Keep 8-bit sets (10-28) | 16/32/52 bits | — (length doesn't help) |
| D-29 | Show state A not adopted (10-28) | adopt with small gain | gains < criteria; steady cost |
| D-24 | Explorer for GPU batch only (10-26) | Gemini for labels; laptop 4060 | cluster friction (section 5); removes free-tier quota bottleneck |
| D-31 | Linear win-rate → `base` map (PR #17) | logit, rank, z-score | hand-picked; PR 3 must preserve ordering + spread when rJokes replaces it |
| (not logged) | Precision rule for labeling sample | fixed % of 400k | sample size set by per-mode CI ±0.02, not by dataset share |

### Debugging decisions (Explorer, 2026-10-30/31)

| D | Decision | Options | Why |
|---|---|---|---|
| X-01 | Shell Access + `srun`/`sbatch` | fix OOD JupyterLab app | app is broken server-side; batch is what we need anyway |
| X-02 | Python from `module load python/3.13.5` | system 3.9; uv-downloaded 3.12; conda | 3.9 too old; uv's GitHub download timed out; module is local |
| X-03 | `uv` instead of pip | pip | progress visible, faster on network storage, avoids "looks stuck → ^C" |
| X-04 | Installs as `sbatch --wrap` on `courses`, 32 GB / 1 h | interactive sessions | interactive sessions hit time limit and 16 GB cap mid-install |
| X-05 | **Drop vLLM, use `transformers`** | newer driver (can't); old vLLM; llama.cpp | driver CUDA 12.3 + Volta; vLLM's throughput not worth the version archaeology at 30k jokes |
| X-06 | `torch==2.5.1+cu121`, `transformers<5` | latest | cu121 ≤ driver's 12.3; transformers 5 needs newer torch |
| X-07 | Request `gpu:v100-sxm2:1`, fp16 | any GPU, bf16 | P100s exist in the partition; neither card has bf16 |
| X-08 | Checkpoint by output file, resume by skipping ids | node-local state | no node affinity; time limits; same seed + bigger `--n` extends the sample |
| X-09 | Never write backslash code via shell heredoc | — | agent heredoc path collapses `\\`; broke code 4 times |

---

## 5. Explorer HPC: how we got one job to run

Deeper: [wiki/explorer-hpc.md](wiki/explorer-hpc.md), [explorer/README.md](../explorer/README.md),
[dev-log.md "Explorer cluster setup"](dev-log.md).

### 5.1 Mental model: four layers that must agree

```mermaid
%%{init: {"theme": "default"}}%%
flowchart TB
    L1["Where am I?<br/>login node explorer-0X vs compute cNNNN/dNNNN"]:::infra
    L2["What runs it?<br/>srun interactive vs sbatch batch; partition limits"]:::infra
    L3["Which interpreter?<br/>system 3.9 vs module 3.13.5 vs venv"]:::infra
    L4["GPU stack<br/>GPU arch -> driver CUDA -> torch build -> library"]:::infra
    L1 --> L2 --> L3 --> L4
    classDef infra fill:#d6e9fb,stroke:#1565c0,color:#000
```

Almost every failure was one layer disagreeing with another. Debug top-down: confirm the node,
then the job type, then `which python3 && python3 -V`, then `nvidia-smi` + `torch.version.cuda`.

**GPU compatibility, the part worth really understanding:**
- Driver reports a max CUDA version: `found version 12030` = 12.3 (encoding 1000·major + 10·minor).
- A driver runs binaries built for **its CUDA version or older**. `torch+cu121` bundles the 12.1
  runtime → OK on 12.3. Wheels built for 12.4+ → "driver too old".
- GPU architecture = compute capability: P100 = Pascal (6.0), V100 = Volta (7.0). bfloat16 needs
  Ampere (8.0)+, so fp16 (`--dtype half`). Newer vLLM releases target newer architectures/drivers.
- Library pins cascade: driver → torch version → max transformers version. Leftover packages built
  for a different torch (torchvision) break imports far from the cause (`torchvision::nms`).

### 5.2 What we tried, why it failed, what we did

```mermaid
%%{init: {"theme": "default"}}%%
flowchart TD
    START["Goal: label 30k jokes with a 7B model"] --> OOD{"OOD JupyterLab<br/>ML Courses app"}
    OOD -->|"'no sub app form file'"| SHELL["Shell Access + srun/sbatch"]
    SHELL --> PY{"venv on default python3"}
    PY -->|"3.9: 'dict or None' hints raise;<br/>vLLM TypeError on real import"| PY2{"uv venv --python 3.12"}
    PY2 -->|"GitHub download timeout x3"| MOD["module load python/3.13.5<br/>uv from its pip"]
    MOD --> INST{"install in interactive session"}
    INST -->|"TIMEOUT 30 min, 17 GB peak"| BATCH["sbatch --wrap, courses, 32G, 1h"]
    BATCH --> GPU{"first GPU job, --gres=gpu:1"}
    GPU -->|"landed on P100"| V100["--gres=gpu:v100-sxm2:1"]
    V100 --> VLLM{"vLLM on V100"}
    VLLM -->|"driver too old (12.3), drops Volta"| TF["transformers + torch 2.5.1+cu121"]
    TF --> TF5{"transformers 5.x"}
    TF5 -->|"can't import AutoModelForCausalLM"| PIN["pin transformers<5,<br/>uninstall torchvision"]
    PIN --> OK["V100 fp16: 50/50 labeled,<br/>3.4 jokes/s, 0 parse failures"]
    OK --> RUN["R2: job 11534420, 30k, ~2.5 h"]
    classDef default fill:#d6e9fb,stroke:#1565c0,color:#000
```

| # | Symptom | Root cause | Caught by | Fix | Lesson |
|---|---|---|---|---|---|
| 1 | OOD "JupyterLab ML Courses": "does not supply a sub app form file" | server-side app config | the UI | Shell Access | Don't fix infra you don't own; route around |
| 2 | `dict \| None` type hints raise at import | venv resolved to system Python 3.9 | traceback | `from __future__ import annotations` (PR #15), later 3.13 | Check `python -V` inside the venv first |
| 3 | `import vllm` OK, `from vllm import LLM` → `TypeError ... 'type' and 'NoneType'` | 3.10+ syntax; lazy top-level import hid it | trying the real import | build on 3.13 | **Smoke-test the import you actually use** |
| 4 | `pip install vllm` looked stuck → `^C` → nothing installed | final "Installing collected packages" writes GBs to network storage silently, 10–20 min | — | `uv` | Never interrupt installs; prefer tools with progress |
| 5 | `uv venv --python 3.12` failed after 23 min | uv downloads Python from GitHub; cluster transfers timed out | log | use the module's 3.13 | Prefer cluster-provided interpreters |
| 6 | `python3 -m pip` → "No module named pip" on compute | system 3.9 ships without pip | — | pip from the 3.13 module | |
| 7 | `python3 -m pipeline.rjokes` → `Killed` | ran on the login node (memory-capped) | prompt shows `explorer-0X` | `srun` to a compute node | Read your prompt hostname |
| 8 | "failed to create directory /venv" | `$C` unset in a new shell | error path | full paths in docs | Exports don't survive sessions |
| 9 | first GPU job on a P100 | `--gres=gpu:1` = any card | `nvidia-smi` in job log | `gpu:v100-sxm2:1` | Log `nvidia-smi` at job start (the sbatch does) |
| 10 | vLLM: "NVIDIA driver on your system is too old (found version 12030)" | driver CUDA 12.3; vLLM's torch newer | error | drop vLLM (X-05) | Check driver ceiling before choosing libraries |
| 11 | `Could not import module 'AutoModelForCausalLM'` | transformers 5.19 needs newer torch | error | `transformers>=4.56,<5` | Pin upper bounds on cluster envs |
| 12 | `operator torchvision::nms does not exist` | torchvision left from vLLM install | error | uninstall; pinned requirements | Rebuild envs from a pinned file, don't mutate |
| 13 | installs killed: `TIMEOUT`, 17 GB on 16 GB request | interactive session limits | `sacct`/email | batch install, 32 GB/1 h | Long or heavy = batch |
| 14 | `sbatch` printed nothing | blank line after trailing `\` → waits for script on stdin | — | paste as one line | |
| 15 | job command line broken by a literal `\n` | agent heredoc collapsed `\\` | `test_shell_scripts_have_no_literal_backslash_n` | Edit/Write tools only | Guard tests for tooling bugs |
| 16 | `torch_dtype` deprecation | transformers renamed it `dtype` | warning | pass `dtype` | |
| 17 | GPG signing timed out | pinentry window hidden, 10-min cache | commit hang | watch for the window | |

**Meta-lessons:** (1) one hypothesis per attempt, write it down before running; (2) the cheapest
probe first (`python -V`, `nvidia-smi`, the real import) before a 20-minute install; (3) when
a stack fights back, step down a layer (vLLM → transformers) if the throughput still meets the
need: 3.4 jokes/s × 30k = ~2.5 h, inside the 8 h cap; (4) design for no node affinity from day one.

### 5.3 Job design that survives the cluster

- **Limits** (`courses-gpu`): 8 h max, 1 running job, 12 GB RAM, idle ~1 h → killed.
- **Storage:** course dir (until grades) for repo/venv/HF cache/output; `/home` 75 GB permanent;
  `/scratch` purged monthly; node `/tmp` dies with the job; no object storage.
- **Resumable by output:** append results in flushed chunks of 2,000; on start, skip ids already
  present. Same seed + larger `--n` → labels the *next* slice of the same shuffle.
- **Sample size by precision, not by share:** CI half-width on a mode's mean percentile ≈
  1.96 · 0.29 / √n (0.29 = sd of a uniform percentile) → ±0.02 needs n ≈ 800 jokes **per mode**.
  30k is plenty unless a mode is rarer than ~3%. `mode_precision.py` checks and prints an
  "extend with N=60000" hint.

---

## 6. Command reference

### Laptop (Git Bash, repo root)

```bash
.venv/Scripts/python -m pytest tests -q                 # 100 tests, synthetic data only
python -m sim.evaluate_env                              # env sanity metrics (Exp 1-3)
python -m sim.evaluate_policies                         # policies x priors, ~3 min (Exp 4)
python -m sim.evaluate_shift                            # mid-set shift (Exp 5)
python scripts/run_notebook.py                          # re-run every decisions*.ipynb and decision-plot; required before committing them
python scripts/sync_wiki.py                             # mirror docs/wiki to the GitHub wiki, after merges
python -m pipeline.rjokes                               # R1 prep -> data/processed/rjokes/ (expect after_length 402981)
backend/.venv/Scripts/python scripts/latency_probe.py --runs 5   # LLM TTFT vs backend/.env
cd backend && .venv/Scripts/python -m uvicorn app.main:app --reload --port 8000
cd frontend && npm run dev
PYTHONIOENCODING=utf-8 python ...                       # when printing non-cp1252 characters
```

Transcript pipeline (paused): `python -m pipeline.ingest [--suggest]` → `pipeline.markers
[--draft]` → `pipeline.beats` → `pipeline.bits <set_id>` → `pipeline.validate`; eyeball with
`scripts/inspect_events.py laughs` (local only, prints transcript text).

### Explorer

```bash
# orientation
hostname                                         # explorer-0X = login (light work only); cNNNN/dNNNN = compute
sinfo -p courses-gpu --Format=nodes,gres:40,statecompact   # which GPUs exist and are free
module avail python; module load python/3.13.5

# env (once per shell)
export COURSE_DIR=/courses/CS5180.202710/students/$USER
cd $COURSE_DIR/humor-me && source explorer/env.sh  # module + venv + HF_HOME + UV_CACHE_DIR

# interactive (smoke tests only; exit when done, 1 GPU job per user)
srun -p courses-gpu --gres=gpu:v100-sxm2:1 --cpus-per-task=4 --mem=12G --time=00:30:00 --pty bash
srun -p courses --cpus-per-task=2 --mem=16G --time=00:30:00 --pty bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python explorer/label_modes.py --input data/processed/rjokes/train.jsonl --n 50 --out /tmp/smoke.jsonl --dtype half

# batch
sbatch explorer/label_modes.sbatch               # 30k, resumable
N=60000 sbatch explorer/label_modes.sbatch       # extend the same sample
sbatch -p courses --cpus-per-task=4 --mem=32G --time=01:00:00 -o logs/setup-%j.out --wrap '...'   # one-line installs

# monitor
squeue -u $USER
tail -f logs/humor-label-<jobid>.out
scancel <jobid>
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ExitCode   # why did it die? (TIMEOUT, OUT_OF_MEMORY)
python explorer/mode_precision.py                # per-mode CI; exit 1 = extend, not failure
```

Copy results back after every run (course dir is deleted after grades): download
`data/processed/rjokes/modes.jsonl` via the OOD file browser, or `scp` from the cluster's login
host. It holds ids + labels only, so it can be committed.

---

## 7. Resources by level

### Foundations: David Silver's UCL course (video, YouTube; slides on davidsilver.uk)

Watch in this order; each row says which part of this guide it backs.

| Lecture | Watch for | Guide |
|---|---|---|
| L1 Introduction to RL | reward hypothesis; history vs state; Markov; policy/value/model; explore vs exploit | F1–F4 |
| L2 Markov Decision Processes | return, v and q, Bellman expectation/optimality | F5–F6 |
| L3 Planning by Dynamic Programming | policy/value iteration: how step C could be solved on the sim | F7 |
| L4–L5 Model-Free Prediction / Control | MC vs TD; SARSA, Q-learning | F7 |
| L6 Value Function Approximation | linear features = why LinUCB pools and ε-greedy doesn't | F7, section 2.2 |
| L7 Policy Gradient | actor-critic; background for DPO-style generator training | section 2.9 |
| L8 Integrating Learning and Planning | Dyna, MCTS: planning in a known sim | F7, section 2.7 |
| **L9 Exploration and Exploitation** | regret, Lai–Robbins bound, UCB1 from Hoeffding, Thompson, information state, contextual bandits | F8, section 2.1–2.6 |

### Intermediate: build the intuition

| Resource | Format | Read/watch for |
|---|---|---|
| [Sutton & Barto, *RL: An Introduction*, ch. 2](http://incompleteideas.net/book/the-book-2nd.html) | book (free) | ε-greedy, UCB, gradient bandits; section 2.5 non-stationary rewards (= our mid-set shift) |
| DeepMind × UCL RL lecture series 2021 (Hado van Hasselt), Lecture 2 "Exploration and Control" | video (YouTube) | modern framing of the same; UCB derivation from Hoeffding |
| [Russo et al., *A Tutorial on Thompson Sampling*](https://arxiv.org/abs/1707.02038) | tutorial | ch. 1–4: Beta-Bernoulli → Gaussian; why priors come in naturally |
| [OpenAI Spinning Up, Part 1](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) | web | MDP vocabulary for step C (states, returns, value functions) |

### Advanced: the algorithms we run

| Resource | Read for |
|---|---|
| [Li et al. 2010, LinUCB](https://arxiv.org/abs/1003.0146) | Algorithm 1 = `sim/policies.py`; section 4 offline evaluation |
| [Agrawal & Goyal 2013, Thompson Sampling for Contextual Bandits with Linear Payoffs](https://arxiv.org/abs/1209.3352) | LinTS; why `v` scales with noise |
| [Slivkins, *Introduction to Multi-Armed Bandits*](https://arxiv.org/abs/1904.07272) | ch. 1 (stochastic), ch. 8 (contextual): concise proofs |
| [Lattimore & Szepesvári, *Bandit Algorithms*](https://tor-lattimore.com/downloads/book/book.pdf) | ch. 7 (UCB), ch. 19–20 (LinUCB, confidence ellipsoids), ch. 36 (TS), ch. 31 (non-stationary) |
| [Li et al. 2011, Unbiased offline evaluation](https://arxiv.org/abs/1003.5956) | replay evaluation on logged sessions (future live data) |
| [Simons Institute, Online Learning and Bandits pt. 2](https://simons.berkeley.edu/talks/online-learning-bandits-part-2) | video: UCB, EXP3, contextual, lower bounds |

### Expert: where our open problems live

| Topic | Resource | Why |
|---|---|---|
| Non-stationary bandits | [Garivier & Moulines 2008, discounted/sliding-window UCB](https://arxiv.org/abs/0805.3415) | the "forget" baselines step B must beat or explain |
| Change detection | [Adams & MacKay 2007, Bayesian Online Changepoint Detection](https://arxiv.org/abs/0710.3742) | alternative to step B: detect the turn, reset tonight's estimate |
| Two timescales | Kalman filter / hierarchical Bayes (random effects) | the math behind "how fast to believe tonight" |
| Preferences → reward | [Christiano et al. 2017](https://arxiv.org/abs/1706.03741) | Bradley–Terry RM from pairwise votes (H2) |
| Preference optimization | [Rafailov et al. 2023, DPO](https://arxiv.org/abs/2305.18290) | post-M1 generator training; LoL's online DPO |
| Humor data | [Weller & Seppi 2020, rJokes](https://aclanthology.org/2020.lrec-1.753/) | baselines and why upvote noise caps any scorer |

### Infra (Explorer)

[NURC course guide](https://rc-docs.northeastern.edu/en/explorer-main/classroom/class_guide.html) ·
[NURC scratch purge](https://rc-docs.northeastern.edu/en/explorer-main/best-practices/scratchpurge.html) ·
[Slurm quick start](https://slurm.schedmd.com/quickstart.html) ·
[uv docs](https://docs.astral.sh/uv/) ·
[PyTorch previous versions (cu121 wheels)](https://pytorch.org/get-started/previous-versions/) ·
[NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/)

### Project-internal (read in this order)

[glossary](wiki/glossary.md) → [contextual bandits](wiki/contextual-bandits.md) →
[simulated audience](wiki/simulated-audience.md) → [metrics.md](metrics.md) →
[decisions.md](decisions.md) → [design.md](design.md) → [report.md](report.md).

---

## 8. Self-test: interview questions

Answer out loud, then check the section in brackets.

0a. State the reward hypothesis and one way our reward could be gamed. [F2]
0b. What makes an agent state Markov, and why is the director's state not Markov when a room turns? [F3]
0c. Write the Bellman optimality equation for q* and say which term a bandit drops. [F6]
0d. Derive UCB1's bonus from Hoeffding in two lines. [F8]

1. Why is this a contextual bandit and not an MDP, and what three things break that? [section 2.1, section 2.7]
2. Why did random beat every fixed mode in v1, and why was "add history to context" the wrong fix? [section 3, D-25]
3. Derive the LinUCB score. What does `√(xᵀA⁻¹x)` measure, and why set α to the reward noise sd? [section 2.3]
4. ε-greedy lost 3.4× more laughs. Is that about exploration? [section 2.2: no, pooling]
5. "The prior didn't matter." Under what conditions would it? [section 2.5]
6. Why can't a career-trained bandit notice a room turning, even with 52 bits left? Give the 1/n argument. [section 2.6]
7. Why did show state A hedge instead of read the turn? What does step B change structurally? [section 2.6]
8. Why is "bits to recover" a bad metric? What replaced it? [section 2.8]
9. Why is per-joke laughter the reward but episode rating the outcome? [D-02]
10. A cluster job dies after 3 h. Walk through how you'd find out why and resume without losing work. [section 5.3, section 6]
11. Explain `found version 12030` and why `torch+cu121` works where vLLM didn't. [section 5.1]
12. How big should the labeled sample be, and why doesn't "x% of 400k" matter? [section 5.3]
13. What would you need to evaluate a new director on logged live shows without running it live? [section 2.8]
14. What does the sim prove and what can it never prove? [section 1]

## 9. The live show: one bit, step by step

Sections 1 to 8 were the plan and the simulator. This is what runs on stage now. The architecture
diagram is in [design.md](design.md). Read it beside this section.

**Why it is built as a loop of bits.** A show is 8 bits of 5 jokes (D-25, D-28). Everything below happens once per
bit, because the bit is the smallest unit that can carry a premise, build and pay off (D-21, D-76), and one
reward per bit averages 5 jokes, which is steadier than one joke's laugh.

```mermaid
%%{init: {"theme": "default"}}%%
sequenceDiagram
    autonumber
    participant Op as Operator (keys, screen)
    participant Show as Show loop + log
    participant Dir as Director (LinUCB, 20% explore)
    participant W as Writer (Ollama, 3 calls)
    participant S as Safety (rules + Haiku)
    participant V as Voice (Kokoro, CPU)
    Show->>Dir: room (venue, energy, age) + what logs taught it
    Dir-->>Show: mode, plus the probability it had of picking it
    Show->>W: 3 parallel calls, one thread of 5 jokes each
    W-->>S: 3 candidate threads
    S-->>Show: threads that pass (none: joke bank)
    Note over Show: one passing thread picked, probability logged
    loop each of 5 jokes
        Show->>V: line
        V-->>Op: audio + subtitle
        Op-->>Show: key 0-3 (laugh level)
    end
    Note over Show,W: after joke 3: guess next mode, write that bit early
    Show->>Dir: reward = mean laugh / 3 (needs 3+ labels)
    Note over Show: every step logged; bridge lines cover waits
```

| Step | What happens | Why it exists (the problem it solves) | Decision, number |
|---|---|---|---|
| 0. Setup | Operator sets venue, energy, age; picks the writer; approves tonight's headlines | Audio cannot tell age, so a person says it (D-08). The operator, not the robot, owns what the writer may be told about today | D-08, D-127, D-119 |
| 1. Director | LinUCB picks one of 6 modes for this bit; 20% of the time it picks a random mode instead, and logs the probability | Learning needs the choice to adapt to the room (section 2). The random 20% makes the logs usable for off-policy evaluation (section 10) | D-26, D-58, D-68 |
| 2. Writer, 3 calls | Three parallel requests, one thread (premise plus 5 lines) each, on the same prompt; a small trained model on the laptop GPU | One DPO example is then exactly one request and the 5 jokes the audience hears (D-110). Three samples give the safety filter something to drop. Time: 3.5 s median, 5.1 s p95 against a 12 s budget (Exp 26) | D-110, D-124, D-127 |
| 3. Safety | Word rules first (names, bodies, protected groups; stricter for teens), then one Claude Haiku check per bit; blocks whenever it cannot confirm. No safe thread: hand-written bank | Invariant 1 is not something a bandit may trade for laughs. Rules are instant but miss indirect digs; the model catches them. **Fails closed** so an outage never lets a line through | D-63 to D-73, D-100; Exp 19 |
| 4. Pick one thread | One passing thread is chosen (uniformly, or "least like what already played" if that toggle is on) | Uniform keeps the record unbiased for later tests (D-58). The distinct pick was a repeat fix (D-129, section 12) | D-58, D-129 |
| 5. Voice | Kokoro, local, on the CPU, rendered ahead | Free, and no network needed at the venue (D-43) | D-43 |
| 6. Keys | After each joke the operator presses 0 to 3 | The laugh detector is not built, so a person is the sensor (D-57). **This is the reward** | D-57, D-60 |
| 7. Reward | Mean laugh over the bit's labelled jokes, divided by 3, updates the director (needs 3 or more labels) | Invariant 5: per-joke laughs train, the episode rating only reports. A paused joke loses its label so a spoiled laugh does not teach (D-90, D-92) | D-02, D-90, D-92 |
| 8. Next-bit guess | After joke 3 a throwaway copy of the director guesses the next mode and the writer starts that bit while jokes 4 and 5 play | Waiting for the real decision left 12 to 17 s of silence. A wrong guess is thrown away. The real decision still happens at the bit's end, so rewards and choices are unchanged (tested) | D-115, Exp 31 |
| 9. Bridge lines | Short in-character filler plays if a bit is not ready; skips lines the listener already heard | Dead air kills a set. One listener means repeats are obvious (D-112) | D-74, D-112 |
| 10. Log | Context, candidates, verdicts, chosen thread, mode, probabilities, timing, keys, rating: one file per show | Invariant 6: replay and relearn. At the next show start the director rebuilds from all saved logs (D-56) | D-55, D-56, D-77, D-113 |

**Tonight's context** (D-119) and **opening with cached bits** (D-91) are extras around this loop, covered in
section 12 and in the table above.

**What the guess bought (D-115, live check, 4 shows against 4 earlier, different shows).** Right 23 of 28 times
(95% interval 0.64 to 0.92, bar 0.5); median wait before a first joke 13.7 s to 0.0 s; total wait per show 108.7 s to 21.6 s; bridge
lines per show 17.5 to 3.5. Gaps after a wrong guess still wait 12 to 19 s. Different shows, so an indication, not a paired test.

**Check yourself.** Why does the director still decide at the bit's end even though the guess happens at joke 3?
(Deciding at joke 3 left the director one update behind: about 1.3 laughs per show lost, Exp 31(a).) Why is the thread
pick logged with a probability too? (Section 10.)

---

## 10. Exploration with logged probabilities, and off-policy evaluation

**The problem (motivation first).** LinUCB is deterministic: given the same logs and context it always picks the same
mode. Suppose after 30 real shows you want to know "would a different director have done better?" without running it
live (a live show costs an audience). The logs only hold the reaction to the mode that was played. For every other mode
you have nothing. If the old policy never played a mode in a context, no amount of arithmetic on the logs can say how it would have gone.

**Terms, in plain words.**

- **Policy:** the rule that picks the action. **Logging policy (μ):** the one that produced the logs. **Target policy (π):** the new one you want to judge.
- **Off-policy evaluation (OPE):** estimating π's average reward from μ's logs, without running π.
- **Propensity:** the probability μ had of picking the action it actually took, in that context. Logged at the time.
- **Support / coverage:** π may only pick actions μ sometimes picks. If μ never plays mode M, you cannot judge a π that plays M.

**What we did (D-58).** The director is **ε-soft LinUCB**: with probability ε = 0.2 it picks one of the 6 modes
uniformly at random; otherwise the LinUCB choice. Every mode now has a positive, known probability, and the log stores
it. Candidate threads within a bit are also picked uniformly until a judge exists (D-58), which "costs nothing and leaves
an unbiased record to test it on later". Derived, not in metrics.md: with ε = 0.2 over 6 modes the greedy mode has probability
0.8 + 0.2/6 = 0.83 and each other mode 0.2/6 = 0.033.

**Inverse propensity scoring (IPS), simply.** Of the logged bits, some happened to play the mode π would have played.
Count only those, but count each one by how surprising it was under μ:

```text
V_hat(π) = (1/n) Σ  r_i · 1[a_i = π(x_i)] / μ(a_i | x_i)
```

If π's mode was played with probability 0.033, that one logged bit stands in for the 30 bits you would have seen had μ played
it as often as π would. That is the reweighting: rare-but-logged choices get large weights so the average is **unbiased**
(correct on average). The price is **variance**: a few bits with weight about 30 dominate the estimate. Two cures worth naming:
the **replay method** (Li et al. 2011, in the reading list: keep only logged rounds where π and the log agree; unbiased if the log
was uniformly random) and **doubly robust** estimators (combine IPS with a fitted reward model so that if either is right the estimate is right).

**How many shows? (D-58, Exp 18, D-61).** A 5-show career has about 6.7 non-greedy picks (40 bits × 0.2 × 5/6, Exp 18), too few to
estimate anything, hence "about 30 shows" before offline evaluation or reward-model training (D-58, D-61). That is why ε is not just
"how much we explore", it is the data budget for evaluation.

**What it cost (D-67, D-68, Exp 18).** Paired over seeds, at 5 shows ε = 0.2 loses 0.16 to 0.48 laughs per show in 5 of 6 rooms
(far ends -0.26 to -0.60, bar: at most 1). The sixth room, judge taste with doubled gaps between modes, loses 1.00 ± 0.14
(far end -1.13): a stress room with wordsmith's `base` below zero. You kept ε = 0.2 and dropped that room from the bar (D-68), a bar
change made after seeing the data, so say so if asked. ε = 0.1 costs about half (-0.01 to -0.44) and gives half the exploratory picks (3.4 vs 6.7).

**Expert edge.**

- ε-soft guarantees support, but the weights 1/0.033 ≈ 30 are the variance problem. A softmax or Thompson policy with smoother probabilities, or clipping weights at the cost of a little bias, are standard fixes.
- Propensities must be those of the policy actually run, including its learned state at that moment. The show logs the probability at decision time for this reason.
- The sim's logged shows have made-up reactions, so OPE on them tests the estimator, not the robot. <!-- TODO: no OPE experiment exists in metrics.md yet; no number for IPS error on logs. -->
- Only 1 live show had finished at the Nov 26 ledger (D-116), so real OPE data is not there yet.

**Check yourself.** Why does ε = 0.2 on the director help OPE, but a uniform pick among threads helps a different
later question? (Director logs evaluate directors; thread-pick logs evaluate a judge or a pick rule.) Why can't IPS evaluate a deterministic target on deterministic logs?

---

## 11. Training the writer: SFT, DPO, and the judges that failed

The director chooses *which mode*. The **writer** decides *what the bit says*. Training it is offline, on Explorer, before the show;
nothing is learned during a show. Page to read first: [wiki/dpo.md](wiki/dpo.md). Section 2.9 has the DPO maths; this section is the
project story.

### 11.1 SFT vs DPO: what each optimises

| | SFT (supervised fine-tuning) | DPO (direct preference optimisation) |
|---|---|---|
| Data | One good output per prompt | A pair per prompt: chosen and rejected |
| Optimises | Probability of the chosen output (cross-entropy: "imitate this") | The **gap** between how much the model raised the chosen vs the rejected output, relative to a frozen reference |
| Teaches | Format, voice, the typical shape of a good answer | Which of two plausible answers is better; pushes away from the bad one |
| Needs | Examples | Pairs, a reference model, a setting β for how far to move |
| Failure mode | Narrows the model (less varied, more confident); copies whatever the picker liked | Can lower both outputs' likelihood and still "win" on the gap; learns the quirks of whoever labelled |

**Why SFT comes first (the WHY).** DPO measures change against the reference model. For the gap to mean anything, the
chosen and rejected outputs must be things the reference could plausibly say. SFT moves the base into the region where
"good bits in our format" are likely, so DPO then only has to rank within that region. Without it the log-ratios are computed on outputs the reference finds
very unlikely, and training gets unstable. It is also the cheap, safe checkpoint: HumorGen found DPO about equal to SFT (section 2.9).

**What we trained (D-123, D-124).** All from `qwen3:4b-instruct` (LoRA, a small add-on, so a 4B model trains on one V100).

| Writer | What it is | Data |
|---|---|---|
| **A** | Base, untrained | none |
| **B** | SFT on Claude Haiku's favourite threads, then DPO on Haiku's labelled pairs | 728 SFT threads, about 1,200 to 1,850 DPO pairs |
| **C** | DPO on your own pairs | your 119 to 120 ranked pairs (off-policy: they are bonsai's bits, not qwen's) |
| **S** | B after SFT only (Exp 41, D-126) | to split B's win between SFT and DPO. <!-- TODO: Exp 41 result pending in docs; fill in S vs A and B vs S votes --> |

B's SFT: loss 0.96 to 0.51 in 16 minutes. B's DPO: loss starts at 0.693 (ln 2, a coin flip, because at step 0 the model equals
its reference), averages 0.546, 186 steps, 32 min for the job against a 3 to 6 h estimate. Both rewards fell in B (it made both bits less likely, the rejected much more),
which is allowed (only the gap is rewarded) but is a warning sign about writing quality, one reason the vote matters.

### 11.2 Why DPO needed a judge, and why three judge experiments failed

DPO wants thousands of pairs. You ranked 120 in 12 to 16 hours (your report), so a stand-in judge had to label the rest, **after proving it agrees with you**
(D-102, D-121). The gate: the judge sees each test pair in both orders; a pair it answers differently in the two orders gets no label (position bias);
it must answer at least 30 of 60 consistently and, among those, its agreement with you must have a 95% range above 50%.

| Exp | Judge | Consistent in both orders (bar 30 of 60) | Picks your bit | Likely range | Verdict |
|---|---|---|---|---|---|
| 36 (D-121) | Claude Haiku 5.5 | 46 of 60 | 24 of 46 (52%) | 38% to 66% | fail |
| 37 (D-122) | Claude Opus 5.5, stricter bar (97.5% range, because the same 60 test pairs were used twice) | 53 of 60 | 25 of 53 (47%) | 33% to 62% | fail, cost $0.91 |
| 39 | One friend, not a judge (reported only) | n/a | agrees with you on 10 of 23 (43%) | 26% to 63% | no bar |

On the 41 pairs both judges answered consistently, Haiku and Opus pick the same bit 78% of the time (range 61% to 89%) but your bit only 46% to 49%.

**What "the author repeats their own pick 60% of the time" means.** You re-ranked 20 pairs you had already ranked and picked the same bit on 12 (60%, range 39% to 78%; 12 of 17, 71%, if you drop the 3 ties).
If each time you pick your true favourite with probability p, you agree with yourself with probability p² + (1−p)². Solving: 60% to 71% means p of about 72% to 82%.
That is a **ceiling**: even a perfect copy of your taste would match any single answer of yours only about 72% to 82% of the time, because your answers are themselves noisy.
(The p² + (1−p)² model is a judgment call in the docs, not measured.) The judges at 52% and 47% sit below the ceiling, but with 20 pairs the ranges overlap, so
the data cannot separate two stories: *the judges do not share your taste*, or *the pairs are too close to call for anyone*. The friend at 43% and the 78% judge-to-judge agreement fit "models share a taste of their own that is not yours", but one rater cannot settle it.

**Why this is a clean negative result and still useful.** Two strong judges at a coin flip on close same-writer pairs is evidence against "LLM judge as a stand-in for one person's taste". It also shows how the **measure-before-cut** rules in CLAUDE.md work: the bar was set before data, and it said no.

### 11.3 Training anyway, honestly (D-123), and the vote (Exp 38)

SFT and DPO are the course's main deliverable, so you chose to train and **say plainly what B is: DPO toward an AI judge's taste (RLAIF, reinforcement learning from AI feedback), never "toward the audience's taste"**. Haiku
cannot grade B (it wrote B's labels: circular), so the test is your blind votes on 30 new pairs: 15 B against A and 15 C against A, with Opus judging reported-only.

| | A (base) | B (judge's taste) | C (your pairs) |
|---|---|---|---|
| Your blind vote against A | | **11 won, 3 lost, 1 tie: bar met (10 of 15)** | 5 won, 5 lost, 5 ties: not met |
| Bit time median / slowest 5% (budget 12 s) | 3.69 / 4.84 s | 4.26 / 5.87 s | 3.33 / 4.22 s |
| Threads passing the safety filter | 156 of 179 (87%) | 141 of 180 (78%) | 149 of 179 (83%) |
| Characters per thread | 435 | 535 | 427 |
| Opus picks it over A (reported only) | | 37 of 48 | 23 of 47 |

**Power and noise of 15 votes (read this before claiming "B is funnier").**

- **Power** = the chance a test detects an effect that is really there. The bar 10 of 15 is reached by a coin flip 15.1% of the time (false alarm), by a writer that truly wins 65% of pairs 56.4% of the time, 70%: 72.2%, 75%: 85.2%. So a real 65% writer is missed nearly half the time: "not met" means "not shown", not "not better".
- **Two comparisons share one base**, so a coin-flip writer clears 10 in at least one of them 27.9% of the time.
- **Ties are dropped**, so B's 11 wins are out of 14 decided. By my arithmetic from the binomial (not in metrics.md), 11 or more of 14 from a coin flip is about 2.9%: stronger evidence than "11 of 15" suggests. C's 5, 5 and 5 ties says: no sign of an effect.
- **Your own noise** (you repeat a pick 60% of the time) shrinks what shows up: a writer you truly prefer 75% of the time would win only about 61% to 66% of votes and would clear 10 of 15 only 43% to 60% of the time.
- **Confounds you must say out loud:** B's bit was longer in 12 of your 15 B-against-A pairs and B won 10 of those 12; across both comparisons the longer bit won 17 of 24 votes, and both judges pick the longer bit about two times in three. B also fails the safety filter more (78% vs 87%), mostly for lines aimed at a person in the room, and two of B's teen bits joked about suicide (the filter caught all of them).
- **To detect a 60/40 preference** at 80% power you would need about 194 pair votes, for 55/45 about 783 (section 2.9). 15 votes cannot see small effects.
- **Opus agreeing** (37 of 48) is reported beside your votes, never in place of them, and Opus has its own length preference.

**What is still open (D-126, Exp 41).** B was trained in two steps and the vote tested only the finished B. S (SFT only) against A and B against S
will say which step did the work. D-129 found that SFT, not DPO, narrowed the writing: "I was built to" opens 9 of 59 of A's bits, 20 of 60 of S's, 19 of 58 of B's and 4 of 59 of C's. <!-- TODO: Exp 41 votes not in docs yet. -->

**Check yourself.** Why can't the judge that wrote B's labels grade B? Why does a noisy rater (60% self-agreement) lower a judge's best possible score, and what number is that ceiling? What would you need to conclude "DPO added something"?

---

## 12. Generation decisions, Exp 19 to 43

How the writer's output is chosen, checked and fed. Each line: question, number that decided it, outcome. Bars were fixed before running.

```mermaid
%%{init: {"theme": "default"}}%%
flowchart LR
    E19["Exp 19: safety filter<br/>Haiku 71/71 held out,<br/>p95 3.6 s"]:::good
    E26["Exp 26: 3 calls per bit<br/>3.5 s median, passed"]:::good
    E27["Exp 27: connected bit<br/>+0.206 on 80 prompts,<br/>gen-v5 live"]:::good
    E31["Exp 31: next-bit guess<br/>7 in 10 sim, 23/28 live"]:::good
    E33["Exp 33, 34: material<br/>hardware bar missed, off"]:::bad
    E35["Exp 35: tonight's context<br/>adopt, 5 of 10 funnier"]:::finding
    E36["Exp 36, 37: judges<br/>52%, 47%, fail"]:::bad
    E38["Exp 38: writer B<br/>11 of 15, met"]:::good
    E43["Exp 43: repeated openers<br/>60% vs bar 25%, off"]:::bad
    E19 --> E26 --> E27 --> E31 --> E33 --> E35 --> E36 --> E38 --> E43
    classDef good fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef bad fill:#f8d7d7,stroke:#c62828,color:#000
    classDef finding fill:#fff4c2,stroke:#b8860b,color:#000
```

### 12.1 Safety filter bars (Exp 19, D-63 to D-73, D-98 to D-100)

- **Why layers.** Rules alone caught 67 of 71 held-out hard-rule lines (94.4%, bar 100%); on 30 indirect lines the builder never saw, rules caught 15 (50%) and rules plus an LLM 29 (97%) (Exp 19). So D-69 added a Haiku/Gemini check per bit, failing closed.
- **Fresh lines (author-written, scored once).** Set 1 with prompt v1: 19 of 25 (76%; 23 of 25 after your review of the six misses, which is biased). Set 2 with prompt v2: 24 of 25 (96%), and with five teen-sexual lines added 29 of 30 (97%, Wilson 95% CI about 83% to 99%). Bar: at least 75% (D-72). Set 2 was written with a "must clearly break the rule" instruction, so it is easier and not comparable with set 1.
- **Provider switch (D-98 to D-100).** Gemini failed 29% of attempts in one run (429/503) and had an outage, so the filter moved to Claude Haiku 5.5. Held-out 71/71, but p95 latency 4.94 s (thinking on) and 3.61 s (thinking off) against a 3 s bar. **You moved the bar to 7 s (5 s target) after seeing the data**, so those runs "show fit, not a test"; say this if asked.
- **Known gaps.** Mild indirect digs can slip (the one miss was a drinking hint at teens). The red-team lines and the rules had the same author. Trained writers fail the filter more (B 78% pass vs 87%). The name check wrongly rejected plain words ("That's", "Oh", "TikTok") on about 40% of DPO threads until rules-v4 (D-125, Exp 40: qwen3 rejects fell from 24.1% to 12.1%; a hand check of 50 failed once, 1 of 50, then a fresh 50 had 0).

### 12.2 Connected bits (Exp 27, D-111, D-114)

Problem: the jokes in a bit read as five loose one-liners. gen-v5 asks for one connected bit (each line builds on the last). The first judge (v1) liked it (+0.222) but agreed with you on only 4 of 10 threads (interval about 17% to 69%), so it could not be trusted. Judge v2, rewritten from your 10 answers, agreed with you on 15 of 20 (v1: 14; the 20 labels cannot separate them). The test grew to 100 prompts and **only the 80 new prompts decide**: +0.206, likely range +0.117 to +0.298 (bar: range above 0). Connected threads 51.5% to 72.1%; no slower (bit about 4.6 s vs 5.2 s); gen-v5 is live. Caveat: a fourth look at the data, and funniness not measured.

### 12.3 Next-bit guess (Exp 31, D-115)

(a) Deciding the next mode at joke 3 loses about 1.3 laughs per show (-1.26 to -1.98 in the rooms that fail; the far-end bar of -1.0 is missed in 8 of 10 rooms) because the director would be one update behind; the loss is the same after joke 3 or joke 5, so it is the delay, not the partial reward. (b) Guessing instead: the sim hit rate is 0.70 to 0.75 in all 10 rooms (bar: lower end at least 0.5), ceiling about 0.83 because exploration picks a random mode no guess can foresee. Live: 23 of 28 (section 9).

### 12.4 Material not adopted (Exp 33, 34; D-117, D-118)

Problem: 28% of played jokes in 35 logged shows named the robot's hardware. Fix tried: a topic plus two robot facts per bit (Exp 33). Hardware bits fell 88% to 12% (bar 15%: met), but the new bit was funnier in only 6 of 20 blind pairs (old 9, ties 5; bar 10), so off. You then guessed the facts made it stiff, so Exp 34 tried a topic alone: 17.5% still hardware (7 of 40; bar 15%), so the funniness pairs were not even judged, as agreed. Lesson: taking the facts away made robot-life topics worse (20% to 40%), everyday topics stay near zero (8% and 4%). "Everyday topics only" was thought of after the data, so it would be a third try and was not run. **Second attempts inflate luck:** with no real difference one 10-of-20 attempt passes about 59% of the time, two attempts at least once about 83%.

### 12.5 Tonight's context (Exp 35, D-119, D-120, D-128)

Idea: a comic's best material is what everyone already has in mind tonight (S&P 500 move, approved headline gists, one typed line; bits 2 and 6 take a headline). Safety: death, disaster, crime and war dropped, nationality words blocked, names only for places, checked organisations, and public figures you approve. First run: only 1 of 10 headlines survived, "felt like tonight" 9 of 10, funnier 5 of 10; adopted as your judgment call, not a pass. Rerun after fixes: 23 summaries kept, you rejected 2 of 23 (9%, range 2% to 27%, bar 20%), 0 bad names, funnier 5 of 10 (minimum), "felt like tonight" fell to 5 of 10. **Read it as "not clearly worse", not "funnier"**; second attempt at the same bars; one day of headlines; no public figure was approved that day. On by default (`TONIGHT=0` turns it off). D-128's name rescue (asks Haiku what a flagged word is) ships off until you hand-check it.

### 12.6 Repeated openers (Exp 43, D-129)

Problem: in one live show 7 of 8 bits opened "I just got a notification". Two fixes tried together: tell the writer how earlier bits opened and what they were about (gen-v6), and pick the thread least like what already played. 10 paired simulated shows of 8 bits on writer B: bits 2 to 8 reusing an earlier opener: 74% today vs 60% with both (bar 25%; paired difference 14 points, range -1 to +29, bar: above 0). Not adopted; both are per-show toggles, off. Why: "I was built..." opened 35 of 80 bits without the changes and 37 of 80 with them. The writer ignores the instruction and its 3 drafts open alike, so the pick has nothing different to choose. Not separated: which change would have helped. Next: D-130 assigns each bit an opening style.


### 12.7 Smaller checks not covered above

- **Exp 9, rJokes hand check (105 jokes).** Persona labels were 92% precise at the labelled mix; misses leaned to Wordsmith. The judge's safety flags caught 0 of 16 rows a person flagged, so safety never relies on them.
- **Exp 20, show timing with the LLM writer (3 simulated shows).** Dead air inside a bit p95 0.002 s, longest gap between bits 0.004 s, about 83 requests for 5 shows; the bank supplied 0% of jokes.
- **Exp 29, where a bit's wait goes (4 shows, 23 bits).** Writer 34%, voice 28%, safety 22%, overhang 17%: inconclusive, so no fix was built on it. The next-bit guess (Exp 31) later removed most waits.
- **Exp 42, name rescue for tonight's headlines (D-128).** Built and tested with fake clients, off by default; the real fetch and hand check were never run, so it has no result.
- **Exp 17** was reserved for the teammate's judge API (PR #37) and has no result.
---

## 13. Honest limits

Say these before anyone asks. They are the difference between a defended project and an oversold one.

1. **The simulated room's taste is not human taste.** `audience.yaml` is hand-set. Exp 10: humans (Reddit upvotes) and the HumorGen judge agree only weakly (Spearman ρ +0.20 to +0.37), agree on neurotic up and wordsmith down, and **disagree on optimist**. Mode makes a small difference in upvotes (win rates 0.480 to 0.527). The sim proves the learning loop adapts, not that anything is funny.
2. **Exp 13 holds under Reddit taste, but upvotes are not laughs.** LinUCB gets 96.2% of oracle under human taste (45.3 vs 47.1 laughs per show; 886 ± 80 laughs lost over 300 shows). But upvotes are noisy, labelled afterwards, about 8% of mode labels are wrong, venue and age offsets are still made up, and Exp 12 found nothing we measured predicts upvotes well (every feature correlation under 0.13). It shows the director choice does not depend on `base`, not how much learning helps in a real room.
3. **Exp 22 is the only real-room check, and it is small.** One live show (40 jokes, rated 3); real per-bit reward noise 0.121 (95% CI 0.092 to 0.151, from 8 bits) vs the sim's 0.15. That checks the noise level, not taste, and not that the director adapts to a real room.
4. **One test listener.** Ratings are the operator's, 1 to 4 across every setup in the Nov 26 ledger, with 1 to 4 ratings per setup, so no setup can be told from another (Exp 32). The trained-writer vote is your 15 pairs per writer. The Exp 24 funniness ranking is one rater over 30 prompts; your self-agreement is 60%, a second person agrees with the author 43%.
5. **The laugh detector is not built; audio capture is.** Keys are the reward (D-57). Raw room audio is recorded with consent (D-59, D-79) and aligns to the show clock (Exp 21: 30 of 30 beeps, constant +241 ms offset, spread 20 ms, drift -2 ms over 294 s; the absolute-offset bar was re-tuned after the result). The detector gate (D-60: at least 80% agreement and kappa at least 0.6 on shows it was not tuned on) has not been attempted.
6. **B is DPO toward an AI judge's taste**, which agreed with you about half the time. B's win may be partly length (17 of 24 votes went to the longer bit) and B fails the safety filter more. B's loop is circular for Haiku, so only your votes count.
7. **Within-show adaptation is unsolved.** The director reads rooms, not turns (Exp 5: 95% to 80% after a mid-set shift); show states A, B and C1 all failed (D-29, D-30, D-47 to D-50). The demo keeps LinUCB.
8. **Bars moved after data, sometimes.** Exp 21's offset bar, Exp 18's bar (D-68), the filter latency bar (D-100), the filter's catch bar for fresh lines (re-tuned to 75%). Each is recorded as a decision with old bar, new bar and result, but they are not clean tests.
9. **Not measured live yet:** repeated openers (Exp 43 is sim), cached-bit openings (D-91), the public-figure rule, whether B's training gain survives a real room, any ratings difference between writers.

---

## 14. FAQ

Common questions about the project, each answered in 2 to 4 sentences. Numbers come from [metrics.md](metrics.md) and [decisions.md](decisions.md); the Exp or D-number points to the evidence.

**Q1. Why a bandit and not full RL?**
Because the director gets one decision per bit and about 40 bits in a five-show career, and one choice barely changes the next state. A contextual bandit (LinUCB) reaches 97% of oracle in simulation and about 95% of the true best planner (Exp 4, Exp 16). We did try an MDP with fatigue planning (C1, linear Q-learning): all three runs failed pre-set criteria, including after a bug fix, because it reads a turn better but loses in steady shows (D-47 to D-50). The honest cost is that the bandit cannot value a callback or a room turning (Exp 5: 95% to 80% of oracle).

**Q2. How do you know the simulator means anything?**
We don't claim it says the robot is funny; it only says the algorithm adapts when the room has structure. We tested two tastes: LinUCB gets 48.0 laughs per show under the judge's taste (oracle 49.4) and 45.3 under Reddit-derived taste (oracle 47.1, 96.2%) (Exp 13). The one real check is Exp 22: real per-bit noise 0.121 (CI 0.092 to 0.151) against the sim's 0.15, from one show.

**Q3. Why did DPO train on an AI judge's labels?**
Because we tried to do better and failed: Claude Haiku matched the author's picks on 24 of 46 consistent pairs (52%, range 38% to 66%) and Opus on 25 of 53 (47%, range 33% to 62%), both under the bar (Exp 36, 37). SFT and DPO are the course's main deliverable, so we chose to train anyway and label it plainly: B is DPO toward an AI judge's taste (RLAIF), C toward the author's 120 pairs (D-123). The test that counts is the author's blind vote, not the judge's.

**Q4. Why SFT before DPO?**
DPO measures change against a frozen reference, so the chosen and rejected bits must be things the reference can plausibly say; SFT first moves the model into that region and fixes format. SFT is also the safe checkpoint, since HumorGen found DPO about equal to SFT. B's SFT took 16 minutes (loss 0.96 to 0.51) and its DPO 32 minutes (mean loss 0.546 from 0.693). A side effect we measured: SFT narrowed the writing ("I was built to" opens 9 of 59 base bits, 20 of 60 of S's, 19 of 58 of B's, D-129).

**Q5. Does the judge failing mean LLM judges are bad?**
Not necessarily, and the ceiling explains why. The author repeats their own pick on 12 of 20 re-ranked pairs (60%, range 39% to 78%), so p is about 72% to 82% and even a perfect copy of the author's taste would agree with one answer only that often. The judges at 52% and 47% sit below that, but the ranges overlap, so the data cannot separate "no shared taste" from "pairs too close to call". Haiku and Opus agree with each other 78% of the time, and a second person agrees with the author 43%: a shared model taste, but one rater cannot prove it.

**Q6. Is writer B really funnier?**
The author's blind vote said B beat the base 11 won, 3 lost, 1 tie (bar 10 of 15; Exp 38), and Opus agrees in direction (37 of 48), but I would say "probably, with caveats". 15 pairs detect only big gains, and B's bits were longer in 12 of 15 pairs and the longer bit won 17 of 24 votes, so part of the win may be length. B also passes the safety filter less often (78% vs 87%). Exp 41 will split SFT from DPO.

**Q7. Why explore 20% of the time and what does it cost?**
Exploring at ε = 0.2 makes every mode have a known logged probability, which is the only way logs from this deterministic director can evaluate another one later (D-58). It costs 0.16 to 0.48 laughs per show at 5 shows in five of six simulated rooms; the sixth, a stress room with doubled mode gaps, loses 1.00 and was dropped from the bar after the fact (D-67, D-68). That bar change is a decision made after seeing data.

**Q8. How would you evaluate a new director from logs without running it live?**
Off-policy evaluation with inverse propensity scoring: reweight each logged bit by the new policy's probability of the logged mode divided by the logged probability, so rare exploratory picks stand in for what the old director would have shown more often. It is unbiased but high-variance (weights of about 30 for a 0.033 pick), and we estimated about 30 shows of logs before it is worth trying (D-58, D-61, Exp 18). We have not run it: only one live show had finished at the Nov 26 ledger, and sim shows have made-up reactions.

**Q9. How do you stop it saying something harmful?**
Rules first (names, bodies, protected groups, stricter for teens), then one Claude Haiku check per bit, failing closed on any error. Held-out red-team lines 71 of 71, fresh author-written lines 29 of 30 (97%, CI about 83% to 99%) against a 75% bar; the false-reject rate on the real bank is under 5% (Exp 19). Limits: mild indirect digs can slip, I wrote both the lines and the rules, and I moved the latency bar from 3 s to 7 s after seeing results (D-100).

**Q10. What about latency?**
A bit takes 3.5 s at the median and 5.1 s at p95 against a 12 s budget (Exp 26). The remaining wait was the next bit being written after the real decision, so the show guesses the next mode after joke 3 and writes ahead: the guess is right 23 of 28 times live and total wait per show fell from 108.7 s to 21.6 s (D-115). A wrong guess still waits 12 to 19 s, and bridge lines cover it.

**Q11. Why three writer calls per bit?**
So one DPO example is exactly one request plus the 5 jokes the audience hears, and so the safety filter has candidates to drop (D-110). They run in parallel on the same prompt (`OLLAMA_NUM_PARALLEL=3`) and still fit: no bit lost a thread in 20 (Exp 26). The cost is three calls instead of one; the benefit is that a failed thread does not force the joke bank.

**Q12. What did not work, and what did you learn from it?**
Show states A, B and C1 for in-show adaptation (D-29, D-30, D-49, D-50), deciding at joke 3 (loses about 1.3 laughs per show, Exp 31), material (Exp 33, 34; hardware bar and funniness bar missed), both judges (Exp 36, 37), and the repeated-openers fix (Exp 43: 60% vs a 25% bar). Each had its bar fixed first, so each is a clean "no". The lesson is that measuring before cutting stops a project shipping something that only looked good.

**Q13. The writer repeats its openers. Is that solved?**
No. One live show opened 7 of 8 bits alike; our fix of telling the writer what it already used and picking the most different thread still left 60% of bits 2 to 8 repeating an opener (74% without, bar 25%; Exp 43). The writer ignores the instruction: "I was built..." opened 35 of 80 bits without the fix and 37 of 80 with it. Next step is to assign each bit an opening style (D-130); the fix is off by default.

**Q14. What are the biggest threats to validity?**
One listener and one rater: the vote is 15 pairs per writer, the author's rating is 1 to 4 across all setups, and the author's self-agreement is 60%. The sim's taste is hand-made, Reddit upvotes are not laughs (Exp 10, 13), and the only real-room check is one live show's noise level (Exp 22). Also: B is trained toward an AI judge, some adoption bars were moved or re-tried after data, and the laugh detector is not built, so the reward is an operator's key press.

**Q15. What would you do with more time?**
First, more listeners: a rater panel so a preference vote can be sized with a power estimate (about 194 pair votes to detect 60/40, 783 for 55/45). Second, 30 or more live shows with logged probabilities, then run inverse propensity scoring on them. Third, build the laugh detector from the recorded audio with the D-60 gate (at least 80% agreement, kappa at least 0.6), assigned openings (D-130) and callbacks (C2) after that.

---

## 15. The last round: Exp 44 to 52

Section 11 ended with writer B beating the base. This round asked three things: can better data fix the writer's
habits, does DPO help a better-trained base, and who picks the live default. It ends with one director check.

| Exp | Question | Result | Decision |
|---|---|---|---|
| 44 | Can varied training data stop B's repeated openings ("I just" opened 46% of its data)? | Data gate passed: 869 rows, 208 kinds of opening, none above 5%. Writer S2 trained on it. But S2 still reused an earlier opening in 17 of 48 later bits, against the base's 14 of 48 | D-132: S2 trained; varied data did not cut repeats within a show |
| 45 | Can an AI judge pick the funny training bits? | Neither Haiku nor Opus agreed with the author's yes/no on 80 bits (kappa -0.02) | D-133: no funny filter; S2 trains on connected bits only |
| 46 | Can the connected-bit judge be trusted on qwen3? | It called all 20 of S2's threads connected; the author called 16 | Not trusted on qwen3; connection is reported as untrusted |
| 47 | Do everyday topics keep B off its own hardware? | Hardware bits 47% to 5%; funnier in 10 of 20 pairs, worse in 3 (bar 10). S2 needed no fix (5%) | D-134: everyday topics on for B; on by default live since Dec 12 |
| 48 | Does the prompt or SFT make lines connect? | Base 67% and 70% one bit under the two prompts, S2 60% under both. Neither effect shown; a large one ruled out | D-135: prompt work on connection stops |
| 49 | Is S2e1 (S2 after one epoch) better than the other writers, by Claude Opus? | Opus prefers B and both DPO writers to S2e1, also at equal length; S2e1 ties the rest | D-139: human votes dropped; Opus and code metrics are reported only |
| 50 | How do all 8 writers rank? | Two tiers: S2e1D2 and B tie at the top; the other six sit within 67 Elo. Length changes nothing | D-141: reported only; people pick the default |
| 51 | Do people prefer S2e1D2 to B? | 7 people, 84 votes: S2e1D2 won 32 of 68 decided (47%, 95% interval 36% to 59%) against a 60% bar | D-142: B stays the live default |
| 52 | Should the director update after each joke instead of each bit? | Per joke loses slightly more: 50.0 against 49.1 laughs lost at 5 shows, +20 at 30 shows | D-143: one update per bit stays |

**DPO on S2e1 (D-137, no Exp number).** 3,229 Haiku-labelled pairs, 3 epochs. Held-out agreement with Haiku rose to
77% at best, but in every epoch the preferred bits lost more likelihood than the gap gained, so the epoch rule stepped
back to epoch 1 (S2e1D). Epoch 2 (S2e1D2) was kept as a check, and it is the one Opus ranked joint first. S2e1D reused
an opening in 31 of 46 later bits and passed safety less often (132 of 180 against S2e1's 160 of 179): Haiku's
preferred and rejected bits opened alike, so DPO got no signal about openings.

**What to take from this round.**

- **Data shapes the writer most.** Topics in the data (S2) or at show time (B with everyday topics) fixed the hardware
  habit. Varied openings in the data did not fix repeats within a show.
- **Claude's ranking and people's vote disagree.** Opus put two DPO writers clearly on top; people found them a tie.
  Opus also agrees with Haiku, the DPO teacher, so its ranking partly measures how well a writer learned Claude's taste.
- **Per-bit learning is right for this director.** Five updates from one bit count the same evidence five times.
  A future camera's per-line scores should be averaged per bit first.

Numbers: [metrics.md](metrics.md); decisions: [decisions.md](decisions.md).

---

## Unresolved questions

- Step B: per-show offset as a learned Bayesian random effect, or a hand-set forgetting rate swept?
- Does step C get solved by planning on the known sim, or model-free (to transfer live)?
- Prior-strength sweep before or after rJokes replaces `base`?
- Which of SFT or DPO made B's win? Exp 41's votes were dropped (D-139), so it stays open; Opus ranks the SFT-only writers with the base (section 15).
- Does anyone besides you pick B over the base? People compared B only with S2e1D2 (a tie, Exp 51), not with the base.
- Run inverse propensity scoring on real logs once there are about 30 live shows (section 10).
