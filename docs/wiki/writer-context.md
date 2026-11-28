# What the joke writer is told

**Where it fits:** the writer's input, every bit of every show. This page is the one list of what goes into the writer's request, what is on today, and which decision put it there.
**Used in:** `backend/app/generate.py` (the prompt), `backend/app/material.py` and `backend/app/tonight.py` (the optional parts). Update this page whenever the request changes.

## What is on today (2026-11-28)

| Part | State | Decided by |
|---|---|---|
| Prompt **gen-v5** (a connected bit: each line builds on the one before) | **on** | Exp 27, D-111 addendum |
| **Tonight's context** (market move, one typed line, approved headlines) | **on** when you approve summaries before the show | Exp 35, D-119 |
| Public figures from approved headlines | on only when you approve one | D-120 |
| **Material** (a topic plus two robot facts per bit) | **off** | Exp 33, D-117: not picked funnier |
| **Topic only** (a topic per bit, no facts) | **off** | Exp 34, D-118: still too many hardware bits |
| Next-bit guess (written while jokes 4 and 5 play) | on | D-115 |
| Writer model | `bonsai-2:4b`; `humor-qwen3-B` is the candidate | D-107, D-124, Exp 38 |

The guess changes *when* a bit is written, not what the writer is told.

## What a request contains

**The instructions (system prompt), always:**
- who is talking: one self-aware, slightly anxious robot
- this bit's mode and a one-line note on it (one of six)
- the shape: one premise and 5 lines that build on each other, ending with a callback
- the rules: short spoken lines; aim at the robot, technology, the situation or what people say; never at who anyone is, no named people, nobody in the room singled out
- for a teen audience, one more rule: no alcohol, drugs, sexual content or swearing
- the reply shape (JSON with the premise and the 5 lines)

**The details (user message), always:**
- the room: venue and energy
- the premises already told this show, so it picks a new one

**Added only when that part is on:**

| Part | Adds to the instructions | Adds to the details |
|---|---|---|
| Tonight (on) | how to use tonight's background | the market line and the typed line, every bit; a headline as the topic on bits 2 and 6 |
| Public figures (on when approved) | the approved names, and how they may be joked about | — |
| Material (off) | "build the bit on the topic; don't make it about the robot's hardware" | a topic (bits 1, 4 and 7 from the robot's life, the rest everyday) and two robot facts |
| Topic only (off) | the same, without facts | a topic |

**Never in the request:** what the audience says, the laugh signal, the text of earlier jokes (only their premises), images or faces.

## How to tell which version wrote a bit

Every logged bit carries a generator id built from these pieces: `gen-v5` + `+mat-v1` (material) or `+mat-topic-v1` (topic only) + `+tonight-v1` + `+people-v1`, then the model. Today's shows log `gen-v5+tonight-v1:bonsai-2:4b`, plus `+people-v1` on a night with an approved public figure.

## How it got here

| Version | What changed | Why |
|---|---|---|
| gen-v3 | one call wrote all 3 threads of a bit | first live generator |
| gen-v4 | one call per thread, 3 in parallel (D-110); the reply counts the 5 jokes, and a bad reply is asked for once more (D-111) | one bad reply lost the whole bit |
| gen-v5 | each line must build on the one before (D-111) | gen-v4's lines didn't connect; won Exp 27 |
| + material, + topic | tried and kept off (D-117, D-118) | 88% of bits were about the robot's hardware |
| + tonight | on (D-119, D-120) | gives bits something current to be about |

Related: [Material](material.md), [Tonight's context](tonight.md), [Training the writer](dpo.md).
