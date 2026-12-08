#!/bin/bash
# Step 2 of the judge redo: the five judges each judge the 200 pairs in both orders (400 calls each), on Explorer.
# Uses the cluster's own judge (~/humorgen/train/judge.py: same prompt as the ranking run, temperature 0, A / B / tie).
# Each pair is its own two-joke group, so the judge's "every pair in the group" is exactly that one pair.
# The cluster allows 8 queued jobs per user, so the four one-GPU judges run one after another in a single job;
# Qwen3-235B needs two GPUs and gets its own job.
#   bash tryout.sh            (run on the login node from /scratch/$USER/humorgen/data/judge_redo/)
cd ~/humorgen
D=/scratch/$USER/humorgen/data/judge_redo
one() {  # name model tp -> one judge command; a failure doesn't stop the next judge
  echo "python -m train.judge --model $2 --judge $1 --tp $3 --prompts $D/tryout_prompts.jsonl --cands $D/tryout_cands.jsonl --both_orders --out $D/tryout_$1.jsonl || echo FAILED $1;"
}
sbatch --parsable -p gpu --gres=gpu:h200:1 --time=03:00:00 -J hg_jr_four train/slurm/run.sbatch \
  "$(one llama70 RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic 1) $(one qwen72 RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic 1) \
   $(one qn80 Qwen/Qwen3-Next-80B-A3B-Instruct-FP8 1) $(one q32 Qwen/Qwen2.5-32B-Instruct 1)"
sbatch --parsable -p gpu --gres=gpu:h200:2 --time=01:30:00 -J hg_jr_qwen235 train/slurm/run.sbatch \
  "$(one qwen235 Qwen/Qwen3-235B-A22B-Instruct-2507-FP8 2)"
