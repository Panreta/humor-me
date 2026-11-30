"""Ask the Exp 17 DPO judge which of two jokes is funnier, on this laptop.

Usage:
    uv run --with torch --with transformers --with peft python scripts/judge_two.py "joke one" "joke two"
    uv run --with torch --with transformers --with peft python scripts/judge_two.py      # type pairs, blank line quits

Scores like explorer/judge_model.py: P(A) = sigmoid(logit_A - logit_B) at the first answer token, same prompt as
Exp 17. Each pair is asked in both orders and averaged, so the order shown does not decide it.
Needs Qwen/Qwen2.5-7B-Instruct (in the HF cache) and the adapter in data/models/dpo_judge_v1 (about 16 GB of memory).
"""
from __future__ import annotations

import argparse
import sys

TEMPLATE = "Which joke is funnier?\nJoke A: {a}\nJoke B: {b}\nAnswer with A or B."


def load(base: str, adapter: str):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype).to(device)
    model = PeftModel.from_pretrained(model, adapter).eval()
    ids = [tok.encode(x, add_special_tokens=False) for x in ("A", "B")]
    assert all(len(i) == 1 for i in ids), f"'A'/'B' are not single tokens: {ids}"
    return tok, model, ids[0][0], ids[1][0]


def p_first(tok, model, id_a: int, id_b: int, a: str, b: str) -> float:
    """P(the judge answers A) with `a` shown as Joke A."""
    import torch

    text = tok.apply_chat_template([{"role": "user", "content": TEMPLATE.format(a=a, b=b)}],
                                   tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        z = model(**enc).logits[0, -1].float()
    return torch.sigmoid(z[id_a] - z[id_b]).item()


def judge(tok, model, id_a: int, id_b: int, one: str, two: str) -> None:
    p1 = p_first(tok, model, id_a, id_b, one, two)        # joke 1 shown first
    p2 = 1 - p_first(tok, model, id_a, id_b, two, one)    # joke 1 shown second
    p = (p1 + p2) / 2
    winner = "joke 1" if p > 0.5 else "joke 2" if p < 0.5 else "tie"
    agree = "yes" if (p1 > 0.5) == (p2 > 0.5) else "no (low confidence)"
    print(f"Funnier: {winner}   P(joke 1 funnier) = {p:.3f}   same answer in both orders: {agree}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jokes", nargs="*", help="two jokes; none starts interactive mode")
    ap.add_argument("--base", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--adapter", default="data/models/dpo_judge_v1")
    args = ap.parse_args()
    if len(args.jokes) not in (0, 2):
        sys.exit("give exactly two jokes, or none for interactive mode")

    print("Loading the judge (about a minute)...", file=sys.stderr)
    tok, model, id_a, id_b = load(args.base, args.adapter)
    if args.jokes:
        judge(tok, model, id_a, id_b, *args.jokes)
        return
    while True:
        one = input("\nJoke 1: ").strip()
        if not one:
            break
        two = input("Joke 2: ").strip()
        if not two:
            break
        judge(tok, model, id_a, id_b, one, two)


if __name__ == "__main__":
    main()
