"""Score a blind judge-pairs file with the Exp 17 judge, on this laptop: one P(A) per record, in file order.

Usage:
    uv run --with torch --with transformers --with peft python scripts/score_pairs.py NewlyData/pairs_blind.jsonl \
        --out-dir NewlyData/judge_scores

Writes two files, as Exp 17 did: base.json (untrained Qwen2.5-7B-Instruct, adapter off) and adapter.json (the DPO
adapter on). Each holds p_a[i] and pick[i] for record i of the input, and its sha1, so scores map to records by
position only. Scoring is explorer/judge_model.py's: P(A) = sigmoid(logit_A - logit_B) at the first answer token of
the chat-templated prompt, no generation. The input is read only; it holds no labels ("chosen" is "?").
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--base", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--adapter", default="data/models/dpo_judge_v1")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    raw = pathlib.Path(args.data).read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float16 if device == "mps" else torch.float32)
    model = PeftModel.from_pretrained(model.to(device), args.adapter).eval()
    ids = [tok.encode(x, add_special_tokens=False) for x in ("A", "B")]
    assert all(len(i) == 1 for i in ids), ids
    id_a, id_b = ids[0][0], ids[1][0]

    def score() -> list[float]:
        out = []
        for r in rows:   # one prompt at a time: no padding, so the last position is the real last token
            text = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                           add_generation_prompt=True)
            with torch.no_grad():
                z = model(**tok(text, return_tensors="pt").to(device)).logits[0, -1].float()
            out.append(torch.sigmoid(z[id_a] - z[id_b]).item())
        return out

    p_adapter = score()
    with model.disable_adapter():
        p_base = score()

    meta = {"base": args.base, "data": args.data, "data_sha1": hashlib.sha1(raw).hexdigest(), "n_records": len(rows),
            "device": device, "dtype": "fp16" if device == "mps" else "fp32",
            "note": "p_a[i] is P(judge answers A) for record i of data, in file order"}
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, adapter, p_a in (("adapter", args.adapter, p_adapter), ("base", None, p_base)):
        res = {**meta, "adapter": adapter, "share_answered_A": sum(p > 0.5 for p in p_a) / len(p_a),
               "p_a": p_a, "pick": ["A" if p > 0.5 else "B" for p in p_a]}
        (out_dir / f"{name}.json").write_text(json.dumps(res, indent=1))
        print(name, "share answered A:", round(res["share_answered_A"], 3))


if __name__ == "__main__":
    main()
