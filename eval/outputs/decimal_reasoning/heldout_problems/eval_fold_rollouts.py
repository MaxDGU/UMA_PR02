"""Generate decimal rollouts on a fold's 6 unseen test problems only.

Matches ../eval_rollouts.py identically (prompt, T=1.0, top_p=0.95, top_k=0, per-problem seed
20260729 + global_prob_idx, parser, output CSV schema).
"""
import argparse
import json
import sys
from pathlib import Path
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

H = Path(__file__).resolve().parent
E = H.parent
sys.path.insert(0, str(E))
from eval_rollouts import parse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fold", required=True, choices=["fold0", "fold1"])
    ap.add_argument("--base", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model_key", required=True)
    ap.add_argument("--training_seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=20260729)
    a = ap.parse_args()

    manifest = json.loads((H / "data/manifest.json").read_text())
    test_probs = set(manifest["folds"][a.fold]["test_probs"])

    h = pd.read_csv(E / "data/decimal_human_responses.csv", dtype={"prob": str, "key": str})
    probs = h.drop_duplicates("prob")[["prob", "operation", "operands", "key"]].sort_values("prob").reset_index(drop=True)

    tok = AutoTokenizer.from_pretrained(a.ckpt)
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, a.ckpt).merge_and_unload().to("cuda").eval()

    rows = []
    for i, r in enumerate(probs.itertuples()):
        if r.prob not in test_probs:
            continue
        prompt = f"Solve this decimal problem: {r.prob}=?"
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        torch.manual_seed(a.seed + i)
        with torch.no_grad():
            out = model.generate(
                **enc,
                do_sample=True,
                temperature=1.0,
                top_p=0.95,
                top_k=0,
                max_new_tokens=a.max_new_tokens,
                num_return_sequences=a.n,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        key = float(r.key)
        for j, t in enumerate(texts):
            p = parse(t)
            ok = p is not None and abs(float(p) - key) <= 1e-9 + 1e-6 * abs(key)
            rows.append(dict(
                problem=r.prob,
                operation=r.operation,
                operands=r.operands,
                correct_answer=r.key,
                model_key=a.model_key,
                fold=a.fold,
                training_seed=a.training_seed,
                rollout_seed=a.seed,
                sample_idx=j,
                parsed_answer=p,
                is_correct=int(ok),
                model_response=t,
            ))
        print(f"[{a.fold}] {r.prob} acc {sum(x['is_correct'] for x in rows[-a.n:]) / a.n:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
