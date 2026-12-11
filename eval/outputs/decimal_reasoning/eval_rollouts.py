"""Generate decimal rollouts from a human-FT checkpoint (plain prompts, no profile conditioning).

12 problems x N samples, T=1.0, top_p=0.95, seed 20260729 (the 2026-07-28 rerun's rollout seed).
Output columns match the rerun's inference CSVs so score.py can read either.
"""
import argparse, re
from pathlib import Path
import pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

E = Path(__file__).resolve().parent
NUM = r"-?\d*\.?\d+"


def parse(text):
    m = list(re.finditer(r"###\s*answer\s*:\s*([^\n]*)", text, re.I))
    if not m:
        m = list(re.finditer(r"my answer is\s*([^\n]*)", text, re.I))
    if not m:
        return None
    s = m[-1].group(1).strip().rstrip(".").strip()
    return s if re.fullmatch(NUM, s) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--base", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model_key", required=True)
    ap.add_argument("--training_seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--max_new_tokens", type=int, default=384)
    ap.add_argument("--seed", type=int, default=20260729)
    a = ap.parse_args()

    h = pd.read_csv(E / "data/decimal_human_responses.csv", dtype={"prob": str, "key": str})
    probs = h.drop_duplicates("prob")[["prob", "operation", "operands", "key"]].sort_values("prob")
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, a.ckpt).merge_and_unload().to("cuda").eval()
    rows = []
    for i, r in enumerate(probs.itertuples()):
        prompt = f"Solve this decimal problem: {r.prob}=?"
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        torch.manual_seed(a.seed + i)
        with torch.no_grad():
            out = model.generate(**enc, do_sample=True, temperature=1.0, top_p=0.95, top_k=0,
                                 max_new_tokens=a.max_new_tokens, num_return_sequences=a.n,
                                 eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        key = float(r.key)
        for j, t in enumerate(texts):
            p = parse(t)
            ok = p is not None and abs(float(p) - key) <= 1e-9 + 1e-6 * abs(key)
            rows.append(dict(problem=r.prob, operation=r.operation, operands=r.operands, correct_answer=r.key,
                             model_key=a.model_key, training_seed=a.training_seed, rollout_seed=a.seed,
                             sample_idx=j, parsed_answer=p, is_correct=int(ok), model_response=t))
        print(r.prob, "acc", round(sum(x["is_correct"] for x in rows[-a.n:]) / a.n, 3), flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
