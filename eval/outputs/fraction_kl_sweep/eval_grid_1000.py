#!/usr/bin/env python3
"""Fast batched Stage 2 1,000-profile x 16-problem rollout on SP2013 fractions.

Generates exact schema compatible with build_matched_learner_figure.py and
build_matched_stage_inheritance_figure.py:
  grid_stage2_r{repeat:04d}.csv.gz
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "eval/outputs/panel_scaling/scripts"))
from rescore_frac_dir import extract_final_answer, to_frac

SP2013_PROBLEMS = [
    ("3/5+1/5", "Add", "ED", "4/5"), ("4/5+3/5", "Add", "ED", "7/5"),
    ("3/5+1/4", "Add", "UD", "17/20"), ("2/3+3/5", "Add", "UD", "19/15"),
    ("3/5-1/5", "Sub", "ED", "2/5"), ("4/5-3/5", "Sub", "ED", "1/5"),
    ("3/5-1/4", "Sub", "UD", "7/20"), ("2/3-3/5", "Sub", "UD", "1/15"),
    ("3/5*1/5", "Mul", "ED", "3/25"), ("4/5*3/5", "Mul", "ED", "12/25"),
    ("3/5*1/4", "Mul", "UD", "3/20"), ("2/3*3/5", "Mul", "UD", "2/5"),
    ("3/5÷1/5", "Div", "ED", "3"), ("4/5÷3/5", "Div", "ED", "4/3"),
    ("3/5÷1/4", "Div", "UD", "12/5"), ("2/3÷3/5", "Div", "UD", "10/9"),
]
G_VALS = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]
D_VALS = [0.1, 0.3, 0.5, 0.7, 0.9]
RT_VALS = [3, 4, 5, 6]
ICE_VALS = [0, 25, 50, 75, 100]


def build_grid():
    rows = []
    pid = 0
    for g in G_VALS:
        for d in D_VALS:
            for rt in RT_VALS:
                for ice in ICE_VALS:
                    for prob, op, dt, ans in SP2013_PROBLEMS:
                        prompt = (
                            f"<student> g {g} d {d} rt {rt} ice {ice} </student>\n"
                            f"Solve this fraction problem: {prob}=?"
                        )
                        rows.append((pid, g, d, rt, ice, prob, op, dt, ans, prompt))
                    pid += 1
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--repeats", required=True, help="Comma-separated repeat indices, e.g. 0,1,2")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--max-new", type=int, default=160)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_list = [int(x) for x in args.repeats.split(",") if x.strip()]

    # Check which repeats still need generation
    todo = [r for r in rep_list if not (out_dir / f"grid_stage2_r{r:04d}.csv.gz").exists()]
    if not todo:
        print("All requested repeats already complete:", rep_list)
        return

    device = "cuda"
    tok = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, local_files_only=True
    )
    model = PeftModel.from_pretrained(base, args.ckpt, is_trainable=False).merge_and_unload()
    model = model.to(device).eval()

    grid = build_grid()
    prompts = [row[9] for row in grid]
    true_fracs = [to_frac(row[8]) for row in grid]
    N = len(grid)
    print(f"Loaded {args.ckpt}; grid={N} rows; repeats={todo}; bs={args.batch_size}", flush=True)

    for r in todo:
        t0 = time.time()
        torch.manual_seed(20261211 + r * 1009)
        torch.cuda.manual_seed_all(20261211 + r * 1009)
        is_corr = np.zeros(N, dtype=np.int8)
        bs = args.batch_size
        idx = 0
        while idx < N:
            end = min(N, idx + bs)
            batch_p = prompts[idx:end]
            enc = tok(batch_p, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            try:
                with torch.inference_mode():
                    gen = model.generate(
                        **enc, do_sample=True, temperature=1.0, top_p=0.95,
                        max_new_tokens=args.max_new, pad_token_id=tok.pad_token_id,
                        use_cache=True,
                    )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                bs = max(64, bs // 2)
                print(f"  OOM -> lowering batch_size to {bs}", flush=True)
                continue
            texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for j, txt in enumerate(texts):
                tf = true_fracs[idx + j]
                is_corr[idx + j] = int(tf is not None and tf in extract_final_answer(txt))
            idx = end
            if idx % (bs * 8) == 0 or idx == N:
                dt = time.time() - t0
                print(f"  repeat {r:04d}: {idx}/{N} ({dt:.1f}s, {idx/max(dt,1e-6):.1f} samp/s)", flush=True)

        df = pd.DataFrame({
            "profile_id": [row[0] for row in grid],
            "g": [row[1] for row in grid],
            "d": [row[2] for row in grid],
            "rt": [row[3] for row in grid],
            "ice": [row[4] for row in grid],
            "repeat": r,
            "problem": [row[5] for row in grid],
            "operation": [row[6] for row in grid],
            "denom_type": [row[7] for row in grid],
            "is_correct": is_corr,
        })
        out_p = out_dir / f"grid_stage2_r{r:04d}.csv.gz"
        df.to_csv(out_p, index=False, compression="gzip")
        print(f"Wrote {out_p} acc={df.is_correct.mean()*100:.2f}% in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
