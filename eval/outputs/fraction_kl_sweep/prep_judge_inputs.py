#!/usr/bin/env python3
"""Prepare blind JSON chunks for:
1. Fraction Strategy TVD (1,600 traces = 16 problems x 100 samples from frac_cpt_kl0p5 seeds 42-46)
2. LLM-Judge Human-Likeness (4,800 position-balanced blind pairs vs Claude Sonnet 4.6, Gemini 3 Flash, GPT-5.5 low)
"""
import json, random
from pathlib import Path
import pandas as pd

E = Path("/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/fraction_kl_sweep")
STVD = Path("/scratch/gpfs/GRIFFITHS/mg7411/.claude/jobs/a50e2446/tmp/uma_pr02_panel/eval/outputs/strategy_tvd")

def norm_prob(p):
    return str(p).replace("÷", ":").strip()

def load_ours():
    dfs = []
    for s in range(42, 47):
        d = pd.read_csv(E / f"rollouts/frac_cpt_kl0p5_seed{s}.csv")
        d["seed"] = s
        d["prob"] = d["problem"].map(norm_prob)
        dfs.append(d)
    return pd.concat(dfs, ignore_index=True)

def main():
    rng = random.Random(123)
    ours = load_ours()
    probs = sorted(ours["prob"].unique())
    assert len(probs) == 16, f"expected 16 probs, got {len(probs)}"

    # 1. Strategy TVD: 20 traces per seed x 5 seeds = 100 per problem (16 chunks of 100)
    tvd_dir = E / "tvd_judge"
    (tvd_dir / "chunks").mkdir(parents=True, exist_ok=True)
    (tvd_dir / "out").mkdir(parents=True, exist_ok=True)
    sampled_ours_by_prob = {}
    all_tvd_meta = []
    for pi, prob in enumerate(probs):
        items = []
        for s in range(42, 47):
            sub = ours[(ours["prob"] == prob) & (ours["seed"] == s)].reset_index(drop=True)
            idxs = rng.sample(range(len(sub)), 20)
            for k, idx in enumerate(idxs):
                r = sub.iloc[idx]
                rid = f"p{pi:02d}_s{s}_{k:02d}"
                ans = "" if pd.isna(r["parsed_answer"]) else str(r["parsed_answer"]).strip()
                trace = "" if pd.isna(r["model_response"]) else str(r["model_response"]).strip()
                items.append({"id": rid, "problem": prob, "answer": ans, "trace": trace})
                all_tvd_meta.append({"id": rid, "problem": prob, "seed": s, "answer": ans})
        sampled_ours_by_prob[prob] = items
        with open(tvd_dir / f"chunks/chunk_{pi:02d}.json", "w") as f:
            json.dump(items, f, indent=1)
    with open(tvd_dir / "manifest.json", "w") as f:
        json.dump({"n_chunks": len(probs), "n_items": len(all_tvd_meta), "problems": probs}, f, indent=2)
    print(f"Prepared TVD: {len(probs)} chunks, {len(all_tvd_meta)} traces -> {tvd_dir}")

    # 2. LLM-Judge Human-Likeness: 100 pairs/prob x 16 probs x 3 frontier models = 4,800 pairs
    frontiers = {
        "claude_sonnet_4_6": STVD / "fraction_claude_sonnet_4_6_predictions.csv.gz",
        "gemini_3_flash":    STVD / "fraction_gemini_3_flash_predictions.csv.gz",
        "gpt_5_5_low":       STVD / "fraction_gpt_5_5_low_predictions.csv.gz",
    }
    hl_dir = E / "hl_judge"
    (hl_dir / "chunks").mkdir(parents=True, exist_ok=True)
    (hl_dir / "out").mkdir(parents=True, exist_ok=True)

    blind_pairs = []
    key_rows = []
    for fname, fpath in frontiers.items():
        fdf = pd.read_csv(fpath)
        fdf["prob"] = fdf["problem"].map(norm_prob)
        for pi, prob in enumerate(probs):
            ours_list = list(sampled_ours_by_prob[prob])
            fsub = fdf[fdf["prob"] == prob].reset_index(drop=True)
            assert len(fsub) >= 100, f"{fname} {prob} has only {len(fsub)} rows"
            fidxs = rng.sample(range(len(fsub)), 100)
            # Exact 50/50 position balancing per problem
            sides = ["A"] * 50 + ["B"] * 50
            rng.shuffle(sides)
            for k in range(100):
                o_trace = ours_list[k]["trace"]
                f_trace = str(fsub.iloc[fidxs[k]]["reasoning_trace"]).strip()
                pid = f"{fname}_p{pi:02d}_{k:03d}"
                if sides[k] == "A":
                    ra, rb = o_trace, f_trace
                else:
                    ra, rb = f_trace, o_trace
                blind_pairs.append({"id": pid, "prob": prob, "response_a": ra, "response_b": rb})
                key_rows.append({"id": pid, "frontier": fname, "prob": prob, "ours_side": sides[k]})

    # Shuffle pairs before chunking into 24 chunks of 200 so each agent sees mixed problems/models blindly
    order = list(range(len(blind_pairs)))
    rng.shuffle(order)
    blind_shuffled = [blind_pairs[i] for i in order]
    n_chunks = 24
    chunk_sz = len(blind_shuffled) // n_chunks
    for ci in range(n_chunks):
        sub = blind_shuffled[ci * chunk_sz : (ci + 1) * chunk_sz]
        with open(hl_dir / f"chunks/chunk_{ci:02d}.json", "w") as f:
            json.dump(sub, f, indent=1)
    pd.DataFrame(key_rows).to_csv(hl_dir / "pair_keys.csv", index=False)
    print(f"Prepared Human-Likeness: {n_chunks} chunks x {chunk_sz} = {len(blind_shuffled)} blind pairs -> {hl_dir}")

if __name__ == "__main__":
    main()
