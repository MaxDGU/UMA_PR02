"""Aggregate 2-fold held-out-problem x held-out-participant decimal human-FT results.

For each (arm, seed):
- Pools fold0 rollouts (evaluated strictly on unseen Set B) + fold1 rollouts (evaluated strictly
  on unseen Set A) into a complete 12-problem (1,440-rollout) evaluation against all 228 test
  responses in ../data/test_humans.csv using the exact same score() function from ../score.py.
- Also computes per-fold metrics (fold0 on Set B, fold1 on Set A) and error diagnostics.
"""
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
E = H.parent
sys.path.insert(0, str(E))
from score import load_test, score

ARMS = [
    "cpt_answers",
    "direct_answers",
    "cpt_reasoning_digits",
    "direct_reasoning_digits",
    "cpt_reasoning_structured",
    "direct_reasoning_structured",
    "cpt_reasoning_structured_kl0p05",
    "cpt_reasoning_structured_kl0p1",
    "cpt_reasoning_structured_kl0p13",
    "cpt_reasoning_structured_kl0p15",
    "cpt_reasoning_structured_kl0p17",
    "cpt_reasoning_structured_kl0p2",
    "cpt_reasoning_coded",
    "cpt_reasoning_coded_kl0p1",
    "direct_reasoning_coded",
]
NUM_RE = re.compile(r"^-?\d*\.?\d+$")


def cat(x):
    if pd.isna(x):
        return None
    s = str(x).strip()
    return f"{float(s):.10g}" if NUM_RE.match(s) else None


def diagnostics(df, all_hcats, correct_cat):
    d_per_p = []
    wrong_tot = wrong_in_all = other_all = 0
    for p, g in df.groupby("problem"):
        keys = [cat(a) for a in g.parsed_answer if cat(a) is not None]
        d_per_p.append(len(set(keys)))
        for k in keys:
            if k != correct_cat[p]:
                wrong_tot += 1
                if k in all_hcats[p]:
                    wrong_in_all += 1
                else:
                    other_all += 1
    return {
        "distinct_ans_per_prob": float(np.mean(d_per_p)),
        "wrong_in_all92_frac": wrong_in_all / max(1, wrong_tot),
        "other_vs_all92_frac": other_all / len(df),
    }


def find_rollout(roll_dir: Path, stem: str):
    for ext in (".csv", ".csv.gz"):
        p = roll_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def main():
    res_dir = H / "results"
    res_dir.mkdir(exist_ok=True)
    test_all = load_test()
    test_f0 = pd.read_csv(H / "data/fold0_test_humans.csv", dtype={"subjid": str, "resp": str})
    test_f0["cell"] = test_f0.operation + " " + test_f0.operands
    test_f1 = pd.read_csv(H / "data/fold1_test_humans.csv", dtype={"subjid": str, "resp": str})
    test_f1["cell"] = test_f1.operation + " " + test_f1.operands

    all_h = pd.read_csv(E / "data/decimal_human_responses.csv", dtype=str)
    all_h = all_h[all_h.resp.notna()].copy()
    all_hcats = {p: {cat(r) for r in g.resp if cat(r) is not None} for p, g in all_h.groupby("prob")}
    correct_cat = {p: cat(g.key.iloc[0]) for p, g in all_h.groupby("prob")}

    pooled_rows = []
    fold_rows = []
    cell_dfs = {}

    for arm in ARMS:
        arm_dfs = []
        for s in range(42, 47):
            f0 = find_rollout(H / "rollouts", f"{arm}_fold0_seed{s}")
            f1 = find_rollout(H / "rollouts", f"{arm}_fold1_seed{s}")
            if f0 is not None:
                r0 = pd.read_csv(f0, dtype={"parsed_answer": str})
                fold_rows.append(dict(arm=arm, fold="fold0", seed=s, **score(r0, test_f0),
                                      **diagnostics(r0, all_hcats, correct_cat)))
            if f1 is not None:
                r1 = pd.read_csv(f1, dtype={"parsed_answer": str})
                fold_rows.append(dict(arm=arm, fold="fold1", seed=s, **score(r1, test_f1),
                                      **diagnostics(r1, all_hcats, correct_cat)))
            if f0 is not None and f1 is not None:
                comb = pd.concat([r0, r1], ignore_index=True)
                assert comb.problem.nunique() == 12 and len(comb) == 1440
                arm_dfs.append(comb)
                pooled_rows.append(dict(
                    arm=arm, seed=s, **score(comb, test_all),
                    **diagnostics(comb, all_hcats, correct_cat),
                    mean_resp_words=comb.model_response.str.split().str.len().mean(),
                ))
        if arm_dfs:
            df_all = pd.concat(arm_dfs, ignore_index=True)
            df_all["cell"] = df_all.operation + " " + df_all.operands
            cell_dfs[arm] = df_all.groupby("cell").is_correct.mean() * 100

    per = pd.DataFrame(pooled_rows)
    per.to_csv(res_dir / "per_seed_pooled.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(res_dir / "per_seed_by_fold.csv", index=False)

    if len(per):
        g = per.groupby("arm", sort=False)
        summ = pd.DataFrame({
            "n_seeds": g.size(),
            "accuracy": g.accuracy.mean() * 100,
            "mae_mean": g.profile_mae_pp.mean(),
            "mae_se": g.profile_mae_pp.sem(),
            "nll_mean": g.answer_nll.mean(),
            "nll_se": g.answer_nll.sem(),
            "unparseable": g.unparseable_frac.mean(),
            "distinct_ans": g.distinct_ans_per_prob.mean(),
            "wrong_in_all92": g.wrong_in_all92_frac.mean() * 100,
            "other_all92": g.other_vs_all92_frac.mean() * 100,
            "resp_words": g.mean_resp_words.mean(),
        }).round(4)
        summ.to_csv(res_dir / "summary_pooled.csv")
        print("=== HELD-OUT-PROBLEM POOLED SUMMARY (ALL 12 UNSEEN PROBS, 228 TEST RESPONSES) ===")
        print(summ.to_string())

        print("\n=== PER-CELL ACCURACY (%) — HELD-OUT PROBLEMS ===")
        cells = pd.DataFrame({"human_test": test_all.groupby("cell").acc.mean() * 100})
        for arm, ser in cell_dfs.items():
            cells[arm] = ser
        print(cells.round(1).to_string())

    if fold_rows:
        fdf = pd.DataFrame(fold_rows)
        fg = fdf.groupby(["arm", "fold"], sort=False)
        fsumm = pd.DataFrame({
            "n": fg.size(),
            "acc": fg.accuracy.mean() * 100,
            "mae": fg.profile_mae_pp.mean(),
            "nll": fg.answer_nll.mean(),
            "other_all92": fg.other_vs_all92_frac.mean() * 100,
        }).round(3)
        fsumm.to_csv(res_dir / "summary_by_fold.csv")
        print("\n=== BY-FOLD BREAKDOWN ===")
        print(fsumm.to_string())


if __name__ == "__main__":
    main()
