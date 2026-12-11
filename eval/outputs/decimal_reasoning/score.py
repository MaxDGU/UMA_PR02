"""Score decimal rollouts against the 19 held-out test participants (Changho's 2026-07-28 protocol).

MAE: mean over the 6 operation x operand cells of |model acc - human acc|, in percentage points.
Answer NLL: per problem, categories = human answer categories (numerically merged) + Other + Unparseable;
model answers outside the human categories count as Other. p(c) = (n_c + 1/K) / (N + 1); NLL is the mean
-log p over all test human responses.

usage: score.py ROLLOUT_CSV [ROLLOUT_CSV ...]   (or --validate to reproduce the published rerun numbers)
"""
import argparse, math, re, sys
from pathlib import Path
import numpy as np, pandas as pd

E = Path(__file__).resolve().parent
NUM = re.compile(r"^-?\d*\.?\d+$")


def num(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    s = str(x).strip()
    return float(s) if NUM.match(s) else None


def cat_key(v):
    return None if v is None else f"{v:.10g}"


def load_test():
    t = pd.read_csv(E / "data/test_humans.csv", dtype={"subjid": str, "resp": str})
    t["cell"] = t.operation + " " + t.operands
    return t


def score(roll, test):
    roll = roll.copy()
    roll["cell"] = roll.operation + " " + roll.operands
    h_cell = test.groupby("cell").acc.mean()
    m_cell = roll.groupby("cell").is_correct.mean()
    mae = 100 * (m_cell - h_cell).abs().mean()
    nll_total, n_h = 0.0, 0
    for prob, th in test.groupby("prob"):
        hk = [cat_key(num(r)) for r in th.resp]
        hcats = sorted({k for k in hk if k is not None})
        K = len(hcats) + 2
        mr = roll[roll.problem == prob]
        mk = [cat_key(num(a)) for a in mr.parsed_answer]
        N = len(mk)
        cnt = {c: 0 for c in hcats}; other = unp = 0
        for k in mk:
            if k is None: unp += 1
            elif k in cnt: cnt[k] += 1
            else: other += 1
        for k in hk:
            n = unp if k is None else cnt[k]
            nll_total -= math.log((n + 1.0 / K) / (N + 1.0))
            n_h += 1
    return dict(accuracy=roll.is_correct.mean(), profile_mae_pp=mae, answer_nll=nll_total / n_h,
                unparseable_frac=roll.parsed_answer.isna().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rollouts", nargs="*")
    ap.add_argument("--validate", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    test = load_test()
    if a.validate:
        R = Path(a.validate)
        pub = pd.read_csv(R / "evaluation/per_run.csv")
        worst = 0
        for k in ["cpt_human_ft", "direct_human_ft"]:
            for s in range(42, 47):
                r = pd.read_csv(R / f"inference/{k}/seed_{s}.csv", dtype={"parsed_answer": str})
                m = score(r, test)
                p = pub[(pub.model_key == k) & (pub.training_seed == s)].iloc[0]
                d = max(abs(m["profile_mae_pp"] - p.profile_mae_pp), abs(m["answer_nll"] - p.answer_nll))
                worst = max(worst, d)
                print(k, s, round(m["profile_mae_pp"], 4), round(p.profile_mae_pp, 4), round(m["answer_nll"], 5), round(p.answer_nll, 5))
        print("max abs diff", worst)
        sys.exit(0 if worst < 1e-6 else 1)
    rows = []
    for f in a.rollouts:
        r = pd.read_csv(f, dtype={"parsed_answer": str})
        rows.append(dict(file=Path(f).name, **score(r, test)))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    if a.out:
        df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
