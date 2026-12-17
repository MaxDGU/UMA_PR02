"""Score SP2013 fraction rollouts on exact paper metrics:
1. Profile MAE (pp) across the 8 operation x denominator cells (Add/Sub/Mul/Div x ED/UD)
   using the mixed-number-aware final-answer parser (rescore_frac_dir.py).
2. Answer-level NLL (Appendix A.3): per problem, categories = distinct parseable SP2013
   student answers (reduced Fraction) + Other + Unparseable; p(y|x) = (n(y|x) + 1/K_x) / (R + 1).
3. Diagnostics: accuracy, unparseable %, distinct answers/prob, wrong-in-human %, other %.
"""
import math, re, sys
from fractions import Fraction
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "eval/outputs/panel_scaling/scripts"))
from rescore_frac_dir import extract_final_answer, to_frac

E = Path(__file__).resolve().parent
HUMAN_CSV = REPO_ROOT / "eval/data/siegler_fraction_human.csv"
CELLS = [("add", "ED"), ("add", "UD"), ("sub", "ED"), ("sub", "UD"),
         ("mul", "ED"), ("mul", "UD"), ("div", "ED"), ("div", "UD")]


def find_rollout(base: Path, stem: str):
    for ext in (".csv", ".csv.gz"):
        p = base / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def norm_prob(p):
    return str(p).replace("÷", ":").strip()


def parse_human_resp(s):
    if pd.isna(s):
        return None
    s = str(s).strip()
    if not s or s.lower() in {"nan", "none", "idk", "?"}:
        return None
    # Mixed number like "1 1/2"
    m = re.match(r"^(-?\d+)\s+(\d+)\s*/\s*(\d+)$", s)
    if m:
        w, n, d = map(int, m.groups())
        if d:
            return Fraction(w * d + (n if w >= 0 else -n), d)
    if "/" in s:
        try:
            a, b = s.split("/", 1)
            d = int(float(b))
            if d:
                return Fraction(int(float(a)), d)
        except Exception:
            return None
    try:
        return Fraction(float(s)).limit_denominator(10000)
    except Exception:
        return None


def parse_model_resp(resp, parsed_col=None):
    # Match paper's ### answer: marker first, else mixed-number-aware final-answer parser
    if isinstance(parsed_col, str) and parsed_col.strip():
        f = parse_human_resp(parsed_col)
        if f is not None:
            return f
    cs = extract_final_answer(resp)
    if cs:
        # deterministic pick if single; else parse last match
        return next(iter(cs))
    return None


def load_human():
    h = pd.read_csv(HUMAN_CSV, low_memory=False).dropna(subset=["acc"]).copy()
    h["prob"] = h["prob"].map(norm_prob)
    h["ans_frac"] = h["resp"].map(parse_human_resp)
    h_cell = h.groupby(["operation", "operands"])["acc"].mean().reindex(CELLS) * 100.0
    return h, h_cell


def score_rollout(csv_path, h, h_cell):
    df = pd.read_csv(csv_path)
    df["prob"] = df["problem"].map(norm_prob)
    df["op_low"] = df["operation"].str.lower().str[:3]
    df["dt_up"] = df["denom_type"].str.upper()
    true_f = df["correct_answer"].map(to_frac)

    # Accuracy via paper's rescore_frac_dir exact parser
    ok = [int(x is not None and x in extract_final_answer(r)) for r, x in zip(df["model_response"], true_f)]
    df["ok"] = ok
    m_cell = df.groupby(["op_low", "dt_up"])["ok"].mean().reindex(CELLS) * 100.0
    mae = float((m_cell - h_cell).abs().mean())

    # Parsed single answer for categorical NLL
    df["m_frac"] = [parse_model_resp(r, p) for r, p in zip(df["model_response"], df.get("parsed_answer", [""] * len(df)))]

    nll_total = 0.0
    n_h = 0
    d_per_p = []
    wrong_tot = wrong_in_h = other_tot = 0
    for prob, th in h.groupby("prob"):
        h_valid = [x for x in th["ans_frac"] if x is not None]
        hcats = sorted(set(h_valid), key=lambda f: (f.numerator, f.denominator))
        hset = set(hcats)
        K = len(hcats) + 2
        mr = df[df["prob"] == prob]
        if len(mr) == 0:
            continue
        R = len(mr)
        t_ans = to_frac(mr["correct_answer"].iloc[0])
        cnt = {c: 0 for c in hcats}
        other = unp = 0
        valid_m = []
        for mf in mr["m_frac"]:
            if mf is None:
                unp += 1
            else:
                valid_m.append(mf)
                if mf in cnt:
                    cnt[mf] += 1
                else:
                    other += 1
                if mf != t_ans:
                    wrong_tot += 1
                    if mf in hset:
                        wrong_in_h += 1
                    else:
                        other_tot += 1
        d_per_p.append(len(set(valid_m)))
        for hv in h_valid:
            nll_total -= math.log((cnt[hv] + 1.0 / K) / (R + 1.0))
            n_h += 1

    return {
        "accuracy": float(df["ok"].mean() * 100.0),
        "mae": mae,
        "nll": nll_total / max(1, n_h),
        "unparseable": float(df["m_frac"].isna().mean() * 100.0),
        "distinct_ans": float(np.mean(d_per_p)) if d_per_p else np.nan,
        "wrong_in_human": wrong_in_h / max(1, wrong_tot) * 100.0,
        "other_frac": other_tot / max(1, len(df)) * 100.0,
        "cell_accs": m_cell,
    }


def main():
    h, h_cell = load_human()
    if len(sys.argv) > 1 and sys.argv[1] == "--validate":
        for p in sys.argv[2:]:
            m = score_rollout(p, h, h_cell)
            print(Path(p).name, {k: round(v, 3) for k, v in m.items() if k != "cell_accs"})
        return

    arms = [
        "frac_cpt_kl0p0", "frac_cpt_kl0p05", "frac_cpt_kl0p1", "frac_cpt_kl0p2", "frac_cpt_kl0p5",
        "frac_cpt_ep1_kl0p0", "frac_cpt_ep1_kl0p1", "frac_cpt_ep1_kl0p2", "frac_cpt_ep1_kl0p5",
    ]
    rows = []
    cell_map = {}
    for arm in arms:
        cells = []
        for s in range(42, 47):
            f = find_rollout(E / "rollouts", f"{arm}_seed{s}")
            if f is not None:
                m = score_rollout(f, h, h_cell)
                cells.append(m.pop("cell_accs"))
                rows.append({"arm": arm, "seed": s, **m})
        if cells:
            cell_map[arm] = pd.concat(cells, axis=1).mean(axis=1)

    if not rows:
        print("No rollouts found yet.")
        return
    per = pd.DataFrame(rows)
    (E / "results").mkdir(parents=True, exist_ok=True)
    per.to_csv(E / "results/per_seed.csv", index=False)
    g = per.groupby("arm", sort=False)
    summ = pd.DataFrame({
        "n_seeds": g.size(),
        "acc": g["accuracy"].mean(),
        "mae_mean": g["mae"].mean(),
        "mae_se": g["mae"].sem(),
        "nll_mean": g["nll"].mean(),
        "nll_se": g["nll"].sem(),
        "unp_pct": g["unparseable"].mean(),
        "distinct": g["distinct_ans"].mean(),
        "wrong_in_h": g["wrong_in_human"].mean(),
        "other_pct": g["other_frac"].mean(),
    }).round(4)
    summ.to_csv(E / "results/summary.csv")
    print("=== FRACTION KL SWEEP SUMMARY (SP2013, 16 UNSEEN PROBS, 1,920 HUMAN RESPONSES) ===")
    print(summ.to_string())

    print("\n=== PER-CELL ACCURACY (%) ===")
    cdf = pd.DataFrame({"human": h_cell})
    for arm, ser in cell_map.items():
        cdf[arm] = ser
    print(cdf.round(1).to_string())


if __name__ == "__main__":
    main()
