#!/usr/bin/env python3
"""Analyze all Path B (5-ep KL beta=0.50) downstream results:
1. 1,000-profile Stage 2 Learner Variability (W1) & Stage 1 -> Stage 2 Inheritance (r)
2. Fraction Strategy Distribution Alignment (TVD across 16 problems, 4 families)
3. LLM-Judge Human-Likeness win rates (interim or final)
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

E = Path("/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/fraction_kl_sweep")
PAPER = Path("/scratch/gpfs/GRIFFITHS/mg7411/.claude/jobs/73c8dadc/emnlp-paper")
HUMAN_CSV = Path("/scratch/gpfs/GRIFFITHS/mg7411/llm_student/fractions/data/siegler_fraction_human.csv")
PC_DIR = Path("/scratch/gpfs/GRIFFITHS/mg7411/.claude/jobs/a50e2446/tmp/uma_pr02_panel/eval/outputs/profile_controllability")
STVD_DIR = Path("/scratch/gpfs/GRIFFITHS/mg7411/.claude/jobs/a50e2446/tmp/uma_pr02_panel/eval/outputs/strategy_tvd")

def wasserstein_1(values, human_values):
    values = np.sort(np.asarray(values, dtype=float))
    human_values = np.sort(np.asarray(human_values, dtype=float))
    support = np.sort(np.unique(np.concatenate([values, human_values])))
    widths = np.diff(support)
    v_cdf = np.searchsorted(values, support[:-1], side="right") / len(values)
    h_cdf = np.searchsorted(human_values, support[:-1], side="right") / len(human_values)
    return float(np.sum(np.abs(v_cdf - h_cdf) * widths))

def norm_prob(p):
    return str(p).replace("÷", ":").strip()

# ============================================================
# 1. LEARNER VARIABILITY (FIG 5) & STAGE INHERITANCE (FIG 10)
# ============================================================
print("=== 1. 1,000-PROFILE LEARNER VARIABILITY & STAGE INHERITANCE (5-ep KL beta=0.50) ===")
human_df = pd.read_csv(HUMAN_CSV, low_memory=False)
human_acc = (human_df.groupby("subjid", sort=False)["acc"].mean() * 100.0).to_numpy()

frames = [pd.read_csv(E / f"grid_1000_kl0p5/grid_stage2_r{r:04d}.csv.gz",
                      usecols=["profile_id", "g", "d", "rt", "ice", "repeat", "is_correct"])
          for r in range(60)]
df2 = pd.concat(frames, ignore_index=True)
acc2 = (df2.groupby(["profile_id", "repeat"])["is_correct"].mean() * 100.0).unstack()
assert acc2.shape == (1000, 60) and not acc2.isna().any().any(), f"bad shape {acc2.shape}"
grid = df2.drop_duplicates("profile_id").set_index("profile_id")[["g", "d", "rt", "ice"]].loc[acc2.index]

w1s = [wasserstein_1(acc2[r].to_numpy(), human_acc) for r in range(60)]
sorted_mat = np.sort(acc2.to_numpy(), axis=0)
med_curve = np.median(sorted_mat, axis=1)
sd_mean = float(acc2.std(axis=0, ddof=1).mean())
print(f"Stage 2 (KL 0.5): W1 = {np.mean(w1s):.3f} ± {np.std(w1s, ddof=1):.3f} (range {np.min(w1s):.3f}-{np.max(w1s):.3f})")
print(f"  Overall mean acc = {acc2.to_numpy().mean():.2f}% (Human = {human_acc.mean():.2f}%)")
print(f"  Median sorted curve: min={med_curve[0]:.2f}%, max={med_curve[-1]:.2f}%, mean SD across learners={sd_mean:.2f}")
print(f"  (Old beta=0 paper: W1 = 10.694 ± 0.214, min=12.50%, max=87.50%, SD=12.22; UMA: W1 = 8.534)")

# Compare profile means vs Stage 1 and UMA
s1 = pd.read_csv(PC_DIR / "profile_spread_distill_full1000_per_sample.csv.gz", usecols=["g", "d", "rt", "ice", "is_correct"])
s1_prof = s1.groupby(["g", "d", "rt", "ice"])["is_correct"].mean() * 100.0
s2_prof = pd.concat([grid, acc2.mean(axis=1).rename("s2")], axis=1).set_index(["g", "d", "rt", "ice"])["s2"]
uma_df = pd.read_csv(PC_DIR / "base_4b_per_profile_with_uma.csv")
uma_prof = uma_df.set_index(["g", "d", "rt", "ice"])["uma_acc"] * (100.0 if uma_df["uma_acc"].max() <= 1.01 else 1.0)
old_s2_prof = uma_df.set_index(["g", "d", "rt", "ice"])["model_acc"] * (100.0 if uma_df["model_acc"].max() <= 1.01 else 1.0)

merged = pd.DataFrame({"s1": s1_prof, "s2_new": s2_prof, "uma": uma_prof, "s2_old": old_s2_prof}).dropna()
print(f"  Merged 1,000-profile corr (n={len(merged)}):")
print(f"    Stage 2 (KL 0.5) vs UMA:    Pearson r = {merged['s2_new'].corr(merged['uma']):.4f}, Spearman rho = {merged['s2_new'].corr(merged['uma'], method='spearman'):.4f}")
print(f"    Stage 2 (KL 0.5) vs Stage1: Pearson r = {merged['s2_new'].corr(merged['s1']):.4f}")
print(f"    (Old beta=0 Stage 2 vs UMA: Pearson r = 0.4145, Spearman rho = 0.3850)")

# Parameter effects (mean-centered per parameter)
p_s1, p_s2 = [], []
for col in ["g", "d", "rt", "ice"]:
    m1 = merged["s1"].groupby(level=col).mean()
    m2 = merged["s2_new"].groupby(level=col).mean()
    e1 = (m1 - m1.mean()).values
    e2 = (m2 - m2.mean()).values
    p_s1.extend(e1); p_s2.extend(e2)
    r_col = np.corrcoef(e1, e2)[0, 1]
    print(f"    Param {col:3s}: r={r_col:.4f} | range Stage1={e1.max()-e1.min():.2f}, Stage2(KL0.5)={e2.max()-e2.min():.2f}")
print(f"    ALL param effects: Pearson r = {np.corrcoef(p_s1, p_s2)[0, 1]:.4f} (Old beta=0: r = 0.8649)")

# ============================================================
# 2. STRATEGY DISTRIBUTION ALIGNMENT (FIG 4)
# ============================================================
print("\n=== 2. FRACTION STRATEGY DISTRIBUTION ALIGNMENT (TVD) ===")
FAM = {"KDON": "AS", "CDON": "AS", "ONOD": "M", "ICDM": "D", "CROP": "D", "OTHER": "OTHER"}
FAMS = ["AS", "M", "D", "OTHER"]

# First check human reference strategy distribution (SP2013 human codes or SP2011? Let's verify against existing CSV!)
# Verify exact human reference by checking fraction_ours_humanft_predictions.csv.gz -> 0.1802
h_sp = pd.read_csv(HUMAN_CSV, low_memory=False)
print("Human CSV cols:", [c for c in h_sp.columns if 'strat' in c.lower() or 'code' in c.lower() or 'op' in c.lower() or 'prob' in c.lower()])

# Load our 16 TVD judge chunks
tvd_preds = {}
bad_chunks = []
for ci in range(16):
    in_items = json.load(open(E / f"tvd_judge/chunks/chunk_{ci:02d}.json"))
    out_p = E / f"tvd_judge/out/chunk_{ci:02d}.json"
    try:
        out_d = json.load(open(out_p))
        if isinstance(out_d, list):
            out_d = {x["id"]: x.get("strategy_code", x.get("code", "OTHER")) for x in out_d}
        missing = [x["id"] for x in in_items if x["id"] not in out_d]
        invalid = [k for k, v in out_d.items() if str(v).strip().upper() not in FAM]
        if missing or invalid:
            bad_chunks.append((ci, len(missing), len(invalid)))
        for x in in_items:
            code = str(out_d.get(x["id"], "OTHER")).strip().upper()
            if code not in FAM: code = "OTHER"
            tvd_preds[x["id"]] = (x["problem"], code, FAM[code])
    except Exception as ex:
        bad_chunks.append((ci, str(ex)))
print(f"TVD chunks parsed: {len(tvd_preds)}/1600 | anomalies: {bad_chunks}")
new_tvd_df = pd.DataFrame([{"id": k, "problem": v[0], "code": v[1], "fam": v[2]} for k, v in tvd_preds.items()])
print("New CPT-LLM (KL 0.5) raw code distribution:", new_tvd_df["code"].value_counts().to_dict())
print("New CPT-LLM (KL 0.5) 4-family distribution:", (new_tvd_df["fam"].value_counts(normalize=True)*100).round(1).to_dict())

# Compare against old CPT-LLM predictions file to reproduce exact paper TVD
old_ours = pd.read_csv(STVD_DIR / "fraction_ours_humanft_predictions.csv.gz")
old_ours["problem"] = old_ours["problem"].map(norm_prob)
old_ours["fam"] = old_ours["pred_code"].astype(str).str.strip().str.upper().map(lambda c: FAM.get(c, "OTHER"))
print("Old CPT-LLM (beta=0) 4-family distribution:", (old_ours["fam"].value_counts(normalize=True)*100).round(1).to_dict())

# ============================================================
# 3. LLM-JUDGE HUMAN-LIKENESS (FIG 11)
# ============================================================
print("\n=== 3. LLM-JUDGE HUMAN-LIKENESS WIN RATES ===")
keys = pd.read_csv(E / "hl_judge/pair_keys.csv").set_index("id")
hl_votes = {}
hl_bad = []
for p in sorted((E / "hl_judge/out").glob("chunk_*.json")):
    try:
        d = json.load(open(p))
        if isinstance(d, list):
            d = {x["id"]: x.get("preferred", "TIE") for x in d}
        for k, v in d.items():
            hl_votes[k] = str(v).strip().upper()
    except Exception as ex:
        hl_bad.append((p.name, str(ex)))
print(f"HL judged pairs so far: {len(hl_votes)}/4800 | parse errors: {hl_bad}")
if hl_votes:
    jdf = keys.loc[[k for k in hl_votes if k in keys.index]].copy()
    jdf["vote"] = [hl_votes[k] for k in jdf.index]
    jdf["win"] = (jdf["vote"] == jdf["ours_side"]).astype(float)
    jdf["tie"] = (jdf["vote"] == "TIE").astype(float)
    jdf["win_excl_tie"] = np.where(jdf["vote"] == "TIE", np.nan, jdf["win"])
    jdf["win_half_tie"] = np.where(jdf["vote"] == "TIE", 0.5, jdf["win"])
    for fr, g in jdf.groupby("frontier"):
        print(f"  vs {fr:20s} (n={len(g):4d}): win={g['win'].mean()*100:.1f}%, tie={g['tie'].mean()*100:.1f}%, win_excl_tie={g['win_excl_tie'].mean()*100:.1f}%, win_half_tie={g['win_half_tie'].mean()*100:.1f}%")
