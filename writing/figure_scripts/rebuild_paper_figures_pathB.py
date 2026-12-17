#!/usr/bin/env python3
"""Rebuild paper Figures 3, 4, 5, and 10 in the EXACT emnlp-paper visual style
for Path B (Fractions: 5-ep KL beta=0.50; Decimals: 5-ep KL beta=0.13, held-out problems).
"""
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_OUT = REPO_ROOT / "eval/outputs"
FK = EVAL_OUT / "fraction_kl_sweep"
DE = EVAL_OUT / "decimal_reasoning"
DH = DE / "heldout_problems"
PUB = EVAL_OUT / "rerun_decimals_07282026"
HUMAN_CSV = REPO_ROOT / "eval/data/siegler_fraction_human.csv"

sys.path.insert(0, str(FK))
from score_frac_kl import load_human, score_rollout, norm_prob

PAPER = Path(os.environ.get("CPT_LLM_PAPER_DIR", REPO_ROOT / "writing/reproduced_paper"))
FIGS = PAPER / "figures"
TABLES = PAPER / "tables"
TABLE_SEEDS = EVAL_OUT / "paper_table_seeds"
FIGS.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)


def find_csv(path: Path) -> Path:
    if path.exists():
        return path
    gz = Path(f"{path}.gz")
    if gz.exists():
        return gz
    raise FileNotFoundError(f"Missing {path}[.gz]")


def seed_table(name: str) -> Path:
    p = TABLES / name
    return p if p.exists() else TABLE_SEEDS / name

# Exact RGB colors from paper Figure 3
C_HUMAN   = (0.2832, 0.1157, 0.4361)
C_UMA     = (0.2162, 0.3515, 0.5506)
C_PERSONA = (0.6039, 0.6039, 0.6039)
C_CENTAUR = (0.1351, 0.5449, 0.5540)
C_DIRECT  = (0.2328, 0.7322, 0.4593)
C_OURS    = (0.6889, 0.8654, 0.1827)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def wasserstein_1(values, human_values):
    values = np.sort(np.asarray(values, dtype=float))
    human_values = np.sort(np.asarray(human_values, dtype=float))
    support = np.sort(np.unique(np.concatenate([values, human_values])))
    widths = np.diff(support)
    v_cdf = np.searchsorted(values, support[:-1], side="right") / len(values)
    h_cdf = np.searchsorted(human_values, support[:-1], side="right") / len(human_values)
    return float(np.sum(np.abs(v_cdf - h_cdf) * widths))


# =====================================================================
# FIGURE 3: fraction_decimal_per_cell_merged.{pdf,png}
# =====================================================================
def build_fig3():
    h_df, h_cell = load_human()
    # Fraction 5-ep KL beta=0.50 (5 seeds 42-46)
    frac_cells_arr = []
    for s in range(42, 47):
        m = score_rollout(find_csv(FK / f"rollouts/frac_cpt_kl0p5_seed{s}.csv"), h_df, h_cell)
        frac_cells_arr.append(m["cell_accs"].values)
    frac_cells_arr = np.array(frac_cells_arr)
    frac_ours = frac_cells_arr.mean(axis=0)
    frac_ours_sd = frac_cells_arr.std(axis=0, ddof=1)

    frac_labels = ["Add\nED", "Add\nUD", "Sub\nED", "Sub\nUD", "Mul\nED", "Mul\nUD", "Div\nED", "Div\nUD"]
    frac_human   = np.array([77.08, 51.25, 83.75, 58.33, 36.67, 57.50, 27.92, 20.00])
    frac_uma     = np.array([68.42, 52.66, 71.94, 57.98, 57.13, 66.27, 29.42, 20.68])
    frac_persona = np.array([50.00, 53.00, 100.0, 100.0, 100.0, 100.0, 34.00,  9.00])
    frac_centaur = np.array([80.50, 42.50, 86.00, 57.50, 89.50, 89.00, 69.50, 63.00])
    frac_direct  = np.array([49.02,  5.08, 59.57,  8.98, 49.61, 62.30, 17.19, 11.91])

    # Decimal held-out problems x held-out students (5-ep KL beta=0.13)
    test = pd.read_csv(DE / "data/test_humans.csv")
    test["cell"] = test.operation + " " + test.operands
    dec_order = ["Add EDD", "Add UDD", "Add D-W", "Mul EDD", "Mul UDD", "Mul D-W"]
    dec_labels = [c.replace(" ", "\n") for c in dec_order]
    dec_human = test.groupby("cell").acc.mean().reindex(dec_order).values * 100.0
    pc = pd.read_csv(PUB / "evaluation/per_cell.csv")
    def pub_c(key):
        return pc[pc.model_key == key].groupby("cell")["model_accuracy"].mean().reindex(dec_order).values * 100.0
    dec_uma = pub_c("UMA")
    dec_persona = pub_c("Claude Sonnet 4.6 [err_forgot_kcf]")
    dec_centaur = pub_c("Centaur-70B")

    def ho_c(arm):
        arr = []
        for s in range(42, 47):
            d = pd.concat([pd.read_csv(find_csv(DH / f"rollouts/{arm}_{f}_seed{s}.csv")) for f in ["fold0", "fold1"]], ignore_index=True)
            d["cell"] = d.operation + " " + d.operands
            arr.append(d.groupby("cell").is_correct.mean().reindex(dec_order).values * 100.0)
        arr = np.array(arr)
        return arr.mean(axis=0), arr.std(axis=0, ddof=1)

    dec_direct, _ = ho_c("direct_reasoning_structured")
    dec_ours, dec_ours_sd = ho_c("cpt_reasoning_structured_kl0p13")

    def mae(v, h): return float(np.mean(np.abs(v - h)))

    fig, axes = plt.subplots(1, 2, figsize=(13.1, 4.25), dpi=300,
                             gridspec_kw={"width_ratios": [8, 6.2], "wspace": 0.14})
    panels = [
        (axes[0], "Fraction", frac_labels, frac_human, frac_uma, frac_persona, frac_centaur, frac_direct, frac_ours, frac_ours_sd, True),
        (axes[1], "Decimal",  dec_labels,  dec_human,  dec_uma,  dec_persona,  dec_centaur,  dec_direct,  dec_ours,  dec_ours_sd,  False),
    ]
    for ax, title, xlabels, h, uma, pers, cent, direct, ours, ours_sd, show_y in panels:
        series = [
            ("Human", h, C_HUMAN, None),
            (f"UMA (MAE = {mae(uma, h):.1f})", uma, C_UMA, None),
            (f"Best persona prompt ({mae(pers, h):.1f})", pers, C_PERSONA, None),
            (f"Centaur-70B ({mae(cent, h):.1f})", cent, C_CENTAUR, None),
            (f"Direct human FT ({mae(direct, h):.1f})", direct, C_DIRECT, None),
            (f"CPT-LLM (ours) ({mae(ours, h):.1f})", ours, C_OURS, ours_sd),
        ]
        x = np.arange(len(xlabels))
        w = 0.80 / len(series)
        offsets = (np.arange(len(series)) - (len(series) - 1) / 2.0) * w
        ax.yaxis.grid(True, color="#E5E5E5", linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)
        for off, (lbl, vals, col, yerr) in zip(offsets, series):
            ax.bar(x + off, vals, width=w, color=col, edgecolor="white", linewidth=0.45,
                   label=lbl, zorder=3, yerr=yerr,
                   error_kw=dict(elinewidth=0.85, capsize=1.8, ecolor="#222222", capthick=0.85, zorder=4))
        ax.set_title(title, fontsize=15, fontweight="bold", pad=10)
        ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=11)
        ax.set_yticks([0, 20, 40, 60, 80, 100]); ax.tick_params(axis="y", labelsize=11)
        ax.set_ylim(0, 142)
        if show_y: ax.set_ylabel("Accuracy (%)", fontsize=12.5, labelpad=6)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.9); ax.spines["bottom"].set_linewidth(0.9)
        leg = ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=10.2,
                        columnspacing=1.2, handlelength=1.2, handletextpad=0.5, bbox_to_anchor=(0.50, 1.00))
        leg.get_texts()[-1].set_fontweight("bold")

    fig.subplots_adjust(left=0.06, right=0.99, top=0.89, bottom=0.14)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"fraction_decimal_per_cell_merged.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Fig 3 rebuilt: Fraction MAE={mae(frac_ours, frac_human):.2f} | Decimal MAE={mae(dec_ours, dec_human):.2f}")


# =====================================================================
# FIGURE 4: fraction_strategy_alignment.{pdf,png}
# =====================================================================
def build_fig4():
    FAM = {"KDON": "AS", "CDON": "AS", "ONOD": "M", "ICDM": "D", "CROP": "D", "OTHER": "OTHER"}
    FAMS = ["AS", "M", "D", "OTHER"]
    HMAP = {"OpNumKeepDen": "AS", "IndepComp": "M", "InvertOper": "D", "Other/None": "OTHER"}

    h = pd.read_csv(HUMAN_CSV, low_memory=False)
    h["prob"] = h["prob"].map(norm_prob)
    h["fam"] = h["strat"].map(lambda s: HMAP.get(str(s).strip(), "OTHER"))
    prob_cell = h.groupby("prob")[["operation", "operands"]].first().to_dict("index")
    OPLAB = {"add": "Add", "sub": "Sub", "mul": "Mul", "div": "Div"}
    prob_to_cell = {p: f"{OPLAB[v['operation']]}-{v['operands']}" for p, v in prob_cell.items()}

    # Load UMA native strategy tags from verification_full_results.csv.gz
    u = pd.read_csv(EVAL_OUT / "uma_reference/verification_full_results.csv.gz", low_memory=False)
    u["prob"] = u["prob"].map(norm_prob)
    u_as = (u["KDON_AS"] + u["KDON_OG"] + u["CDON_AS"] + u["CDON_OG"]) > 0
    u_m  = (u["ONOD_M"] + u["ONOD_OG"]) > 0
    u_d  = (u["ICDM_D"] + u["ICDM_OG"] + u["CROP_M"]) > 0
    u["fam"] = np.where(u_d, "D", np.where(u_m, "M", np.where(u_as, "AS", "OTHER")))

    def load_pred_csv(fn):
        d = pd.read_csv(EVAL_OUT / "strategy_tvd" / fn)
        d["prob"] = d["problem"].map(norm_prob)
        d["fam"] = d["pred_code"].astype(str).str.strip().str.upper().map(lambda c: FAM.get(c, "OTHER"))
        return d

    cent = load_pred_csv("fraction_centaur_70b_predictions.csv.gz")
    direct = load_pred_csv("fraction_direct_human_ft_predictions.csv.gz")

    # Load NEW CPT-LLM (5-ep KL beta=0.50) 2-shot Flash labels
    new_rows = []
    for ci in range(16):
        inp = json.load(open(FK / f"tvd_judge/chunks/chunk_{ci:02d}.json"))
        out = json.load(open(FK / f"tvd_judge/out_flash/chunk_{ci:02d}.json"))
        if isinstance(out, list): out = {x["id"]: x.get("strategy_code", "OTHER") for x in out}
        for x in inp:
            c = str(out.get(x["id"], "OTHER")).strip().upper()
            new_rows.append({"prob": norm_prob(x["problem"]), "fam": FAM.get(c, "OTHER")})
    ours = pd.DataFrame(new_rows)

    def pdist(df):
        return {p: np.array([g["fam"].value_counts(normalize=True).get(f, 0.0) for f in FAMS]) for p, g in df.groupby("prob")}

    hd = pdist(h)
    sources = [("Human", h), ("UMA", u), ("Centaur-70B", cent), ("Direct human FT", direct), ("CPT-LLM (ours)", ours)]
    sdists = {name: pdist(df) for name, df in sources}

    tvds = {}
    pp_rows = []
    for name in ["UMA", "Centaur-70B", "Direct human FT", "CPT-LLM (ours)"]:
        vals = []
        for p in sorted(hd):
            t = float(0.5 * np.abs(hd[p] - sdists[name][p]).sum())
            vals.append(t)
            pp_rows.append({"source": name, "problem": p, "tvd": t})
        tvds[name] = float(np.mean(vals))

    # Update summary CSVs in tables/
    pd.DataFrame(pp_rows).to_csv(TABLES / "fraction_strategy_alignment_per_problem.csv", index=False)
    summ_df = pd.read_csv(seed_table("fraction_strategy_alignment_summary.csv"))
    rng = np.random.default_rng(42)
    ours_vals = np.array([0.5 * np.abs(hd[p] - sdists["CPT-LLM (ours)"][p]).sum() for p in sorted(hd)])
    boots = [rng.choice(ours_vals, size=len(ours_vals), replace=True).mean() for _ in range(5000)]
    summ_df.loc[summ_df["source"] == "CPT-LLM (ours)", "problem_macro_tvd"] = tvds["CPT-LLM (ours)"]
    summ_df.loc[summ_df["source"] == "CPT-LLM (ours)", "ci_low"] = float(np.quantile(boots, 0.025))
    summ_df.loc[summ_df["source"] == "CPT-LLM (ours)", "ci_high"] = float(np.quantile(boots, 0.975))
    summ_df.to_csv(TABLES / "fraction_strategy_alignment_summary.csv", index=False)

    # Exact Figure 4 visual layout: (a) left TVD bar chart + (b) right 2x4 stacked horizontal bars
    fig = plt.figure(figsize=(13.0, 4.85), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 3.15], wspace=0.22)

    # Panel (a): TVD bars
    ax_a = fig.add_subplot(gs[0, 0])
    bar_names = ["UMA", "Centaur-\n70B", "Direct\nhuman FT", "CPT-LLM\n(ours)"]
    bar_keys  = ["UMA", "Centaur-70B", "Direct human FT", "CPT-LLM (ours)"]
    bar_vals  = [tvds[k] for k in bar_keys]
    bar_cols  = [C_UMA, C_CENTAUR, C_DIRECT, C_OURS]
    x = np.arange(len(bar_keys))
    ax_a.yaxis.grid(True, color="#E5E5E5", linewidth=0.7, zorder=0)
    ax_a.set_axisbelow(True)
    ax_a.bar(x, bar_vals, width=0.68, color=bar_cols, edgecolor="white", linewidth=0.5, zorder=3)
    for xi, (k, v) in enumerate(zip(bar_keys, bar_vals)):
        fw = "bold" if k in ("UMA", "CPT-LLM (ours)") else "normal"
        ax_a.text(xi, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=10.5, fontweight=fw, color="#111111")
    ax_a.set_title("(a) Fraction strategy alignment", fontsize=13.5, fontweight="bold", pad=10)
    ax_a.set_ylabel("TVD to human (lower is better)", fontsize=11.5)
    ax_a.set_xticks(x); ax_a.set_xticklabels(bar_names, fontsize=10.2)
    for idx in (0, 3):
        ax_a.get_xticklabels()[idx].set_fontweight("bold")
    ax_a.set_yticks([0.0, 0.1, 0.2, 0.3]); ax_a.tick_params(axis="y", labelsize=10.5)
    ax_a.set_ylim(0, 0.37)
    ax_a.spines["top"].set_visible(False); ax_a.spines["right"].set_visible(False)

    # Panel (b): 2x4 grid of stacked horizontal bars
    sub_gs = gs[0, 1].subgridspec(2, 4, hspace=0.38, wspace=0.14)
    cell_grid = [["Add-ED", "Sub-ED", "Mul-ED", "Div-ED"],
                 ["Add-UD", "Sub-UD", "Mul-UD", "Div-UD"]]
    row_labels = ["Human", "UMA", "Centaur", "Direct FT", "CPT-LLM"]
    row_keys   = ["Human", "UMA", "Centaur-70B", "Direct human FT", "CPT-LLM (ours)"]
    fam_cols   = ["#4c78a8", "#f58518", "#54a24b", "#bab0ac"]
    fam_names  = ["Operate numerator / keep denominator", "Operate components independently",
                  "Invert / cross-operate", "Other / none"]

    # Compute mean strategy distribution per cell (average over the 2 problems in each cell)
    cell_probs = {}
    for p, c in prob_to_cell.items():
        cell_probs.setdefault(c, []).append(p)

    for ri in range(2):
        for ci in range(4):
            cell_name = cell_grid[ri][ci]
            ax = fig.add_subplot(sub_gs[ri, ci])
            probs_in_c = sorted(cell_probs[cell_name])
            y = np.arange(len(row_keys))[::-1]
            for yi, rk in zip(y, row_keys):
                vec = np.mean([sdists[rk][p] for p in probs_in_c], axis=0) * 100.0
                left = 0.0
                for fv, fc in zip(vec, fam_cols):
                    ax.barh(yi, fv, left=left, height=0.72, color=fc, edgecolor="white", linewidth=0.5, zorder=3)
                    left += fv
            ax.set_title(cell_name, fontsize=11.5, pad=4)
            ax.set_xlim(0, 100)
            ax.set_xticks([0, 50, 100])
            ax.xaxis.grid(True, color="#E5E5E5", linewidth=0.6, zorder=0)
            ax.set_axisbelow(True)
            if ri == 1:
                ax.set_xticklabels(["0", "50", "100"], fontsize=9.8)
            else:
                ax.set_xticklabels([])
            ax.set_yticks(y)
            if ci == 0:
                ax.set_yticklabels(row_labels, fontsize=10.2)
                for idx in (1, 4):
                    ax.get_yticklabels()[idx].set_fontweight("bold")
            else:
                ax.set_yticklabels([])
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Panel (b) title, legend, and shared xlabel
    fig.text(0.64, 0.96, "(b) Strategy distributions by problem type", ha="center", va="top", fontsize=13.5, fontweight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=fc, edgecolor="none") for fc in fam_cols]
    fig.legend(handles, fam_names, loc="upper center", bbox_to_anchor=(0.64, 0.90), ncol=4,
               frameon=False, fontsize=9.6, columnspacing=0.9, handlelength=1.1, handletextpad=0.45)
    fig.text(0.64, 0.02, "Strategy share (%)", ha="center", va="bottom", fontsize=11.5)

    fig.subplots_adjust(left=0.055, right=0.99, top=0.79, bottom=0.13)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"fraction_strategy_alignment.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Fig 4 rebuilt: UMA={tvds['UMA']:.3f}, Centaur={tvds['Centaur-70B']:.3f}, Direct={tvds['Direct human FT']:.3f}, CPT-LLM(KL0.5)={tvds['CPT-LLM (ours)']:.3f}")


# =====================================================================
# FIGURES 5 & 10: learner_accuracy_matched & stage_inheritance_matched
# =====================================================================
def build_figs_5_and_10():
    human_df = pd.read_csv(HUMAN_CSV, low_memory=False)
    human = (human_df.groupby("subjid", sort=False)["acc"].mean() * 100.0).to_numpy()

    # Load new 60 x 1,000 Stage 2 KL 0.50 learner matrix
    frames = [pd.read_csv(FK / f"grid_1000_kl0p5/grid_stage2_r{r:04d}.csv.gz",
                          usecols=["profile_id", "g", "d", "rt", "ice", "repeat", "is_correct"])
              for r in range(60)]
    df2 = pd.concat(frames, ignore_index=True)
    acc2 = (df2.groupby(["profile_id", "repeat"])["is_correct"].mean() * 100.0).unstack()
    grid = df2.drop_duplicates("profile_id").set_index("profile_id")[["g", "d", "rt", "ice"]].loc[acc2.index]
    m_cpt = acc2.to_numpy()

    w1_cpt = np.array([wasserstein_1(m_cpt[:, s], human) for s in range(60)])
    s_cpt = np.sort(m_cpt, axis=0)
    cpt_curve = pd.DataFrame({
        "method": "CPT-LLM",
        "rank": np.linspace(0, 1, 1000),
        "median": np.median(s_cpt, axis=1),
        "lo": np.quantile(s_cpt, 0.025, axis=1),
        "hi": np.quantile(s_cpt, 0.975, axis=1),
    })

    # Splice into existing matched curves & W1 tables (preserving exact UMA / Base / Instruct)
    old_curves = pd.read_csv(seed_table("learner_accuracy_matched_curves.csv"))
    new_curves = pd.concat([old_curves[old_curves["method"] != "CPT-LLM"], cpt_curve], ignore_index=True)
    new_curves.to_csv(TABLES / "learner_accuracy_matched_curves.csv", index=False, float_format="%.4f")

    old_w1 = pd.read_csv(seed_table("learner_accuracy_matched_w1.csv"))
    old_w1.loc[old_w1["method"] == "CPT-LLM", ["w1_mean", "w1_sd", "w1_min", "w1_max", "min_acc_median", "max_acc_median"]] = [
        w1_cpt.mean(), w1_cpt.std(ddof=1), w1_cpt.min(), w1_cpt.max(),
        float(np.median(s_cpt[0])), float(np.median(s_cpt[-1])),
    ]
    old_w1.to_csv(TABLES / "learner_accuracy_matched_w1.csv", index=False, float_format="%.3f")
    w1 = old_w1.set_index("method")["w1_mean"]
    curves = {m: g for m, g in new_curves.groupby("method")}

    # --- Figure 5: exact build_matched_learner_figure.py styling ---
    sns.set_style("ticks"); sns.set_context("paper")
    fig, ax = plt.subplots(1, 1, figsize=(3.9, 3.15), dpi=300)
    x = np.linspace(0, 1, len(human))
    ax.plot(x, np.sort(human), color="#222222", linewidth=1.7, drawstyle="steps-post",
            label="Human ($W_1 = 0.0$)", zorder=2)
    styles = {
        "UMA": dict(color="#888888", linewidth=1.6, linestyle=":", drawstyle="steps-post"),
        "Qwen3-4B-Base + persona": dict(fmt="o--", color=plt.cm.viridis(0.08), markersize=4.0, linewidth=1.3),
        "Qwen3-4B-Instruct + persona": dict(fmt="s--", color=plt.cm.viridis(0.72), markersize=3.8, linewidth=1.3),
        "CPT-LLM": dict(color=plt.cm.viridis(0.38), linewidth=2.1),
    }
    labels = {
        "UMA": f"UMA ($W_1 = {w1['UMA']:.1f}$)",
        "Qwen3-4B-Base + persona": f"Qwen3-4B-Base + persona\n($W_1 = {w1['Qwen3-4B-Base + persona']:.1f}$)",
        "Qwen3-4B-Instruct + persona": f"Qwen3-4B-Instruct + persona\n($W_1 = {w1['Qwen3-4B-Instruct + persona']:.1f}$)",
        "CPT-LLM": f"CPT-LLM (ours; $W_1 = {w1['CPT-LLM']:.1f}$)",
    }
    zorder = {"UMA": 2, "Qwen3-4B-Base + persona": 3, "Qwen3-4B-Instruct + persona": 3, "CPT-LLM": 4}
    for name in ("UMA", "Qwen3-4B-Base + persona", "Qwen3-4B-Instruct + persona", "CPT-LLM"):
        c, style = curves[name], dict(styles[name])
        fmt = [style.pop("fmt")] if "fmt" in style else []
        step = "post" if style.get("drawstyle") == "steps-post" else None
        ax.fill_between(c["rank"], c["lo"], c["hi"], color=style["color"], alpha=0.15, linewidth=0, step=step, zorder=zorder[name] - 1)
        ax.plot(c["rank"], c["median"], *fmt, label=labels[name], zorder=zorder[name], **style)
    ax.set_xlim(0, 1); ax.set_ylim(0, 100)
    ax.set_xlabel("Rank (sorted by accuracy)", fontsize=10)
    ax.set_ylabel("Accuracy (%)", fontsize=10)
    ax.tick_params(axis="both", labelsize=9)
    sns.despine(ax=ax)
    handles, legend_labels = ax.get_legend_handles_labels()
    order = [0, 1, 4, 2, 3]
    ax.legend([handles[i] for i in order], [legend_labels[i] for i in order],
              loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False,
              fontsize=7.8, columnspacing=1.0, handlelength=2.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"learner_accuracy_matched.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"Fig 5 rebuilt: CPT-LLM W1={w1['CPT-LLM']:.3f}")

    # --- Figure 10: exact build_matched_stage_inheritance_figure.py styling ---
    s1 = pd.read_csv(EVAL_OUT / "profile_controllability/profile_spread_distill_full1000_per_sample.csv.gz",
                     usecols=["g", "d", "rt", "ice", "is_correct"])
    s1_prof = s1.groupby(["g", "d", "rt", "ice"])["is_correct"].mean() * 100.0
    s2_prof = pd.concat([grid, acc2.mean(axis=1).rename("s2")], axis=1).set_index(["g", "d", "rt", "ice"])["s2"]
    uma_df = pd.read_csv(EVAL_OUT / "profile_controllability/base_4b_per_profile_with_uma.csv")
    uma_prof = uma_df.set_index(["g", "d", "rt", "ice"])["uma_acc"] * (100.0 if uma_df["uma_acc"].max() <= 1.01 else 1.0)
    merged = pd.DataFrame({"s1": s1_prof, "s2": s2_prof, "uma": uma_prof}).dropna()

    PARAM_SPECS = [
        ("g",   "Choice consistency ($g$)",          "#4c78a8", "o"),
        ("d",   "Learning from errors ($d$)",        "#f58518", "s"),
        ("rt",  "Fact-retrieval threshold ($rt$)",   "#54a24b", "^"),
        ("ice", "Initial counting experience ($ice$)", "#b279a2", "D"),
    ]
    eff_rows = []
    for p, _, _, _ in PARAM_SPECS:
        b = merged["s1"].groupby(level=p).mean()
        a = merged["s2"].groupby(level=p).mean()
        for lv in b.index:
            eff_rows.append(dict(parameter=p, level=float(lv),
                                 distill_effect=float(b[lv] - b.mean()),
                                 humanft_effect=float(a[lv] - a.mean())))
    effects = pd.DataFrame(eff_rows)
    effect_r = effects["distill_effect"].corr(effects["humanft_effect"])
    s2_uma_r = merged["s2"].corr(merged["uma"])
    s2_uma_rho = merged["s2"].corr(merged["uma"], method="spearman")

    # Stage 1 sorted curve (1,000 profiles from single-sample profile_spread_distill)
    s1_sorted = np.sort(s1_prof.to_numpy())
    x_s1 = np.linspace(0, 1, len(s1_sorted))
    c_uma = curves["UMA"]
    c_s2 = curves["CPT-LLM"]

    fig, (dist_ax, inh_ax) = plt.subplots(1, 2, figsize=(8.2, 3.75), dpi=300,
                                          gridspec_kw={"width_ratios": [1.18, 0.90]})
    dist_ax.plot(np.linspace(0, 1, len(human)), np.sort(human), color="#222222", linewidth=1.9,
                 drawstyle="steps-post", label="Students", zorder=4)
    dist_ax.fill_between(c_uma["rank"], c_uma["lo"], c_uma["hi"], step="post", color="#888888", alpha=0.12, linewidth=0, zorder=1)
    dist_ax.plot(c_uma["rank"], c_uma["median"], drawstyle="steps-post", color="#888888", linewidth=1.7, linestyle=":", label="UMA", zorder=3)
    dist_ax.plot(x_s1, s1_sorted, drawstyle="steps-post", color="#2f6f91", linewidth=1.8, linestyle="--", label="Stage 1: Distillation", zorder=3)
    dist_ax.fill_between(c_s2["rank"], c_s2["lo"], c_s2["hi"], step="post", color="#2f6f91", alpha=0.12, linewidth=0, zorder=1)
    dist_ax.plot(c_s2["rank"], c_s2["median"], drawstyle="steps-post", color="#2f6f91", linewidth=2.0, linestyle="-", label="Stage 2: CPT-LLM", zorder=3)
    dist_ax.set_title("(a) Learner-accuracy distributions", fontsize=11.6, pad=6)
    dist_ax.set_xlabel("Learner percentile", fontsize=10.2)
    dist_ax.set_ylabel("Accuracy (%)", fontsize=10.2)
    dist_ax.set_xlim(0, 1); dist_ax.set_ylim(0, 100)
    dist_ax.tick_params(labelsize=9.3)
    dist_ax.grid(axis="y", color="#e2e2e2", linewidth=0.5, alpha=0.8)

    max_eff = max(effects["distill_effect"].abs().max(), effects["humanft_effect"].abs().max())
    limit = max(5.0, np.ceil((max_eff + 0.5) / 2) * 2)
    for p, lbl, col, mk in PARAM_SPECS:
        f = effects[effects["parameter"].eq(p)]
        inh_ax.scatter(f["distill_effect"], f["humanft_effect"], s=34, color=col, marker=mk,
                       alpha=0.88, edgecolors="white", linewidths=0.35, label=lbl, zorder=3)
    inh_ax.plot([-limit, limit], [-limit, limit], color="#777777", linewidth=1.0, linestyle="--", zorder=1)
    inh_ax.axhline(0, color="#dddddd", linewidth=0.6, zorder=0)
    inh_ax.axvline(0, color="#dddddd", linewidth=0.6, zorder=0)
    inh_ax.text(0.05, 0.95, rf"$r={effect_r:.2f}$", transform=inh_ax.transAxes, ha="left", va="top", fontsize=9.6)
    inh_ax.set_title("(b) Parameter effects retained", fontsize=11.3, pad=6)
    inh_ax.set_xlabel("Stage 1 effect on accuracy (%)", fontsize=9.6)
    inh_ax.set_ylabel("Stage 2 effect on accuracy (%)", fontsize=9.6)
    inh_ax.set_xlim(-limit, limit); inh_ax.set_ylim(-limit, limit)
    inh_ax.set_aspect("equal", adjustable="box")
    inh_ax.tick_params(labelsize=9.1)
    inh_ax.grid(color="#eeeeee", linewidth=0.4, alpha=0.7)
    inh_ax.legend(loc="lower right", frameon=False, fontsize=8.2, handletextpad=0.4, labelspacing=0.3)

    handles, labels_l = dist_ax.get_legend_handles_labels()
    fig.legend(handles, labels_l, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=4,
               frameon=False, fontsize=8.7, handlelength=2.0, columnspacing=1.1)
    for ax in (dist_ax, inh_ax):
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.17, top=0.76, wspace=0.36)
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"profile_controllability_stage_inheritance_matched.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"Fig 10 rebuilt: param effect r={effect_r:.3f}, Stage2 vs UMA r={s2_uma_r:.3f} (rho={s2_uma_rho:.3f})")


if __name__ == "__main__":
    build_fig3()
    build_fig4()
    build_figs_5_and_10()
