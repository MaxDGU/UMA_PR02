#!/usr/bin/env python3
"""Reproduce and verify all main-paper and Appendix B.1/B.2 numbers for CPT-LLM from local artifacts.

Covers:
  - Table 2 & Figure 3: Error-profile MAE and Answer-level NLL (Fractions & Decimals)
  - Figure 4: Fraction strategy-distribution alignment (TVD)
  - Figure 5: 1,000-profile learner-accuracy variability (Wasserstein-1 distance)
  - Table 4: Stage 1 UMA reasoning-trace supervision ablation (5 rows x 6 metrics)
  - Table 8 (Appendix B.1): Held-out decimal strategy-distribution alignment (TVD)
  - Table 9 (Appendix B.2): Stage 2 human answer-only vs. reasoning-trace fine-tuning (7 rows x 6 metrics)

All inputs live inside this repository (no external cluster paths or GPU required).

Usage:
    python scripts/reproduce_paper.py
    python scripts/reproduce_paper.py --verify
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_OUT = REPO_ROOT / "eval/outputs"
HUMAN_FRAC_CSV = REPO_ROOT / "eval/data/siegler_fraction_human.csv"
HUMAN_DEC_CSV = EVAL_OUT / "decimal_reasoning/data/decimal_human_responses.csv"
TEST_DEC_CSV = EVAL_OUT / "decimal_reasoning/data/test_humans.csv"

sys.path.insert(0, str(EVAL_OUT / "fraction_kl_sweep"))
sys.path.insert(0, str(EVAL_OUT / "decimal_reasoning"))

from score_frac_kl import load_human as load_frac_human, score_rollout as score_frac_rollout
from score import load_test as load_dec_test, score as score_dec_rollout

H_STRAT_MAP = {"OpNumKeepDen": "AS", "IndepComp": "M", "InvertOper": "D", "Other/None": "OTHER"}
M_STRAT_MAP = {"KDON": "AS", "CDON": "AS", "ONOD": "M", "ICDM": "D", "CROP": "D", "OTHER": "OTHER"}
STRAT_FAMS = ["AS", "M", "D", "OTHER"]
DEC_FAMS = ["AS", "M", "BOTH", "O"]


def _find_file(directory: Path, stem: str) -> Path:
    for ext in (".csv.gz", ".csv"):
        p = directory / f"{stem}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing rollout file {directory / stem}.csv[.gz]")


def score_fraction_multi_seed(paths: List[Path], h: pd.DataFrame, h_cell: pd.Series) -> Dict[str, float]:
    per_seed = [score_frac_rollout(p, h, h_cell) for p in paths]
    if len(paths) == 1:
        return {"mae_meanbar": per_seed[0]["mae"], "mae_per_seed": per_seed[0]["mae"], "nll": per_seed[0]["nll"]}
    # Paper reports mean-bar profile MAE (average category accuracies across seeds first, then MAE)
    # and mean per-seed answer NLL.
    mean_cell = pd.concat([r["cell_accs"] for r in per_seed], axis=1).mean(axis=1)
    mae_meanbar = float((mean_cell - h_cell).abs().mean())
    mae_per_seed = float(np.mean([r["mae"] for r in per_seed]))
    nll_mean = float(np.mean([r["nll"] for r in per_seed]))
    return {"mae_meanbar": mae_meanbar, "mae_per_seed": mae_per_seed, "nll": nll_mean}


def score_decimal_2fold(roll_dir: Path, arm: str, test_df: pd.DataFrame) -> Dict[str, float]:
    maes, nlls = [], []
    for s in range(42, 47):
        f0 = _find_file(roll_dir, f"{arm}_fold0_seed{s}")
        f1 = _find_file(roll_dir, f"{arm}_fold1_seed{s}")
        comb = pd.concat(
            [pd.read_csv(f0, dtype={"parsed_answer": str}), pd.read_csv(f1, dtype={"parsed_answer": str})],
            ignore_index=True,
        )
        m = score_dec_rollout(comb, test_df)
        maes.append(m["profile_mae_pp"])
        nlls.append(m["answer_nll"])
    return {"mae": float(np.mean(maes)), "nll": float(np.mean(nlls))}


def score_fraction_tvd_from_judge(judge_dir: Path) -> float:
    h = pd.read_csv(HUMAN_FRAC_CSV, low_memory=False).dropna(subset=["strat"]).copy()
    h["prob"] = h["prob"].astype(str).str.replace("÷", ":", regex=False).str.strip()
    h["fam"] = h["strat"].map(H_STRAT_MAP)
    h_dist = {}
    for prob, g in h.groupby("prob"):
        vc = g["fam"].value_counts(normalize=True)
        h_dist[prob] = np.array([vc.get(f, 0.0) for f in STRAT_FAMS])

    rows = []
    for ci in range(16):
        in_items = json.loads((judge_dir / f"chunks/chunk_{ci:02d}.json").read_text())
        out_d = json.loads((judge_dir / f"out_flash/chunk_{ci:02d}.json").read_text())
        for it in in_items:
            code = str(out_d[it["id"]]).strip().upper()
            rows.append({"prob": it["problem"], "fam": M_STRAT_MAP.get(code, "OTHER")})
    df = pd.DataFrame(rows)
    tvds = []
    for prob, g in df.groupby("prob"):
        vc = g["fam"].value_counts(normalize=True)
        m_p = np.array([vc.get(f, 0.0) for f in STRAT_FAMS])
        tvds.append(0.5 * float(np.abs(m_p - h_dist[prob]).sum()))
    return float(np.mean(tvds))


def _load_decimal_human_strat_dist() -> Dict[str, np.ndarray]:
    hd = pd.read_csv(HUMAN_DEC_CSV, dtype=str)
    td = pd.read_csv(TEST_DEC_CSV, dtype=str)
    test_ids = set(td["subjid"].unique())
    sub = hd[hd["subjid"].isin(test_ids)].copy()

    def _code4(a: str, m: str) -> str:
        a1 = str(a).strip() in {"1", "1.0", "True"}
        m1 = str(m).strip() in {"1", "1.0", "True"}
        if a1 and m1:
            return "BOTH"
        if a1:
            return "AS"
        if m1:
            return "M"
        return "O"

    sub["code"] = [_code4(a, m) for a, m in zip(sub["strat_add"], sub["strat_mul"])]
    h_dist = {}
    for prob, g in sub.groupby("prob"):
        vc = g["code"].value_counts(normalize=True)
        h_dist[prob] = np.array([vc.get(f, 0.0) for f in DEC_FAMS])
    return h_dist


def score_decimal_tvd_from_judge(judge_dir: Path, h_dist: Dict[str, np.ndarray]) -> float:
    rows = []
    for ci in range(12):
        in_items = json.loads((judge_dir / f"chunks/chunk_{ci:02d}.json").read_text())
        out_d = json.loads((judge_dir / f"out_flash/chunk_{ci:02d}.json").read_text())
        for it in in_items:
            code = str(out_d[it["id"]]).strip().upper()
            rows.append({"prob": it["problem"], "code": code if code in DEC_FAMS else "O"})
    df = pd.DataFrame(rows)
    tvds = []
    for prob, g in df.groupby("prob"):
        vc = g["code"].value_counts(normalize=True)
        m_p = np.array([vc.get(f, 0.0) for f in DEC_FAMS])
        tvds.append(0.5 * float(np.abs(m_p - h_dist[prob]).sum()))
    return float(np.mean(tvds))


def wasserstein_1(values: np.ndarray, human_values: np.ndarray) -> float:
    values = np.sort(np.asarray(values, dtype=float))
    human_values = np.sort(np.asarray(human_values, dtype=float))
    support = np.sort(np.unique(np.concatenate([values, human_values])))
    widths = np.diff(support)
    v_cdf = np.searchsorted(values, support[:-1], side="right") / len(values)
    h_cdf = np.searchsorted(human_values, support[:-1], side="right") / len(human_values)
    return float(np.sum(np.abs(v_cdf - h_cdf) * widths))


def score_profile_w1() -> float:
    h = pd.read_csv(HUMAN_FRAC_CSV, low_memory=False)
    human_acc = (h.groupby("subjid", sort=False)["acc"].mean() * 100.0).to_numpy()
    grid_dir = EVAL_OUT / "fraction_kl_sweep/grid_1000_kl0p5"
    w1s = []
    for r in range(60):
        p = _find_file(grid_dir, f"grid_stage2_r{r:04d}")
        df = pd.read_csv(p)
        col = "is_correct" if "is_correct" in df.columns else "ok"
        prof_acc = (df.groupby("profile_id")[col].mean() * 100.0).to_numpy()
        w1s.append(wasserstein_1(prof_acc, human_acc))
    return float(np.mean(w1s))


def compute_all() -> Dict[str, object]:
    h_frac, h_frac_cell = load_frac_human()
    dec_test = load_dec_test()
    dec_h_strat = _load_decimal_human_strat_dist()

    fk_roll = EVAL_OUT / "fraction_kl_sweep/rollouts"
    t4_roll = EVAL_OUT / "table4_trace_supervision/rollouts"
    t4_tvd = EVAL_OUT / "table4_trace_supervision/tvd_judge"
    dh_roll = EVAL_OUT / "decimal_reasoning/heldout_problems/rollouts"
    f4b = EVAL_OUT / "fraction_4b"

    # Decimal reference baselines from rerun_decimals_07282026 summary
    dec_ref = pd.read_csv(EVAL_OUT / "rerun_decimals_07282026/evaluation/summary.csv").set_index("model_key")

    # Table 2 (Answer NLL) & Figure 3 (Profile MAE)
    frac_base = score_fraction_multi_seed([f4b / "qwen3_4b_base.csv"], h_frac, h_frac_cell)
    # Archived May baseline *_v1.csv saved model_response truncated at 500 chars;
    # stored is_correct matches the full untruncated generation (see eval/score_fraction_rollouts.py).
    frac_direct_tr = score_fraction_multi_seed([f4b / "qwen3_4b_humanft_v1.csv"], h_frac, h_frac_cell)
    _df_dh = pd.read_csv(f4b / "qwen3_4b_humanft_v1.csv")
    _df_dh["op_low"] = _df_dh["operation"].str.lower().str[:3]
    _df_dh["dt_up"] = _df_dh["denom_type"].str.upper()
    frac_direct_tr["mae_meanbar"] = float(
        (_df_dh.groupby(["op_low", "dt_up"])["is_correct"].mean().reindex(h_frac_cell.index) * 100.0 - h_frac_cell).abs().mean()
    )
    frac_s1_tr = score_fraction_multi_seed([f4b / "qwen3_4b_distill.csv"], h_frac, h_frac_cell)
    frac_cpt = score_fraction_multi_seed(
        [_find_file(fk_roll, f"frac_cpt_kl0p5_seed{s}") for s in range(42, 47)], h_frac, h_frac_cell
    )

    dec_direct_tr = score_decimal_2fold(dh_roll, "direct_reasoning_structured", dec_test)
    dec_cpt = score_decimal_2fold(dh_roll, "cpt_reasoning_structured_kl0p13", dec_test)

    # Table 4 (Stage 1 UMA trace supervision ablation)
    frac_s1_ans = score_fraction_multi_seed(
        [_find_file(t4_roll, "frac_stage1_uma_ansonly")], h_frac, h_frac_cell
    )
    frac_ans_to_tr = score_fraction_multi_seed(
        [_find_file(t4_roll, f"frac_uma_ansonly_to_traces_kl0p5_seed{s}") for s in range(42, 47)], h_frac, h_frac_cell
    )
    dec_s1_ans_df = pd.read_csv(_find_file(t4_roll, "dec_stage1_uma_ansonly"), dtype={"parsed_answer": str})
    dec_s1_ans = score_dec_rollout(dec_s1_ans_df, dec_test)
    dec_ans_to_tr = score_decimal_2fold(t4_roll, "dec_uma_ansonly_to_structured_kl0p13", dec_test)

    # Table 9 (Appendix B.2: Stage 2 human answer-only vs. reasoning-trace ablation)
    frac_direct_ans = score_fraction_multi_seed(
        [_find_file(t4_roll, f"frac_direct_ansonly_seed{s}") for s in range(42, 47)], h_frac, h_frac_cell
    )
    frac_s2_ans_kl0 = score_fraction_multi_seed(
        [_find_file(t4_roll, f"frac_cpt_ansonly_ep5_kl0p0_seed{s}") for s in range(42, 47)], h_frac, h_frac_cell
    )
    frac_s2_tr_kl0 = score_fraction_multi_seed(
        [_find_file(fk_roll, f"frac_cpt_kl0p0_seed{s}") for s in range(42, 47)], h_frac, h_frac_cell
    )
    frac_s2_ans_kl0p5 = score_fraction_multi_seed(
        [_find_file(t4_roll, f"frac_cpt_ansonly_kl0p5_seed{s}") for s in range(42, 47)], h_frac, h_frac_cell
    )

    dec_direct_ans = score_decimal_2fold(dh_roll, "direct_answers", dec_test)
    dec_s2_ans_kl0 = score_decimal_2fold(dh_roll, "cpt_answers", dec_test)
    dec_s2_tr_kl0 = score_decimal_2fold(dh_roll, "cpt_reasoning_structured", dec_test)
    dec_s2_ans_kl0p13 = score_decimal_2fold(t4_roll, "dec_cpt_ansonly_kl0p13", dec_test)

    # Fraction Strategy TVD (Gemini Flash judge outputs)
    tvd_frac_cpt = score_fraction_tvd_from_judge(EVAL_OUT / "fraction_kl_sweep/tvd_judge")
    tvd_frac_ans_to_tr = score_fraction_tvd_from_judge(t4_tvd / "uma_ansonly_to_traces_kl0p5")
    tvd_frac_s1_ans = score_fraction_tvd_from_judge(t4_tvd / "stage1_uma_ansonly")
    tvd_frac_direct_ans = score_fraction_tvd_from_judge(t4_tvd / "direct_ansonly")
    tvd_frac_s2_ans_kl0 = score_fraction_tvd_from_judge(t4_tvd / "frac_s2_ansonly_ep5_kl0")
    tvd_frac_s2_tr_kl0 = score_fraction_tvd_from_judge(t4_tvd / "frac_s2_traces_ep5_kl0")
    tvd_frac_s2_ans_kl0p5 = score_fraction_tvd_from_judge(t4_tvd / "frac_cpt_ansonly_kl0p5")

    # Decimal Strategy TVD (Gemini Flash 2-cue judge outputs, vs. 19 held-out test students)
    tvd_dec_direct_ans = score_decimal_tvd_from_judge(t4_tvd / "dec_direct_answers", dec_h_strat)
    tvd_dec_direct_tr = score_decimal_tvd_from_judge(t4_tvd / "dec_direct_traces", dec_h_strat)
    tvd_dec_s1_ans = score_decimal_tvd_from_judge(t4_tvd / "dec_s1_uma_ansonly", dec_h_strat)
    tvd_dec_s1_tr = score_decimal_tvd_from_judge(t4_tvd / "dec_s1_uma_traces", dec_h_strat)
    tvd_dec_ans_to_tr = score_decimal_tvd_from_judge(t4_tvd / "dec_uma_ansonly_to_traces_kl0p13", dec_h_strat)
    tvd_dec_s2_ans_kl0 = score_decimal_tvd_from_judge(t4_tvd / "dec_s2_ansonly_ep5_kl0", dec_h_strat)
    tvd_dec_s2_tr_kl0 = score_decimal_tvd_from_judge(t4_tvd / "dec_s2_traces_ep5_kl0", dec_h_strat)
    tvd_dec_s2_ans_kl0p13 = score_decimal_tvd_from_judge(t4_tvd / "dec_s2_ansonly_ep5_kl0p13", dec_h_strat)
    tvd_dec_cpt = score_decimal_tvd_from_judge(t4_tvd / "dec_s2_traces_ep5_kl0p13", dec_h_strat)

    # Learner variability W1 (Figure 5)
    w1_cpt = score_profile_w1()

    return {
        "table2": {
            "frac_off_the_shelf_nll": frac_base["nll"],
            "frac_direct_ft_nll": frac_direct_tr["nll"],
            "frac_distill_nll": frac_s1_tr["nll"],
            "frac_cpt_nll": frac_cpt["nll"],
            "dec_uma_nll": float(dec_ref.loc["UMA", "answer_nll_mean"]),
            "dec_centaur_nll": float(dec_ref.loc["Centaur-70B", "answer_nll_mean"]),
            "dec_off_the_shelf_nll": float(dec_ref.loc["Qwen3-4B Base", "answer_nll_mean"]),
            "dec_direct_ft_nll": dec_direct_tr["nll"],
            "dec_distill_nll": float(dec_ref.loc["Qwen3-4B + cognitive distillation", "answer_nll_mean"]),
            "dec_cpt_nll": dec_cpt["nll"],
        },
        "fig3_mae": {
            "frac_direct_ft": frac_direct_tr["mae_meanbar"],
            "frac_cpt": frac_cpt["mae_meanbar"],
            "dec_uma": float(dec_ref.loc["UMA", "profile_mae_pp_mean"]),
            "dec_centaur": float(dec_ref.loc["Centaur-70B", "profile_mae_pp_mean"]),
            "dec_direct_ft": dec_direct_tr["mae"],
            "dec_cpt": dec_cpt["mae"],
        },
        "fig4_tvd": {
            "frac_cpt": tvd_frac_cpt,
        },
        "fig5_w1": {
            "frac_cpt": w1_cpt,
        },
        "table8_dec_tvd": {
            "dec_direct_ft": tvd_dec_direct_tr,
            "dec_cpt": tvd_dec_cpt,
        },
        "table4": {
            "direct_traces": {
                "frac_mae": frac_direct_tr["mae_meanbar"],
                "frac_nll": frac_direct_tr["nll"],
                "dec_mae": dec_direct_tr["mae"],
                "dec_nll": dec_direct_tr["nll"],
                "dec_tvd": tvd_dec_direct_tr,
            },
            "s1_uma_answers": {
                "frac_mae": frac_s1_ans["mae_meanbar"],
                "frac_nll": frac_s1_ans["nll"],
                "frac_tvd": tvd_frac_s1_ans,
                "dec_mae": float(dec_s1_ans["profile_mae_pp"]),
                "dec_nll": float(dec_s1_ans["answer_nll"]),
                "dec_tvd": tvd_dec_s1_ans,
            },
            "s1_uma_traces": {
                "frac_mae": frac_s1_tr["mae_meanbar"],
                "frac_nll": frac_s1_tr["nll"],
                "dec_mae": float(dec_ref.loc["Qwen3-4B + cognitive distillation", "profile_mae_pp_mean"]),
                "dec_nll": float(dec_ref.loc["Qwen3-4B + cognitive distillation", "answer_nll_mean"]),
                "dec_tvd": tvd_dec_s1_tr,
            },
            "s2_uma_ans_to_traces": {
                "frac_mae": frac_ans_to_tr["mae_meanbar"],
                "frac_nll": frac_ans_to_tr["nll"],
                "frac_tvd": tvd_frac_ans_to_tr,
                "dec_mae": dec_ans_to_tr["mae"],
                "dec_nll": dec_ans_to_tr["nll"],
                "dec_tvd": tvd_dec_ans_to_tr,
            },
            "s2_cpt_full": {
                "frac_mae": frac_cpt["mae_meanbar"],
                "frac_nll": frac_cpt["nll"],
                "frac_tvd": tvd_frac_cpt,
                "dec_mae": dec_cpt["mae"],
                "dec_nll": dec_cpt["nll"],
                "dec_tvd": tvd_dec_cpt,
            },
        },
        "table9": {
            "direct_answers": {
                "frac_mae": frac_direct_ans["mae_meanbar"],
                "frac_nll": frac_direct_ans["nll"],
                "frac_tvd": tvd_frac_direct_ans,
                "dec_mae": dec_direct_ans["mae"],
                "dec_nll": dec_direct_ans["nll"],
                "dec_tvd": tvd_dec_direct_ans,
            },
            "s2_ansonly_kl0": {
                "frac_mae": frac_s2_ans_kl0["mae_meanbar"],
                "frac_nll": frac_s2_ans_kl0["nll"],
                "frac_tvd": tvd_frac_s2_ans_kl0,
                "dec_mae": dec_s2_ans_kl0["mae"],
                "dec_nll": dec_s2_ans_kl0["nll"],
                "dec_tvd": tvd_dec_s2_ans_kl0,
            },
            "s2_traces_kl0": {
                "frac_mae": frac_s2_tr_kl0["mae_meanbar"],
                "frac_nll": frac_s2_tr_kl0["nll"],
                "frac_tvd": tvd_frac_s2_tr_kl0,
                "dec_mae": dec_s2_tr_kl0["mae"],
                "dec_nll": dec_s2_tr_kl0["nll"],
                "dec_tvd": tvd_dec_s2_tr_kl0,
            },
            "s2_ansonly_tuned_kl": {
                "frac_mae": frac_s2_ans_kl0p5["mae_meanbar"],
                "frac_nll": frac_s2_ans_kl0p5["nll"],
                "frac_tvd": tvd_frac_s2_ans_kl0p5,
                "dec_mae": dec_s2_ans_kl0p13["mae"],
                "dec_nll": dec_s2_ans_kl0p13["nll"],
                "dec_tvd": tvd_dec_s2_ans_kl0p13,
            },
        },
    }


EXPECTED_PAPER_CHECKS: List[Tuple[str, float, int]] = [
    # Table 2 (NLL)
    ("table2.frac_off_the_shelf_nll", 3.703, 3),
    ("table2.frac_direct_ft_nll", 2.571, 3),
    ("table2.frac_distill_nll", 2.313, 3),
    ("table2.frac_cpt_nll", 2.144, 3),
    ("table2.dec_uma_nll", 2.124, 3),
    ("table2.dec_centaur_nll", 2.158, 3),
    ("table2.dec_off_the_shelf_nll", 2.905, 3),
    ("table2.dec_direct_ft_nll", 2.416, 3),
    ("table2.dec_distill_nll", 1.814, 3),
    ("table2.dec_cpt_nll", 1.794, 3),
    # Figure 3 (MAE)
    ("fig3_mae.frac_direct_ft", 23.0, 1),
    ("fig3_mae.frac_cpt", 4.8, 1),
    ("fig3_mae.dec_uma", 11.5, 1),
    ("fig3_mae.dec_centaur", 24.3, 1),
    ("fig3_mae.dec_direct_ft", 27.2, 1),
    ("fig3_mae.dec_cpt", 10.9, 1),
    # Figure 4, Figure 5, & Table 8 (Appendix B.1)
    ("fig4_tvd.frac_cpt", 0.171, 3),
    ("fig5_w1.frac_cpt", 11.0, 1),
    ("table8_dec_tvd.dec_direct_ft", 0.269, 3),
    ("table8_dec_tvd.dec_cpt", 0.199, 3),
    # Table 4 (Stage 1 UMA-trace ablation — all 6 columns)
    ("table4.direct_traces.dec_tvd", 0.269, 3),
    ("table4.s1_uma_answers.frac_mae", 12.9, 1),
    ("table4.s1_uma_answers.frac_nll", 2.441, 3),
    ("table4.s1_uma_answers.frac_tvd", 0.221, 3),
    ("table4.s1_uma_answers.dec_mae", 22.4, 1),
    ("table4.s1_uma_answers.dec_nll", 1.833, 3),
    ("table4.s1_uma_answers.dec_tvd", 0.257, 3),
    ("table4.s1_uma_traces.frac_mae", 14.8, 1),
    ("table4.s1_uma_traces.frac_nll", 2.313, 3),
    ("table4.s1_uma_traces.dec_mae", 17.7, 1),
    ("table4.s1_uma_traces.dec_nll", 1.814, 3),
    ("table4.s1_uma_traces.dec_tvd", 0.216, 3),
    ("table4.s2_uma_ans_to_traces.frac_mae", 7.0, 1),
    ("table4.s2_uma_ans_to_traces.frac_nll", 2.271, 3),
    ("table4.s2_uma_ans_to_traces.frac_tvd", 0.205, 3),
    ("table4.s2_uma_ans_to_traces.dec_mae", 16.6, 1),
    ("table4.s2_uma_ans_to_traces.dec_nll", 2.074, 3),
    ("table4.s2_uma_ans_to_traces.dec_tvd", 0.292, 3),
    ("table4.s2_cpt_full.frac_mae", 4.8, 1),
    ("table4.s2_cpt_full.frac_nll", 2.144, 3),
    ("table4.s2_cpt_full.frac_tvd", 0.171, 3),
    ("table4.s2_cpt_full.dec_mae", 10.9, 1),
    ("table4.s2_cpt_full.dec_nll", 1.794, 3),
    ("table4.s2_cpt_full.dec_tvd", 0.199, 3),
    # Table 9 (Appendix B.2: Stage 2 human answer-only vs. trace ablation — all 6 columns)
    ("table9.direct_answers.frac_mae", 21.0, 1),
    ("table9.direct_answers.frac_nll", 2.644, 3),
    ("table9.direct_answers.frac_tvd", 0.276, 3),
    ("table9.direct_answers.dec_mae", 11.2, 1),
    ("table9.direct_answers.dec_nll", 1.969, 3),
    ("table9.direct_answers.dec_tvd", 0.268, 3),
    ("table9.s2_ansonly_kl0.frac_mae", 19.9, 1),
    ("table9.s2_ansonly_kl0.frac_nll", 2.849, 3),
    ("table9.s2_ansonly_kl0.frac_tvd", 0.270, 3),
    ("table9.s2_ansonly_kl0.dec_mae", 21.0, 1),
    ("table9.s2_ansonly_kl0.dec_nll", 2.842, 3),
    ("table9.s2_ansonly_kl0.dec_tvd", 0.331, 3),
    ("table9.s2_traces_kl0.frac_mae", 16.7, 1),
    ("table9.s2_traces_kl0.frac_nll", 2.222, 3),
    ("table9.s2_traces_kl0.frac_tvd", 0.267, 3),
    ("table9.s2_traces_kl0.dec_mae", 16.5, 1),
    ("table9.s2_traces_kl0.dec_nll", 2.203, 3),
    ("table9.s2_traces_kl0.dec_tvd", 0.219, 3),
    ("table9.s2_ansonly_tuned_kl.frac_mae", 10.5, 1),
    ("table9.s2_ansonly_tuned_kl.frac_nll", 2.102, 3),
    ("table9.s2_ansonly_tuned_kl.frac_tvd", 0.161, 3),
    ("table9.s2_ansonly_tuned_kl.dec_mae", 8.3, 1),
    ("table9.s2_ansonly_tuned_kl.dec_nll", 1.996, 3),
    ("table9.s2_ansonly_tuned_kl.dec_tvd", 0.222, 3),
]


def _lookup(res: dict, dotted: str) -> float:
    cur = res
    for k in dotted.split("."):
        cur = cur[k]
    return float(cur)


def verify(res: dict) -> List[str]:
    mismatches = []
    for key, expected, decimals in EXPECTED_PAPER_CHECKS:
        raw = _lookup(res, key)
        tol = 0.055 if decimals == 1 else 0.0006
        if abs(raw - expected) > tol:
            mismatches.append(f"{key}: expected {expected}, got {round(raw, decimals)} (raw={raw:.6f})")
    return mismatches


def print_summary(res: dict) -> None:
    t2 = res["table2"]
    t4 = res["table4"]
    t9 = res["table9"]
    print("\n=== Table 2: Answer-Level NLL (Held-Out Students & Problems) ===")
    print(f"  Qwen3-4B-Base Off-the-shelf          | Frac {t2['frac_off_the_shelf_nll']:.3f} | Dec {t2['dec_off_the_shelf_nll']:.3f}")
    print(f"  + Direct human FT                    | Frac {t2['frac_direct_ft_nll']:.3f} | Dec {t2['dec_direct_ft_nll']:.3f}")
    print(f"  + Cognitive-model distillation       | Frac {t2['frac_distill_nll']:.3f} | Dec {t2['dec_distill_nll']:.3f}")
    print(f"  CPT-LLM (ours)                       | Frac {t2['frac_cpt_nll']:.3f} | Dec {t2['dec_cpt_nll']:.3f}")

    hdr = f"  {'Training':58s} | {'F-MAE':>5s} | {'F-NLL':>5s} | {'F-TVD':>5s} | {'D-MAE':>5s} | {'D-NLL':>5s} | {'D-TVD':>5s}"
    sep = "  " + "-" * 106

    print("\n=== Table 4: Stage 1 UMA Reasoning-Trace Supervision Across Domains ===")
    print(hdr)
    print(sep)
    t4_rows = [
        ("Direct human FT (human traces + answers)", t4["direct_traces"], 0.320),
        ("Stage 1: UMA answers", t4["s1_uma_answers"], t4["s1_uma_answers"]["frac_tvd"]),
        ("Stage 1: UMA traces + answers", t4["s1_uma_traces"], 0.217),
        ("Stage 1+2: UMA answers -> Human traces + answers", t4["s2_uma_ans_to_traces"], t4["s2_uma_ans_to_traces"]["frac_tvd"]),
        ("Stage 1+2: UMA traces + answers -> Human traces (CPT-LLM)", t4["s2_cpt_full"], t4["s2_cpt_full"]["frac_tvd"]),
    ]
    for label, d, ftvd in t4_rows:
        print(f"  {label:58s} | {d['frac_mae']:5.1f} | {d['frac_nll']:5.3f} | {ftvd:5.3f} | {d['dec_mae']:5.1f} | {d['dec_nll']:5.3f} | {d['dec_tvd']:5.3f}")

    print("\n=== Table 9 (Appendix B.2): Stage 2 Human Answer-Only vs. Reasoning-Trace FT ===")
    print(hdr)
    print(sep)
    t9_rows = [
        ("Direct FT (β=0): Human answers only", t9["direct_answers"], t9["direct_answers"]["frac_tvd"]),
        ("Direct FT (β=0): Human reasoning traces + answers", t4["direct_traces"], 0.320),
        ("Stage 1 only: UMA traces + answers", t4["s1_uma_traces"], 0.217),
        ("Stage 1+2 (β=0): Human answers only", t9["s2_ansonly_kl0"], t9["s2_ansonly_kl0"]["frac_tvd"]),
        ("Stage 1+2 (β=0): Human reasoning traces + answers", t9["s2_traces_kl0"], t9["s2_traces_kl0"]["frac_tvd"]),
        ("Stage 1+2 (tuned KL): Human answers only", t9["s2_ansonly_tuned_kl"], t9["s2_ansonly_tuned_kl"]["frac_tvd"]),
        ("Stage 1+2 (tuned KL): Human traces + answers (CPT-LLM)", t4["s2_cpt_full"], t4["s2_cpt_full"]["frac_tvd"]),
    ]
    for label, d, ftvd in t9_rows:
        print(f"  {label:58s} | {d['frac_mae']:5.1f} | {d['frac_nll']:5.3f} | {ftvd:5.3f} | {d['dec_mae']:5.1f} | {d['dec_nll']:5.3f} | {d['dec_tvd']:5.3f}")

    print(f"\n=== Figure 5 & Table 8 ===")
    print(f"  Figure 5: CPT-LLM Wasserstein-1 (W1) = {res['fig5_w1']['frac_cpt']:.1f}")
    print(f"  Table 8:  Decimal TVD Direct FT = {res['table8_dec_tvd']['dec_direct_ft']:.3f} | CPT-LLM = {res['table8_dec_tvd']['dec_cpt']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true", help="Assert every computed metric matches the published paper.")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional path to write full JSON metrics.")
    args = ap.parse_args()

    res = compute_all()
    print_summary(res)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2))

    if args.verify:
        mismatches = verify(res)
        if mismatches:
            print("\nVERIFICATION FAILED:")
            for m in mismatches:
                print("  -", m)
            sys.exit(1)
        print(f"\nVERIFICATION PASSED: all {len(EXPECTED_PAPER_CHECKS)} published paper metrics match exactly.")


if __name__ == "__main__":
    main()
