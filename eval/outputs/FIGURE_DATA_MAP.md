# Paper Figure & Table Data Map

Every main-text and appendix figure/table in the CPT-LLM paper maps to compressed per-sample inference rollouts and summary tables in `eval/outputs/`. All rollouts use $T = 1.0$, $\text{top-}p = 0.95$ unless noted.

Run `python scripts/reproduce_paper.py --verify` from the repository root to recompute and assert exact agreement with every published main-paper number directly from these files.

---

## Main Paper Results (KL-Regularized Stage 2, Held-Out Problems & Students)

Rebuilt by `writing/figure_scripts/rebuild_paper_figures_pathB.py` and verified by `scripts/reproduce_paper.py --verify`:

### Figure 3 (Error-Profile MAE) & Table 2 (Answer-Level NLL)
- **Fractions ($\beta = 0.50$, 5 seeds `42–46`):**
  - `fraction_kl_sweep/rollouts/frac_cpt_kl0p5_seed42..46.csv.gz` (mean-bar MAE `4.8`, per-seed `5.42 ± 0.46`, NLL `2.144`).
  - Full 1-epoch & 5-epoch KL sweep summaries: `fraction_kl_sweep/results/{summary,per_seed}.csv` (`fraction_kl_sweep/score_frac_kl.py`).
  - Baselines (Off-the-shelf, Direct human FT, Stage 1 UMA distillation): `fraction_4b/` (`qwen3_4b_base.csv`, `qwen3_4b_humanft_v1.csv`, `qwen3_4b_distill.csv`).
  - Human reference: `eval/data/siegler_fraction_human.csv` (1,920 responses, 120 students, 16 unseen problems).
  - UMA reference: `uma_reference/verification_full_results.csv.gz`.
- **Decimals (structured CoT + $\beta = 0.13$, 2-fold held-out problems × 5 seeds `42–46`):**
  - `decimal_reasoning/heldout_problems/rollouts/cpt_reasoning_structured_kl0p13_fold{0,1}_seed42..46.csv.gz` (MAE `10.9`, NLL `1.794`).
  - `decimal_reasoning/heldout_problems/rollouts/direct_reasoning_structured_fold{0,1}_seed42..46.csv.gz` (MAE `27.2`, NLL `2.416`).
  - Pooled & per-fold summaries: `decimal_reasoning/heldout_problems/results/` (`aggregate_heldout.py`, `decimal_reasoning/score.py`).
  - Held-out test reference: `decimal_reasoning/data/test_humans.csv` (19 held-out students × 12 problems = 228 responses) and `decimal_reasoning/heldout_problems/data/fold{0,1}_test_humans.csv`.
  - Transcript normalization & automated fidelity checks: `decimal_reasoning/build_data.py`, `decimal_reasoning/structured_rewrite/`.
  - Stage 1 distillation, Off-the-shelf, UMA, Centaur-70B, and persona baselines: `rerun_decimals_07282026/evaluation/summary.csv`.

### Figure 4 (Fraction Strategy-Distribution Alignment, TVD)
- **CPT-LLM ($\beta = 0.50$, TVD = `0.171`):** 2-shot Gemini Flash judge classifications on 1,600 traces (`16 problems × 100 samples`):
  `fraction_kl_sweep/tvd_judge/{chunks,out_flash}/chunk_00..15.json` (`fraction_kl_sweep/tvd_workflow_flash.py`).
- Baselines (UMA `0.164`, Centaur-70B `0.300`, Direct human FT `0.320`): `strategy_tvd/`.

### Figure 5 & Figure 10 (1,000-Profile Learner Variability & Stage Inheritance)
- **1,000-profile grid (`60 repeats × 16 problems`, $\mathcal{W}_1 = 11.0$, Stage 1 $\rightarrow$ Stage 2 parameter-effect $r = 0.87$):**
  `fraction_kl_sweep/grid_1000_kl0p5/grid_stage2_r0000..0059.csv.gz` (`fraction_kl_sweep/eval_grid_1000.py`, `analyze_pathB.py`).
- Stage 1 reference grid: `profile_controllability/profile_spread_distill_full1000_per_sample.csv.gz`.

### Table 4 (Stage 1 UMA Reasoning-Trace Supervision — 5 Rows × 6 Metrics) & Table 9 (Appendix B.2 Stage 2 Human Answer-Only Ablation — 7 Rows × 6 Metrics)
All rollouts, training scripts, and Gemini Flash strategy-judge outputs live in **`table4_trace_supervision/`** (plus `fraction_kl_sweep/rollouts/` and `decimal_reasoning/heldout_problems/rollouts/`):
- **Table 4 (Stage 1 UMA answers vs. UMA traces + answers, tuned KL):**
  - Direct human FT (human traces + answers): `23.0 / 2.571 / 0.320` (frac), `27.2 / 2.416 / 0.269` (dec; TVD `table4_trace_supervision/tvd_judge/dec_direct_traces/`).
  - Stage 1 UMA answers: `12.9 / 2.441 / 0.221` (frac; TVD `stage1_uma_ansonly/`), `22.4 / 1.833 / 0.257` (dec; TVD `dec_s1_uma_ansonly/`).
  - Stage 1 UMA traces + answers: `14.8 / 2.313 / 0.217` (frac), `17.7 / 1.814 / 0.216` (dec; TVD `dec_s1_uma_traces/`).
  - Stage 1+2 UMA answers $\rightarrow$ Human traces + answers: `7.0 / 2.271 / 0.205` (frac; TVD `uma_ansonly_to_traces_kl0p5/`), `16.6 / 2.074 / 0.292` (dec; TVD `dec_uma_ansonly_to_traces_kl0p13/`).
  - Stage 1+2 UMA traces + answers $\rightarrow$ Human traces + answers (CPT-LLM): `4.8 / 2.144 / 0.171` (frac), `10.9 / 1.794 / 0.199` (dec; TVD `dec_s2_traces_ep5_kl0p13/`).
- **Table 9 (Appendix B.2: Stage 2 human answers only vs. human traces + answers, $\beta=0$ and tuned KL):**
  - Direct human FT (human answers only): `frac_direct_ansonly_seed42..46.csv.gz` (`21.0 / 2.644`, TVD `direct_ansonly/` = `0.276`); decimals `direct_answers_fold{0,1}_seed42..46.csv.gz` (`11.2 / 1.969`, TVD `dec_direct_answers/` = `0.268`).
  - Stage 1+2 ($\beta=0$, 5-ep): `frac_cpt_ansonly_ep5_kl0p0_seed42..46.csv.gz` (`19.9 / 2.849 / 0.270`) vs. `frac_cpt_kl0p0_seed42..46.csv.gz` (`16.7 / 2.222 / 0.267`); decimals `cpt_answers` (`21.0 / 2.842 / 0.331`) vs. `cpt_reasoning_structured` (`16.5 / 2.203 / 0.219`).
  - Stage 1+2 (tuned KL, 5-ep): `frac_cpt_ansonly_kl0p5_seed42..46.csv.gz` (`10.5 / 2.102`, TVD `frac_cpt_ansonly_kl0p5/` = `0.161`) vs. CPT-LLM (`4.8 / 2.144 / 0.171`); decimals `dec_cpt_ansonly_kl0p13_fold{0,1}_seed42..46.csv.gz` (`8.3 / 1.996`, TVD `dec_s2_ansonly_ep5_kl0p13/` = `0.222`) vs. CPT-LLM (`10.9 / 1.794 / 0.199`).

---

## Appendix Ablations & Supporting Data

- **Figure 1 (Off-the-shelf accuracy):** `fraction/`, `persona_sweep/decimal/*_paper_baseline.csv.gz`, `offshelf_chat/`, `fraction_4b/qwen3_4b_base.csv`.
- **Appendix B.1 (Decimal Strategy TVD, Table 8):** Held-out CoT + KL CPT-LLM (`0.199`) vs. Direct human FT (`0.269`) in `table4_trace_supervision/tvd_judge/{dec_s2_traces_ep5_kl0p13,dec_direct_traces}/`; earlier participant-held-out reference predictions in `strategy_tvd/decimal_*_predictions.csv.gz`.
- **Appendix B.2 (Model Scale Training Dynamics):** `results/finetuning/trajectory_at_T10/rollouts/`.
- **Appendix B.3 (UMA Learner Subsampling, 25 vs. 1,000 profiles):** `panel_scaling/` (see `panel_scaling/README.md`).
- **Appendix B.5 (Temperature Sensitivity):** `temperature_sweep/`, `nll_temperature/`.
- **Appendix B.6 (Base vs. Instruct Initialization, $\beta=0$):** `fraction_4bi/`, `decimal_4bi/`, `seed_variance/`.
- **Appendix B.8 (NAEP Persona Sweeps, Tables 13–14):** `persona_sweep/`, `persona_offshelf_naep/`, `persona_offshelf_naep12/`, `persona_finetuned/`.
- **Appendix B.9 (Few-Shot ICL, Table 15):** `fewshot_icl/{fraction,decimal}/<model>_k<k>.csv.gz` and `fewshot_icl/summary.csv`.
- **Appendix B.10 (LLM-Judge Human-Likeness, Figure 11):** `eval/results/humanlike_preference/` (compressed `.jsonl.gz` logs).

---

## Checkpoints

All checkpoints are public at **https://huggingface.co/MaxDGUPTA/uma-cognitive-llm-checkpoints**:
- `fractions/distill_kl0p5_humanft/seed_{42..46}`
- `decimals/structured_cot_kl0p13_fold{0,1}/seed_{42..46}`
- `fractions/distill_lora`, `decimals/distill_lora`, plus earlier $\beta=0$, Instruct-2507, and scaling runs.
