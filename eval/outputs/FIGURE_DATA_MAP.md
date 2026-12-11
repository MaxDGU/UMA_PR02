# Paper figure/table → raw data map (arXiv / EMNLP submission)

Plotting scripts for every figure live in `writing/figure_scripts/` (paths inside
them point at della; swap the input paths for the copies in this directory).

## Final Paper Results (KL-Regularized Stage 2, Held-Out Problems & Students)
The final arXiv/paper Figures 3, 4, 5, 10 and Table 2 use 5-epoch KL-regularized
Stage 2 human fine-tuning (`best` by val NLL) on held-out problems and held-out
students in both domains, rebuilt by `writing/figure_scripts/rebuild_paper_figures_pathB.py`:
- **Fractions ($\beta=0.50$, 5 seeds `42–46`):** `fraction_kl_sweep/rollouts/frac_cpt_kl0p5_seed42..46.csv.gz`
  and full 1-ep / 5-ep sweep summaries in `fraction_kl_sweep/results/{summary,per_seed}.csv`
  (MAE 4.8 mean-bar / 5.42 ± 0.46 per-seed; NLL 2.144).
  - **Figure 4 (Strategy TVD = 0.171):** 2-shot Gemini Flash classifications in
    `fraction_kl_sweep/tvd_judge/out_flash/chunk_00..15.json` (`tvd_workflow_flash.py`).
  - **Figures 5 & 10 (1,000-profile grid, $\mathcal{W}_1 = 11.0$, $r = 0.87$):**
    `fraction_kl_sweep/grid_1000_kl0p5/grid_stage2_r0000..0059.csv.gz` (`eval_grid_1000.py`).
- **Decimals (structured CoT + $\beta=0.13$, 2-fold held-out problems × 5 seeds `42–46`):**
  `decimal_reasoning/heldout_problems/rollouts/{cpt_reasoning_structured_kl0p13,direct_reasoning_structured}_fold{0,1}_seed42..46.csv.gz`
  and pooled/fold summaries in `decimal_reasoning/heldout_problems/results/`
  (pooled across all 12 unseen problems on the 19 held-out students: MAE 10.9, NLL 1.794).
  Transcript normalization & verification scripts: `decimal_reasoning/structured_rewrite/`.

---

Every figure and table in the paper repo (ch-shin/emnlp202026-humanlike-math-reasoning)
maps to per-sample inference outputs in this directory. All rollouts: T=1.0,
top_p=0.95 unless noted. "Fixed parser" = mixed-number-aware final-answer parser
(see `seed_variance/seed_stats.py` for the scoring functions used in the final pass).

## Table 1 (MAE/NLL, both base models) + accuracy bar chart
- Base 4B, all 4 stages: `fraction_4b/` and `decimal_4b/` (256 samples/problem).
  `*_v1.csv` = original parser backups; the non-suffixed files are re-scored.
- Instruct 4B (canonical lr=5e-5 ep3 checkpoint): `fraction_4bi/`, `decimal_4bi/`.
- Human refs: SP2013 `…/fractions/data/siegler_fraction_human.csv`; BSS2021 per-cell
  from the bss2021_eval under the 4b humanFT run (see paper repo tables/).
- UMA refs: `uma_reference/verification_full_results.csv.gz` (996 trained learners ×
  16 SP2013 problems, the same panel used for distillation) and
  `uma_reference/uma_bss2021_summary.csv` (decimals).

## Figures 3–4 (per-cell fractions/decimals) and appendix Base-vs-Instruct per-cell
Same rollouts as Table 1 (`fraction_4b`, `decimal_4b`, `fraction_4bi`, `decimal_4bi`)
plus the same human/UMA references.

## Seed-variance error bars (all fine-tuning figures)
`seed_variance/`: 4 configs (base/inst × frac/dec) × seeds 43–46, 100 samples/problem,
canonical checkpoint per config (best-by-val-NLL; epoch_3 for inst_frac). Seed 42 =
the canonical Table-1 rollouts above. `seed_cell_acc.csv` = per-cell accuracy for all
5 seeds with the fixed parsers; `seed_humanft.sbatch` + `eval_seed_ckpt.py` reproduce.

## Persona tables — NAEP revision (Tables 8/9 of the current draft)
The persona set was unified to 9 NAEP achievement-level x grade prompts
(Basic/Proficient/Advanced x 6th/7th/8th) plus the domain error-procedure
prompts. New rollouts, same protocols as below:
- Frontier: `persona_sweep/{fraction,decimal}/<model>_naep_*.csv.gz`
  (100 samples/problem).
- Off-shelf Qwen + fine-tuned checkpoints: `persona_offshelf_naep/`
  (60 samples/problem; `decimal_persona_rollouts_*` files include the kept
  Table-9 control personas re-run under this runner for protocol uniformity).
- 12-persona merged files behind the persona-vs-UMA figure:
  `persona_offshelf_naep12/`.
Decimal val/test participant split: reconstructed per plan_and_logs/
rerun_decimals.md (sklearn stratified, seed 42) and verified to reproduce the
published summary MAEs exactly.

## Table 3 (15-persona sweep, frontier + off-shelf Qwen) — superseded by the NAEP revision above
- Frontier (Claude Sonnet 4.6, Gemini 3 Flash, GPT-5.5-low), 100 samples/problem:
  `persona_sweep/fraction/*_wide_*.csv.gz` (15 personas) and the original 10-persona
  files (`*_paper_baseline` … `*_cohort_anchored`); decimals under
  `persona_sweep/decimal/`. Runner: `persona_sweep/persona_sweep_runner.py`.
- Off-shelf Qwen3-4B-Base / Instruct-2507, 60 samples/problem:
  `persona_offshelf/*.csv.gz` (`*_tail` = last 2 base personas after a walltime kill).
  Runner: `persona_offshelf/offshelf_wide_persona.py`.

## ICL table (k ∈ {0,2,5,10})
`fewshot_icl/{fraction,decimal}/<model>_k<k>.csv.gz`, 100 samples/problem;
`summary.csv` has per-(model,k,domain) accuracy and MAE. k=0 uses identical prompt
scaffolding with no examples. Note: decimal k=0 files were re-scored after a
float-vs-string comparison bug in the runner (fixed in `run_fewshot_icl.py`).

## Figure 1 (raw off-the-shelf accuracy)
Frontier fraction rollouts: `fraction/` (paper persona, 100 samples/problem);
frontier decimals: `persona_sweep/decimal/*_paper_baseline.csv.gz`. Off-shelf
Qwen3-4B-Base: `fraction_4b/qwen3_4b_base.csv`, `decimal_4b/…`. Off-shelf
Instruct-2507 with its native chat template: `offshelf_chat/`.
Script: `writing/figure_scripts/plot_offshelf_accuracy.py`.

## MAE-bars figure (magh_baselines) + TVD figure
MAE bars: same frontier/Centaur/ours rollouts as above
(`writing/figure_scripts/plot_magh_baselines.py`). TVD: strategy-labeled
predictions per model/domain in `strategy_tvd/<domain>_<model>_predictions.csv.gz`
(`plot_tvd_baselines.py`). The Figure-3-consistent fraction comparison adds
`strategy_tvd/fraction_direct_human_ft_predictions.csv.gz`; its sampling and
Gemini classification configuration are recorded in
`strategy_tvd/fraction_direct_human_ft_classification.json`. The combined
fraction/decimal TVD table also uses
`strategy_tvd/decimal_direct_human_ft_predictions.csv.gz`; its all-row
Gemini Batch configuration is recorded in
`strategy_tvd/decimal_direct_human_ft_classification.json`.

## NLL-vs-temperature figure + Table 1 NLL column
`nll_temperature/`: `nll_tsweep_results.csv` (Base 4B), `nll_tsweep_instruct_results.csv`
(Instruct, T=1.0 row spliced from the lr=5e-5 ep3 checkpoint re-run),
`nll_tsweep_dh_newckpt.csv` (that re-run's raw sweep).

## Profile-controllability figures (UMA-prefix conditioning)
`profile_controllability/`: `base_4b_per_profile_with_uma.csv` and
`instruct_lr5e5ep3_rollouts_per_profile.csv` (per-profile accuracy under the
996-profile grid, both final checkpoints); `profile_spread_distill_full1000_per_sample.csv.gz`
(distill-checkpoint per-sample run behind the main-text profile grid).

## Persona-vs-UMA-prefix curve (Fig 12)
`persona_finetuned/`: 15-persona rollouts on the fine-tuned checkpoints —
`finetuned_wide_persona_fractions.csv.gz` (both Base and Instruct) and
`wide_persona_rollouts_instruct_4bi.csv.gz` + summaries (the lr=5e-5 ep3 re-run
used in the current figure). Script: `plot_persona_vs_uma_curve.py`.

## Appendix training-dynamics + temperature-sensitivity figures
Trajectory rollouts (all 4 scales): `results/finetuning/trajectory_at_T10/rollouts/`
(already tracked). Temperature-sweep rollouts/summaries: `temperature_sweep/`.
Scripts: `plot_trajectory_at_T10_magh.py`, `plot_frombase_trajectory_at_T10_magh.py`,
`plot_humanft_temperature_curve.py`, `plot_distill_temperature_curve.py`.

## Checkpoints
Base-4B checkpoints (both domains, incl. the final KL-regularized Stage 2
adapters, per-epoch fine-tuning trajectories, and decimal CV fold models) are on
HuggingFace:
**https://huggingface.co/MaxDGUPTA/uma-cognitive-llm-checkpoints** (public; its
README has the full layout and a `PeftModel` loading snippet):
- **Final paper Fractions (5-ep, $\beta=0.50$, 5 seeds):** `fractions/distill_kl0p5_humanft/seed_42..46`
- **Final paper Decimals (structured CoT, $\beta=0.13$, 2 folds × 5 seeds):**
  `decimals/structured_cot_kl0p13_fold0/seed_42..46` and `decimals/structured_cot_kl0p13_fold1/seed_42..46`
- Earlier unregularized ($\beta=0$), Instruct-2507 (`*/instruct_*`), and panel/model-scaling checkpoints are preserved in the same repo.

della originals under `/scratch/gpfs/GRIFFITHS/mg7411/llm_student/UMA_PR02_feat_humanft/results/transformer_replication/`:
- Base 4B distill (fractions): `qwen3_4b_panel25_default_base_e1_ailab_20260502_171918_4Bretry_lora/best`
- Base 4B distill+humanFT (fractions): `qwen_humanft_from_distill_4b_ep1_20260503_124020/best`
- Base 4B decimals: distill `qwen3_4b_decimal_bssmix_no3dpmul_repaired_v1_base_e1_20260518_134624_lora/best`,
  +humanFT `qwen3_4b_humanft_bss2021_from_distill_20260520_143350/best`
- Instruct 4B fractions: distill `qwen3_4bi_panel25_default_base_e1_20260624_233913_lora/best`,
  +humanFT (lr 5e-5) `qwen_humanft_from_distill_4bi_lr5e-5_20260709_135108/epoch_3`
- Instruct 4B decimals: distill `qwen3_4bi_decimal_bssmix_no3dpmul_repaired_v1_base_e1_20260624_233751_lora/best`,
  +humanFT `qwen3_4bi_humanft_bss2021_from_distill_20260624_233911/best`
- Seed-variance runs (seeds 43–46): `/scratch/gpfs/GRIFFITHS/mg7411/.claude/jobs/73c8dadc/tmp/seed_variance/runs/`
All are LoRA adapters (~150 MB each) with `train_args.json` inside.

## Panel scaling: 25-learner panel vs 1,000 learners (fractions)
`panel_scaling/` — controlled re-run of the fraction distill + human-FT pipeline on the paper's 25 learners vs all
1,000 learners, at matched corpus size (B1000) and at matched problems per learner (full-data arm C, 20.7M rows), plus
random 25-learner panels, KL-anchored human-FT (primary metric, `kl_primary/`), and 10/30-epoch human-FT (`longhft/`,
`longhft30/`). Figures: `fig/`, `fig_matched/` (`matched_25v1000_*`, `*_KL`). See `panel_scaling/README.md`.
Scoring parser: `panel_scaling/scripts/rescore_frac_dir.py`; spaced-prompt eval: `panel_scaling/c1000/eval_spaced.py`.
