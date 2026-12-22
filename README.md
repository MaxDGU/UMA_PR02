# CPT-LLM: Modeling Student Arithmetic Reasoning by Distilling Cognitive Priors into Language Models

Official code, evaluation rollouts, trace-verbalization templates, and reproduction scripts for:

> **Modeling Student Arithmetic Reasoning by Distilling Cognitive Priors into Language Models**  
> Max Gupta\*, Changho Shin\*, Brenden Lake, Tammy Kwan  
> (\*Equal contribution, listed alphabetically)

**CPT-LLM** (*Cognitive Prior-Tuned LLM*) is a two-stage framework for training language models to simulate authentic student arithmetic reasoning, systematic misconceptions, and individual learner variability:

1. **Stage 1 — Cognitive-Model Distillation:** Simulate diverse learners with UMA (*Unified Model of Arithmetic*; Braithwaite & Siegler, 2024), deterministically translate symbolic rule traces into natural-language scratch work, and distill them into `Qwen3-4B-Base` with LoRA.
2. **Stage 2 — KL-Regularized Human Fine-Tuning:** Adapt the distilled checkpoint on scarce authentic student think-alouds and answers with token-level KL regularization toward the frozen Stage 1 checkpoint ($\beta = 0.5$ on fractions; $\beta = 0.13$ on decimals).

---

## Pretrained Checkpoints (Hugging Face)

All final LoRA adapters (plus earlier $\beta=0$, Instruct-2507, and scaling checkpoints) are hosted publicly at:

**[https://huggingface.co/MaxDGUPTA/uma-cognitive-llm-checkpoints](https://huggingface.co/MaxDGUPTA/uma-cognitive-llm-checkpoints)**

- **Fractions (Stage 2 KL $\beta=0.50$, 5 seeds `42–46`):** `fractions/distill_kl0p5_humanft/seed_{42..46}`
- **Decimals (Structured CoT, Stage 2 KL $\beta=0.13$, 2 held-out folds × 5 seeds):** `decimals/structured_cot_kl0p13_fold{0,1}/seed_{42..46}`
- **Stage 1 UMA Distillation Adapters:** `fractions/distill_lora` and `decimals/distill_lora`

### Quick Inference Example

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen3-4B-Base"
adapter_repo = "MaxDGUPTA/uma-cognitive-llm-checkpoints"

tokenizer = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, adapter_repo, subfolder="fractions/distill_kl0p5_humanft/seed_42")
model.eval()

prompt = "Solve this fraction problem: 3/5+1/4=?\n"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=160, do_sample=True, temperature=1.0, top_p=0.95)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

---

## Quick Verification (Reproduce All Paper Numbers in ~5 Seconds)

All final compressed rollouts, strategy-judge classifications, and 1,000-profile grid outputs are included in this repository. To recompute and verify **all 68 published paper metrics** (Table 2, Figure 3, Figure 4, Figure 5 $\mathcal{W}_1$, Table 4 [all 6 columns], Table 8 decimal TVD, and Appendix B.2 Table 9 [all 7 rows × 6 metrics]) without a GPU:

```bash
pip install -r requirements.txt
python scripts/reproduce_paper.py --verify
```

To regenerate the paper PDF figures (`Figures 3, 4, 5, 10`) into `writing/reproduced_paper/figures/`:

```bash
python writing/figure_scripts/rebuild_paper_figures_pathB.py
```

To run the full unit & paper-reproduction test suite:

```bash
pytest -v tests/
```

---

## Reproducing the Two-Stage Training Pipeline

### Stage 0: UMA Simulation & Trace Verbalization
- Upstream UMA symbolic cognitive model (`1. Model/`, `2. Analysis/`): Braithwaite & Siegler (2024).
- Simulate UMA learner profiles: `results/UMA_replication/generate_traces.py`.
- Deterministically translate symbolic traces into natural language: `results/transformer_replication/translate_uma_traces_to_nlp.py` (with contract tests in `results/transformer_replication/test_translator_contract.py`).

### Stage 1: Cognitive-Model Distillation
```bash
python results/transformer_replication/train_transformer_hf.py \
  --model_name Qwen/Qwen3-4B-Base \
  --data_csv data/distillation/uma_fraction_distillation_25 \
  --output_dir runs/frac_stage1_distill \
  --epochs 1 --lr 5e-4 --use_lora --lora_r 16 --lora_alpha 32
```
See `results/transformer_replication/QWEN3_DISTILL_RUNBOOK.md` and `slurm_train_qwen3_distill_1epoch.sbatch` for full SLURM configurations.

### Stage 2: KL-Regularized Human Fine-Tuning
```bash
python human_ft/finetune_humandata.py \
  --init_strategy checkpoint \
  --model_path runs/frac_stage1_distill/best \
  --base_model_name Qwen/Qwen3-4B-Base \
  --train_csv data/human_ft/data_train_nlp.csv \
  --val_csv data/human_ft/data_val_nlp.csv \
  --epochs 5 --batch_size 2 --grad_accum_steps 8 --lr 1e-4 \
  --kl_beta 0.5 --best_by val_nll \
  --output_dir runs/frac_cpt_kl0p5_seed42
```
- **Fractions ($\beta = 0.5$):** sweep scripts in `eval/outputs/fraction_kl_sweep/task_frac_kl.sbatch`.
- **Decimals (2-fold held-out problems × held-out students, structured CoT, $\beta = 0.13$):**
  - Transcript preprocessing & digit-normalized step-by-step formatting: `eval/outputs/decimal_reasoning/build_data.py` and `eval/outputs/decimal_reasoning/structured_rewrite/`.
  - Held-out fold construction & KL training: `eval/outputs/decimal_reasoning/heldout_problems/build_folds.py` and `task_kl_mid.sbatch`.
- **Table 4 trace-supervision ablations (both domains):** `eval/outputs/table4_trace_supervision/scripts/`.

*(Note: `.sbatch` files record the original Princeton Della SLURM launch configurations; adjust cluster paths/partitions before submitting elsewhere. The `*_workflow*.py` files use top-level `await` for the Antigravity `run_workflow` runner rather than plain `python3`.)*

---

## Repository Structure

| Path | Contents |
| :--- | :--- |
| `scripts/reproduce_paper.py` | End-to-end verification of all main-paper & Appendix B.1/B.2 numbers (Tables 2, 4, 8, 9; Figures 3–5) |
| `1. Model/`, `2. Analysis/` | Upstream UMA cognitive model & analysis code (Braithwaite & Siegler, 2024) |
| `results/UMA_replication/` | UMA learner-grid trace generation and verification reference |
| `results/transformer_replication/` | Stage 1 distillation trainer, symbolic-to-NL trace verbalizer, and Qwen3 runbooks |
| `human_ft/` | Stage 2 KL-regularized human fine-tuning package (`finetune_humandata.py`) |
| `data/` | Human fine-tuning splits (`data/human_ft/`), SP2013 human data, and Stage 1 distillation parquets |
| `eval/` | Unified fraction/decimal rollout scorers, strategy-alignment judges, and all compressed paper outputs (`eval/outputs/FIGURE_DATA_MAP.md`) |
| `writing/figure_scripts/` | Publication figure scripts (`rebuild_paper_figures_pathB.py`) |
| `tests/` | Unit tests for scoring, KL fine-tuning, pipeline contracts, and paper metric verification |

---

## Acknowledgments & Upstream Attribution

The symbolic cognitive model in `1. Model/` and `2. Analysis/` is adapted from Braithwaite & Siegler's **Unified Model of Arithmetic (UMA)** (`https://github.com/baixiwei/UMA_PR02`). We thank David Braithwaite and Robert Siegler for sharing UMA and the fraction/decimal behavioral datasets.

## Citation

```bibtex
@article{gupta2026cptllm,
  title   = {Modeling Student Arithmetic Reasoning by Distilling Cognitive Priors into Language Models},
  author  = {Gupta, Max and Shin, Changho and Lake, Brenden and Kwan, Tammy},
  year    = {2026}
}
```
