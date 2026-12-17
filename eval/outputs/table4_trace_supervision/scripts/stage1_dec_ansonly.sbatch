#!/usr/bin/env bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:30:00
#SBATCH --job-name=dec_s1_ao
#SBATCH --output=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/decimal_answer_only/logs/%x_%j.out
#SBATCH --error=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/decimal_answer_only/logs/%x_%j.err
set -euo pipefail

ROOT=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/decimal_answer_only
DE=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/decimal_reasoning
U=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/UMA_PR02_feat_humanft
PY=/home/mg7411/.conda/envs/gpt-analysis/bin/python
OUT=$ROOT/runs/qwen3_4b_decimal_ansonly_base_e1_lora
mkdir -p "$ROOT/logs" "$ROOT/rollouts" "$OUT"

export HF_HOME=/scratch/gpfs/GRIFFITHS/mg7411/.cache/huggingface
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

echo "=== Stage 1 Decimal Answer-Only Distillation $(date -Iseconds) node=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [[ ! -f "$OUT/best/adapter_model.safetensors" ]]; then
  $PY $U/results/transformer_replication/train_transformer_hf.py \
    --model_name Qwen/Qwen3-4B-Base \
    --data_csv "$ROOT/data" \
    --output_dir "$OUT" \
    --prompt_col instruction_nl \
    --response_col response_nl \
    --epochs 1 \
    --batch_size 64 \
    --eval_batch_size 64 \
    --grad_accum_steps 2 \
    --lr 5e-4 \
    --min_lr 1e-6 \
    --lr_scheduler_type linear \
    --weight_decay 0.01 \
    --warmup_ratio 0.03 \
    --max_grad_norm 1.0 \
    --max_length 128 \
    --val_frac 0.01 \
    --test_frac 0.01 \
    --split_by_problem \
    --problem_col prob \
    --prompt_problem_kind decimal \
    --no-drop_train_eval_problem_overlap \
    --no-move_sp2013_rows_to_val \
    --no-strict_sp2013_only_validation_layout \
    --num_workers 4 \
    --seed 42 \
    --log_every 100 \
    --save_best_only \
    --no-save_eval_checkpoints \
    --save_best_checkpoint \
    --save_final_checkpoint \
    --no-verify_saved_checkpoint_load \
    --tf32 \
    --amp_dtype bf16 \
    --model_load_dtype bf16 \
    --attn_implementation sdpa \
    --preview_samples 0 \
    --no-eval_sp2013 \
    --evals_per_epoch 1 \
    --loss_evals_per_epoch 1 \
    --best_by id_val_acc \
    --eval_id_final_answer \
    --id_eval_split val \
    --id_eval_size 2000 \
    --id_eval_max_new_tokens 32 \
    --id_eval_every 1 \
    --id_eval_seed 123 \
    --id_eval_batch_size 32 \
    --resume_from auto \
    --save_last_every_updates 4000 \
    --use_lora \
    --lora_r 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --lora_target_modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
    --id_eval_target response \
    --id_eval_report_true_target \
    --local_files_only \
    --check_format_consistency \
    --train_prompt_student_mode always
fi

echo "=== Evaluating Stage 1 Decimal Answer-Only on all 12 BSS2021 problems $(date -Iseconds) ==="
$PY $DE/eval_rollouts.py \
  --ckpt "$OUT/best" \
  --out "$ROOT/rollouts/stage1_uma_ansonly.csv" \
  --model_key stage1_uma_ansonly \
  --training_seed 42 \
  --n 120 \
  --max_new_tokens 64

echo "=== Scoring Stage 1 Decimal Answer-Only ==="
$PY -c "
import json, sys, pandas as pd
sys.path.insert(0, '$DE')
from score import score, load_test
roll = pd.read_csv('$ROOT/rollouts/stage1_uma_ansonly.csv')
res = score(roll, load_test())
res = {k: float(v) for k, v in res.items()}
print(json.dumps(res, indent=2))
open('$ROOT/rollouts/stage1_uma_ansonly_metrics.json', 'w').write(json.dumps(res, indent=2) + '\n')
"

echo "=== Stage 1 Done $(date -Iseconds) ==="
