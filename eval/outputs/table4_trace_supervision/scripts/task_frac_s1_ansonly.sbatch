#!/usr/bin/env bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --job-name=frac_s1_ao
#SBATCH --output=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/table4_complete/logs/%x_%j.out
#SBATCH --error=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/table4_complete/logs/%x_%j.err
set -euo pipefail

ROOT=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/table4_complete
U=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/UMA_PR02_feat_humanft
SV=/scratch/gpfs/GRIFFITHS/mg7411/.claude/jobs/73c8dadc/tmp/seed_variance
PY=/home/mg7411/.conda/envs/gpt-analysis/bin/python
OUT=$ROOT/runs/qwen3_4b_frac_panel25_ansonly_base_e1_lora
mkdir -p "$ROOT/logs" "$ROOT/rollouts" "$OUT"

export HF_HOME=/scratch/gpfs/GRIFFITHS/mg7411/.cache/huggingface
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

echo "=== Stage 1 Fraction Answer-Only Distillation $(date -Iseconds) node=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [[ ! -f "$OUT/best/adapter_model.safetensors" ]]; then
  $PY $U/results/transformer_replication/train_transformer_hf.py \
    --model_name Qwen/Qwen3-4B-Base \
    --data_csv "$ROOT/frac_stage1_ansonly_data" \
    --output_dir "$OUT" \
    --prompt_col instruction_nl \
    --response_col response_nl \
    --epochs 1 \
    --batch_size 32 \
    --eval_batch_size 32 \
    --grad_accum_steps 4 \
    --lr 5e-4 \
    --min_lr 1e-6 \
    --lr_scheduler_type cosine \
    --weight_decay 0.01 \
    --warmup_ratio 0.03 \
    --max_grad_norm 1.0 \
    --max_length 128 \
    --val_frac 0.05 \
    --test_frac 0.05 \
    --no-split_by_problem \
    --problem_col prob \
    --prompt_problem_kind fraction \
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
    --best_by val_loss \
    --eval_id_final_answer \
    --id_eval_split val \
    --id_eval_size 64 \
    --id_eval_max_new_tokens 32 \
    --id_eval_every 1 \
    --id_eval_seed 123 \
    --id_eval_batch_size 32 \
    --resume_from auto \
    --save_last_every_updates 2000 \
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

echo "=== Evaluating Stage 1 Fraction Answer-Only on SP2013 $(date -Iseconds) ==="
$PY $SV/eval_seed_ckpt.py \
  --ckpt "$OUT/best" \
  --base-model Qwen/Qwen3-4B-Base \
  --domain fraction \
  --out-csv "$ROOT/rollouts/frac_stage1_uma_ansonly.csv" \
  --n-samples 256 --batch-size 32 --max-new 64

echo "=== Stage 1 Fraction Answer-Only Done $(date -Iseconds) ==="
