#!/usr/bin/env bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --job-name=t4_b0
#SBATCH --output=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/table4_complete/logs/%x_%A_%a.out
#SBATCH --error=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/table4_complete/logs/%x_%A_%a.err
# 20 quick parallel arms (5 seeds each, beta=0.0):
#   tasks 0-4:   Fractions UMA traces + answers -> Human answers only (1 ep, beta=0)
#   tasks 5-9:   Fractions UMA traces + answers -> Human answers only (5 ep, beta=0)
#   tasks 10-14: Decimals  UMA traces + answers -> Human answers only (1 ep, beta=0, 2-fold held-out)
#   tasks 15-19: Decimals  UMA traces + answers -> Human structured CoT + answers (1 ep, beta=0, 2-fold held-out)
set -euo pipefail

ROOT=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/table4_complete
DE=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/decimal_reasoning
H=$DE/heldout_problems
U=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/UMA_PR02_feat_humanft
TR=$U/results/transformer_replication
SV=/scratch/gpfs/GRIFFITHS/mg7411/.claude/jobs/73c8dadc/tmp/seed_variance
PY=/home/mg7411/.conda/envs/gpt-analysis/bin/python
FRAC_DISTILL=$TR/qwen3_4b_panel25_default_base_e1_ailab_20260502_171918_4Bretry_lora/best
DEC_DISTILL=/scratch/gpfs/GRIFFITHS/mg7411/.cache/huggingface/hub/models--MaxDGUPTA--uma-cognitive-llm-checkpoints/snapshots/cadb864b6542b4cadcd7afba079c00ffa9fcb12c/decimals/distill_lora

export HF_HOME=/scratch/gpfs/GRIFFITHS/mg7411/.cache/huggingface
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

T=${SLURM_ARRAY_TASK_ID:?}
SEED=$((42 + T % 5))
GRP=$((T / 5))
echo "task=$T grp=$GRP seed=$SEED node=$(hostname) start=$(date -Iseconds)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [[ $GRP -eq 0 ]]; then
  ARM="frac_cpt_ansonly_ep1_kl0p0"
  RUN=$ROOT/runs/${ARM}_seed$SEED
  ROLL=$ROOT/rollouts/${ARM}_seed$SEED.csv
  if [[ ! -f $RUN/best/adapter_model.safetensors ]]; then
    env REPO_ROOT=$U PYTHON_BIN=$PY MODEL_NAME=Qwen/Qwen3-4B-Base OUT_DIR=$RUN TASK_LABEL=${ARM}_s$SEED \
        TRAIN_CSV=$ROOT/frac_human_ansonly_train.csv VAL_CSV=$ROOT/frac_human_ansonly_val.csv \
        INSTRUCTION_STYLE=plain EPOCHS=1 MAX_STEPS=0 BATCH_SIZE=2 EVAL_BATCH_SIZE=2 GRAD_ACCUM_STEPS=8 \
        LR=1e-4 MAX_LENGTH=256 KL_BETA=0.0 GC=1 BEST_BY=val_nll EVAL_SP2013=0 LOCAL_FILES_ONLY=1 LOG_EVERY=10 \
        SEED=$SEED INIT_STRATEGY=checkpoint MODEL_PATH=$FRAC_DISTILL USE_LORA=0 \
        bash $TR/slurm_train_qwen_humanft_lora.sbatch
  fi
  [[ -f $ROLL ]] || $PY $SV/eval_seed_ckpt.py --ckpt $RUN/best --base-model Qwen/Qwen3-4B-Base --domain fraction --out-csv $ROLL --n-samples 256 --batch-size 32 --max-new 192
  rm -rf $RUN/last $RUN/final

elif [[ $GRP -eq 1 ]]; then
  ARM="frac_cpt_ansonly_ep5_kl0p0"
  RUN=$ROOT/runs/${ARM}_seed$SEED
  ROLL=$ROOT/rollouts/${ARM}_seed$SEED.csv
  if [[ ! -f $RUN/best/adapter_model.safetensors ]]; then
    env REPO_ROOT=$U PYTHON_BIN=$PY MODEL_NAME=Qwen/Qwen3-4B-Base OUT_DIR=$RUN TASK_LABEL=${ARM}_s$SEED \
        TRAIN_CSV=$ROOT/frac_human_ansonly_train.csv VAL_CSV=$ROOT/frac_human_ansonly_val.csv \
        INSTRUCTION_STYLE=plain EPOCHS=5 MAX_STEPS=0 BATCH_SIZE=2 EVAL_BATCH_SIZE=2 GRAD_ACCUM_STEPS=8 \
        LR=1e-4 MAX_LENGTH=256 KL_BETA=0.0 GC=1 BEST_BY=val_nll EVAL_SP2013=0 LOCAL_FILES_ONLY=1 LOG_EVERY=10 \
        SEED=$SEED INIT_STRATEGY=checkpoint MODEL_PATH=$FRAC_DISTILL USE_LORA=0 \
        bash $TR/slurm_train_qwen_humanft_lora.sbatch
  fi
  [[ -f $ROLL ]] || $PY $SV/eval_seed_ckpt.py --ckpt $RUN/best --base-model Qwen/Qwen3-4B-Base --domain fraction --out-csv $ROLL --n-samples 256 --batch-size 32 --max-new 192
  rm -rf $RUN/last $RUN/final

elif [[ $GRP -eq 2 ]]; then
  ARM="dec_cpt_ansonly_ep1_kl0p0"
  for FOLD in fold0 fold1; do
    RUN=$ROOT/runs/${ARM}_${FOLD}_seed$SEED
    ROLL=$ROOT/rollouts/${ARM}_${FOLD}_seed$SEED.csv
    if [[ ! -f $RUN/best/adapter_model.safetensors ]]; then
      env REPO_ROOT=$U PYTHON_BIN=$PY MODEL_NAME=Qwen/Qwen3-4B-Base OUT_DIR=$RUN TASK_LABEL=${ARM}_${FOLD}_s$SEED \
          TRAIN_CSV=$H/data/${FOLD}_answers_train.csv VAL_CSV=$H/data/${FOLD}_answers_val.csv \
          INSTRUCTION_STYLE=existing EPOCHS=1 MAX_STEPS=0 BATCH_SIZE=2 EVAL_BATCH_SIZE=2 GRAD_ACCUM_STEPS=8 \
          LR=1e-4 MAX_LENGTH=256 KL_BETA=0.0 GC=1 BEST_BY=val_nll EVAL_SP2013=0 LOCAL_FILES_ONLY=1 LOG_EVERY=10 \
          SEED=$SEED INIT_STRATEGY=checkpoint MODEL_PATH=$DEC_DISTILL USE_LORA=0 \
          bash $TR/slurm_train_qwen_humanft_lora.sbatch
    fi
    [[ -f $ROLL ]] || $PY $H/eval_fold_rollouts.py --ckpt $RUN/best --fold $FOLD --out $ROLL --model_key $ARM --training_seed $SEED --n 120 --max_new_tokens 192
    rm -rf $RUN/last $RUN/final
  done

elif [[ $GRP -eq 3 ]]; then
  ARM="dec_cpt_structured_ep1_kl0p0"
  for FOLD in fold0 fold1; do
    RUN=$ROOT/runs/${ARM}_${FOLD}_seed$SEED
    ROLL=$ROOT/rollouts/${ARM}_${FOLD}_seed$SEED.csv
    if [[ ! -f $RUN/best/adapter_model.safetensors ]]; then
      env REPO_ROOT=$U PYTHON_BIN=$PY MODEL_NAME=Qwen/Qwen3-4B-Base OUT_DIR=$RUN TASK_LABEL=${ARM}_${FOLD}_s$SEED \
          TRAIN_CSV=$H/data/${FOLD}_reasoning_structured_train.csv VAL_CSV=$H/data/${FOLD}_reasoning_structured_val.csv \
          INSTRUCTION_STYLE=existing EPOCHS=1 MAX_STEPS=0 BATCH_SIZE=2 EVAL_BATCH_SIZE=2 GRAD_ACCUM_STEPS=8 \
          LR=1e-4 MAX_LENGTH=512 KL_BETA=0.0 GC=1 BEST_BY=val_nll EVAL_SP2013=0 LOCAL_FILES_ONLY=1 LOG_EVERY=10 \
          SEED=$SEED INIT_STRATEGY=checkpoint MODEL_PATH=$DEC_DISTILL USE_LORA=0 \
          bash $TR/slurm_train_qwen_humanft_lora.sbatch
    fi
    [[ -f $ROLL ]] || $PY $H/eval_fold_rollouts.py --ckpt $RUN/best --fold $FOLD --out $ROLL --model_key $ARM --training_seed $SEED --n 120 --max_new_tokens 256
    rm -rf $RUN/last $RUN/final
  done
fi

echo "all done $(date -Iseconds)"
