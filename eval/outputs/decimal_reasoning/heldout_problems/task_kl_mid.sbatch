#!/usr/bin/env bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --job-name=dec_klm
#SBATCH --output=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/decimal_reasoning/heldout_problems/logs/%x_%A_%a.out
#SBATCH --error=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/decimal_reasoning/heldout_problems/logs/%x_%A_%a.err
# Mid-beta KL sweep on held-out 2-fold decimals (Structured CoT, 15 tasks):
#   tasks 0-4   beta=0.13 (seeds 42-46)
#   tasks 5-9   beta=0.15 (seeds 42-46)
#   tasks 10-14 beta=0.17 (seeds 42-46)
set -euo pipefail
E=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/decimal_reasoning
H=$E/heldout_problems
U=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/UMA_PR02_feat_humanft
PY=/home/mg7411/.conda/envs/gpt-analysis/bin/python
DISTILL=/scratch/gpfs/GRIFFITHS/mg7411/.cache/huggingface/hub/models--MaxDGUPTA--uma-cognitive-llm-checkpoints/snapshots/cadb864b6542b4cadcd7afba079c00ffa9fcb12c/decimals/distill_lora
export HF_HOME=/scratch/gpfs/GRIFFITHS/mg7411/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1

T=${SLURM_ARRAY_TASK_ID:?}
SEED=$((42 + T % 5))
GRP=$((T / 5))
BETAS=(0.13 0.15 0.17)
TAGS=(kl0p13 kl0p15 kl0p17)
BETA=${BETAS[$GRP]}
TAG=${TAGS[$GRP]}
ARM="cpt_reasoning_structured_${TAG}"

echo "task=$T grp=$GRP arm=$ARM beta=$BETA seed=$SEED node=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for FOLD in fold0 fold1; do
  RUN=$H/runs/${ARM}_${FOLD}_seed$SEED
  ROLL=$H/rollouts/${ARM}_${FOLD}_seed$SEED.csv
  mkdir -p "$(dirname "$RUN")" "$(dirname "$ROLL")"
  echo "=== Held-out $ARM $FOLD seed=$SEED beta=$BETA $(date -Iseconds) ==="
  if [[ ! -f $RUN/best/adapter_model.safetensors ]]; then
    env REPO_ROOT=$U PYTHON_BIN=$PY MODEL_NAME=Qwen/Qwen3-4B-Base OUT_DIR=$RUN TASK_LABEL=hop_${ARM}_${FOLD}_s$SEED \
        TRAIN_CSV=$H/data/${FOLD}_reasoning_structured_train.csv VAL_CSV=$H/data/${FOLD}_reasoning_structured_val.csv \
        INSTRUCTION_STYLE=existing EPOCHS=5 MAX_STEPS=0 BATCH_SIZE=2 EVAL_BATCH_SIZE=2 GRAD_ACCUM_STEPS=8 \
        LR=1e-4 MAX_LENGTH=400 KL_BETA=$BETA GC=1 BEST_BY=val_nll EVAL_SP2013=0 LOCAL_FILES_ONLY=1 LOG_EVERY=10 \
        SEED=$SEED INIT_STRATEGY=checkpoint MODEL_PATH=$DISTILL USE_LORA=0 \
        bash $U/results/transformer_replication/slurm_train_qwen_humanft_lora.sbatch
  fi
  [[ -f $ROLL ]] || $PY $H/eval_fold_rollouts.py --ckpt $RUN/best --fold $FOLD --out $ROLL --model_key $ARM --training_seed $SEED --n 120 --max_new_tokens 384
  rm -rf $RUN/last $RUN/final
done
echo "all done $(date -Iseconds)"
