#!/usr/bin/env bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:05:00
#SBATCH --job-name=dec_hstr
#SBATCH --output=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/decimal_reasoning/heldout_problems/logs/%x_%A_%a.out
#SBATCH --error=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/decimal_reasoning/heldout_problems/logs/%x_%A_%a.err
# 2-fold held-out-problem x held-out-participant decimal human FT with structured step-by-step CoT.
#   tasks 0-4  cpt_reasoning_structured    (distill_lora -> structured step-by-step)
#   tasks 5-9  direct_reasoning_structured (Qwen3-4B-Base + fresh LoRA -> structured step-by-step)
# Each task runs fold0 + fold1 sequentially (330 train / 107-108 val per fold; 6 unseen test probs/fold).
set -euo pipefail
H=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/decimal_reasoning/heldout_problems
U=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/UMA_PR02_feat_humanft
PY=/home/mg7411/.conda/envs/gpt-analysis/bin/python
DISTILL=/scratch/gpfs/GRIFFITHS/mg7411/.cache/huggingface/hub/models--MaxDGUPTA--uma-cognitive-llm-checkpoints/snapshots/cadb864b6542b4cadcd7afba079c00ffa9fcb12c/decimals/distill_lora
export HF_HOME=/scratch/gpfs/GRIFFITHS/mg7411/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1

ARMS=(cpt_reasoning_structured direct_reasoning_structured)
T=${SLURM_ARRAY_TASK_ID:?}
ARM=${ARMS[$((T / 5))]}
SEED=$((42 + T % 5))
DATA=reasoning_structured
echo "task=$T arm=$ARM seed=$SEED data=$DATA node=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for FOLD in fold0 fold1; do
  RUN=$H/runs/${ARM}_${FOLD}_seed$SEED
  ROLL=$H/rollouts/${ARM}_${FOLD}_seed$SEED.csv
  mkdir -p $(dirname $RUN) $(dirname $ROLL)
  echo "=== Starting $ARM $FOLD seed=$SEED $(date -Iseconds) ==="
  if [[ ! -f $RUN/best/adapter_model.safetensors ]]; then
    if [[ $ARM == cpt_* ]]; then
      INIT="INIT_STRATEGY=checkpoint MODEL_PATH=$DISTILL USE_LORA=0"
    else
      INIT="INIT_STRATEGY=pretrained USE_LORA=1"
    fi
    env REPO_ROOT=$U PYTHON_BIN=$PY MODEL_NAME=Qwen/Qwen3-4B-Base OUT_DIR=$RUN TASK_LABEL=hop_${ARM}_${FOLD}_s$SEED \
        TRAIN_CSV=$H/data/${FOLD}_${DATA}_train.csv VAL_CSV=$H/data/${FOLD}_${DATA}_val.csv INSTRUCTION_STYLE=existing \
        EPOCHS=5 MAX_STEPS=0 BATCH_SIZE=2 EVAL_BATCH_SIZE=2 GRAD_ACCUM_STEPS=8 LR=1e-4 MAX_LENGTH=400 \
        KL_BETA=0.0 GC=1 BEST_BY=val_nll EVAL_SP2013=0 LOCAL_FILES_ONLY=1 LOG_EVERY=10 SEED=$SEED $INIT \
        bash $U/results/transformer_replication/slurm_train_qwen_humanft_lora.sbatch
  fi
  [[ -f $ROLL ]] || $PY $H/eval_fold_rollouts.py --ckpt $RUN/best --fold $FOLD --out $ROLL --model_key $ARM --training_seed $SEED --n 120 --max_new_tokens 384
  rm -rf $RUN/last $RUN/final
  echo "=== Finished $ARM $FOLD seed=$SEED $(date -Iseconds) ==="
done
echo "all done $(date -Iseconds)"
