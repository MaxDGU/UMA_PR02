#!/usr/bin/env bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:15:00
#SBATCH --job-name=frac_kl
#SBATCH --output=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/fraction_kl_sweep/logs/%x_%A_%a.out
#SBATCH --error=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/fraction_kl_sweep/logs/%x_%A_%a.err
# Fraction Stage 2 KL regularization sweep on Qwen3-4B-Base + paper Stage 1 distill_lora:
#   tasks 0-4   beta=0.0  (seeds 42-46, matched control)
#   tasks 5-9   beta=0.05 (seeds 42-46)
#   tasks 10-14 beta=0.10 (seeds 42-46)
#   tasks 15-19 beta=0.20 (seeds 42-46)
#   tasks 20-24 beta=0.50 (seeds 42-46)
set -euo pipefail
E=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/fraction_kl_sweep
U=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/UMA_PR02_feat_humanft
TR=$U/results/transformer_replication
SV=/scratch/gpfs/GRIFFITHS/mg7411/.claude/jobs/73c8dadc/tmp/seed_variance
PY=/home/mg7411/.conda/envs/gpt-analysis/bin/python
DISTILL=$TR/qwen3_4b_panel25_default_base_e1_ailab_20260502_171918_4Bretry_lora/best
export HF_HOME=/scratch/gpfs/GRIFFITHS/mg7411/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1

T=${SLURM_ARRAY_TASK_ID:?}
SEED=$((42 + T % 5))
GRP=$((T / 5))
BETAS=(0.0 0.05 0.1 0.2 0.5)
TAGS=(kl0p0 kl0p05 kl0p1 kl0p2 kl0p5)
BETA=${BETAS[$GRP]}
TAG=${TAGS[$GRP]}
ARM="frac_cpt_${TAG}"

RUN=$E/runs/${ARM}_seed$SEED
ROLL=$E/rollouts/${ARM}_seed$SEED.csv
mkdir -p "$(dirname "$RUN")" "$(dirname "$ROLL")" "$E/logs"

echo "task=$T grp=$GRP arm=$ARM beta=$BETA seed=$SEED node=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [[ ! -f $RUN/best/adapter_model.safetensors ]]; then
  env REPO_ROOT=$U PYTHON_BIN=$PY MODEL_NAME=Qwen/Qwen3-4B-Base OUT_DIR=$RUN TASK_LABEL=${ARM}_s$SEED \
      TRAIN_CSV=$U/data/human_ft/data_train_nlp.csv VAL_CSV=$U/data/human_ft/data_val_nlp.csv \
      INSTRUCTION_STYLE=plain EPOCHS=5 MAX_STEPS=0 BATCH_SIZE=2 EVAL_BATCH_SIZE=2 GRAD_ACCUM_STEPS=8 \
      LR=1e-4 MAX_LENGTH=256 KL_BETA=$BETA GC=1 BEST_BY=val_nll EVAL_SP2013=0 LOCAL_FILES_ONLY=1 LOG_EVERY=10 \
      SEED=$SEED INIT_STRATEGY=checkpoint MODEL_PATH=$DISTILL USE_LORA=0 \
      bash $TR/slurm_train_qwen_humanft_lora.sbatch
fi

if [[ ! -f $ROLL ]]; then
  $PY $SV/eval_seed_ckpt.py --ckpt $RUN/best --base-model Qwen/Qwen3-4B-Base --domain fraction \
      --out-csv $ROLL --n-samples 256 --batch-size 32 --max-new 192
fi

rm -rf $RUN/last $RUN/final
echo "all done $(date -Iseconds)"
