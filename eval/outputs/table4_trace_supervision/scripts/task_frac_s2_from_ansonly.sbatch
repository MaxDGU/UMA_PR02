#!/usr/bin/env bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:15:00
#SBATCH --job-name=frac_s2_ao
#SBATCH --output=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/table4_complete/logs/%x_%A_%a.out
#SBATCH --error=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/table4_complete/logs/%x_%A_%a.err
# Stage 2 Fraction Human FT (human reasoning traces + answers, beta=0.50) from Stage 1 UMA answers-only
set -euo pipefail

ROOT=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/table4_complete
U=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/UMA_PR02_feat_humanft
TR=$U/results/transformer_replication
SV=/scratch/gpfs/GRIFFITHS/mg7411/.claude/jobs/73c8dadc/tmp/seed_variance
PY=/home/mg7411/.conda/envs/gpt-analysis/bin/python
DISTILL=$ROOT/runs/qwen3_4b_frac_panel25_ansonly_base_e1_lora/best

export HF_HOME=/scratch/gpfs/GRIFFITHS/mg7411/.cache/huggingface
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

T=${SLURM_ARRAY_TASK_ID:?}
SEED=$((42 + T))
ARM="frac_uma_ansonly_to_traces_kl0p5"
RUN=$ROOT/runs/${ARM}_seed$SEED
ROLL=$ROOT/rollouts/${ARM}_seed$SEED.csv

echo "task=$T arm=$ARM beta=0.5 seed=$SEED node=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [[ ! -f $RUN/best/adapter_model.safetensors ]]; then
  env REPO_ROOT=$U PYTHON_BIN=$PY MODEL_NAME=Qwen/Qwen3-4B-Base OUT_DIR=$RUN TASK_LABEL=${ARM}_s$SEED \
      TRAIN_CSV=$U/data/human_ft/data_train_nlp.csv VAL_CSV=$U/data/human_ft/data_val_nlp.csv \
      INSTRUCTION_STYLE=plain EPOCHS=5 MAX_STEPS=0 BATCH_SIZE=2 EVAL_BATCH_SIZE=2 GRAD_ACCUM_STEPS=8 \
      LR=1e-4 MAX_LENGTH=256 KL_BETA=0.5 GC=1 BEST_BY=val_nll EVAL_SP2013=0 LOCAL_FILES_ONLY=1 LOG_EVERY=10 \
      SEED=$SEED INIT_STRATEGY=checkpoint MODEL_PATH=$DISTILL USE_LORA=0 \
      bash $TR/slurm_train_qwen_humanft_lora.sbatch
fi

[[ -f $ROLL ]] || $PY $SV/eval_seed_ckpt.py --ckpt $RUN/best --base-model Qwen/Qwen3-4B-Base --domain fraction \
    --out-csv $ROLL --n-samples 256 --batch-size 32 --max-new 192

rm -rf $RUN/last $RUN/final
echo "all done $(date -Iseconds)"
