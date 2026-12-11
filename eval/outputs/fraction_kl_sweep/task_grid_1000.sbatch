#!/usr/bin/env bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --job-name=fgrid60
#SBATCH --output=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/fraction_kl_sweep/logs/%x_%A_%a.out
#SBATCH --error=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/fraction_kl_sweep/logs/%x_%A_%a.err
# 20 array tasks x 3 repeats = 60 repeats x 1,000 profiles x 16 SP2013 problems = 960,000 samples
set -euo pipefail
E=/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/fraction_kl_sweep
PY=/home/mg7411/.conda/envs/gpt-analysis/bin/python
CKPT=$E/runs/frac_cpt_kl0p5_seed42/best
OUT=$E/grid_1000_kl0p5
export HF_HOME=/scratch/gpfs/GRIFFITHS/mg7411/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1

T=${SLURM_ARRAY_TASK_ID:?}
R0=$((T * 3))
R1=$((T * 3 + 1))
R2=$((T * 3 + 2))
echo "task=$T repeats=$R0,$R1,$R2 node=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

$PY $E/eval_grid_1000.py --ckpt "$CKPT" --out-dir "$OUT" --repeats "$R0,$R1,$R2" --batch-size 512 --max-new 160
echo "done task=$T $(date -Iseconds)"
