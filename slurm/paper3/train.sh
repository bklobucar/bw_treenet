#!/bin/bash -l
# Paper 3: train one input variant with one seed (v19 recipe, split v3). Not submitted by Claude; see README.md.
#   sbatch -J p3_v1 slurm/paper3/train.sh configs/paper3/v1_grey_mean.json 42      one seed
#   sbatch -J p3_v1 --array=0-2 slurm/paper3/train.sh configs/paper3/v1_grey_mean.json   seeds 42, 43, 44 (index)
# A run that hits the time limit resumes from last.pt when the same command is submitted again.
#SBATCH -A naiss2026-4-1108-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 16
#SBATCH -t 12:00:00
#SBATCH -J p3_train
#SBATCH -o results/logs/%x_%A_%a.out
cd /nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet
source ~/bw_setup.sh            # before set -u: conda's activate scripts read unset variables
set -euo pipefail
CONFIG=${1:?usage: train.sh <config> [seed]}
if [ -n "${2:-}" ]; then SEEDARG="--seed $2"
elif [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then SEEDARG="--seed-index ${SLURM_ARRAY_TASK_ID}"
else SEEDARG="--seed-index 0"; fi
echo "START $(date)  $CONFIG $SEEDARG  job ${SLURM_JOB_ID:-} on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python scripts/72_paper3_train.py --config "$CONFIG" $SEEDARG 2>&1 | grep -v "^Warning"
echo "END $(date)"
