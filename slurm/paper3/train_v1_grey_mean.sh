#!/bin/bash -l
# Paper 3 variant 1: v1_grey_mean. Not submitted by Claude; see README.md.
#   sbatch slurm/paper3/train_v1_grey_mean.sh              seed 42 (first seed of the config)
#   sbatch slurm/paper3/train_v1_grey_mean.sh 43           one given seed
#   sbatch --array=0-2 slurm/paper3/train_v1_grey_mean.sh  all three seeds (42, 43, 44)
#SBATCH -A naiss2026-4-1108-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 16
#SBATCH -t 12:00:00
#SBATCH -J p3_v1
#SBATCH -o results/logs/%x_%A_%a.out
cd /nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet
exec bash slurm/paper3/train.sh configs/paper3/v1_grey_mean.json ${1:-}
