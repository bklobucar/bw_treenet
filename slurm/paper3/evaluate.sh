#!/bin/bash -l
# Paper 3: test evaluation of all variants and seeds (needs the strata masks in data/processed/paper3_strata).
# Not submitted by Claude; see README.md.   sbatch slurm/paper3/evaluate.sh
#SBATCH -A naiss2026-4-1108-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 16
#SBATCH -t 04:00:00
#SBATCH -J p3_eval
#SBATCH -o results/logs/%x_%j.out
cd /nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet
source ~/bw_setup.sh            # before set -u: conda's activate scripts read unset variables
set -euo pipefail
python scripts/74_paper3_evaluate.py --configs configs/paper3/v*.json --batch 8 --out results/paper3/eval 2>&1 | grep -v "^Warning"
