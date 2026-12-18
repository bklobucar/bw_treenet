# Paper 3 training jobs (Arrhenius, GH200)

Nothing here has been submitted. Run every command yourself, on the cluster login node, from the project folder.

| file | what |
|---|---|
| `train.sh <config> [seed]` | one variant, one seed; with `--array=0-2` the array index picks the config's seed (42, 43, 44) |
| `train_v1_grey_mean.sh` ... `train_v5_grey_film.sh` | the same, one file per variant |
| `evaluate.sh` | test evaluation of every variant and seed that has `best.pt` (`scripts/74`) |

Configs: `configs/paper3/v1..v5_*.json`. They are the v19 recipe on split v3 and differ only in the variant (see
`scripts/71_paper3_make_configs.py`). Output goes to `models/paper3/<name>/seed<S>/` (`best.pt`, `last.pt`,
`log.csv`, `iter_log.csv`, `run.json`) and the job logs to `results/logs/`.

## 1. Before the first job

**1a. Get the code.**

```bash
cd /nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet && git fetch && git checkout paper3-train && git pull && mkdir -p results/logs
```

**1b. Check that the RGBI tiles are complete** (copied from the home PC, `results/paper3/rgbi_tiles_report.md`). It
should print `4461 11165241180`.

```bash
cd /nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet/data/processed && find paper3_rgbi -name '*.tif' -printf '%s\n' | awk '{n++; s+=$1} END {print n, s}'
```

**1c. Strata masks for the evaluation.** These are needed for `evaluate.sh` only. The 766 test masks (bit masks,
small) were made on the home PC. Copy them from the home PC, in a second window, after `ssh arr`:

```bash
cd ~/bw_treenet/data/processed && rsync -a --partial paper3_strata/ arr:/nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet/data/processed/paper3_strata/
```

**1d. Short check on a GPU node** (about 2 minutes; 20 iterations of the widest variant):

```bash
cd /nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet && srun -A naiss2026-4-1108-gpu -p gpu --gpus 1 -c 16 -t 00:15:00 bash -lc 'source ~/bw_setup.sh && python scripts/72_paper3_train.py --config configs/paper3/v4_rgbi.json --seed 42 --smoke --max-iters 20 --train-tiles 160 --val-tiles 16 --batch 8 --out-dir models/paper3_smoke_gh200 2>&1 | grep -v ^Warning'
```

- Its `models/paper3_smoke_gh200/p3_v4_rgbi/seed42/iter_log.csv` gives the real time per iteration and the memory at
  batch 8.
- The starting weights `models/paper3/init/grey_init_seed<S>.pt` are written by the first job that needs them. They
  are deterministic, and every run records their sha256 in `run.json`.

## 2. Submit training: 5 variants x 3 seeds = 15 jobs

```bash
cd /nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet && for v in v1_grey_mean v2_grey_bt601 v3_rgb v4_rgbi v5_grey_film; do sbatch --array=0-2 slurm/paper3/train_$v.sh; done
```

To start with one seed per variant:

```bash
cd /nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet && for v in v1_grey_mean v2_grey_bt601 v3_rgb v4_rgbi v5_grey_film; do sbatch slurm/paper3/train_$v.sh 42; done
```

**Watch progress:**

```bash
squeue -u $USER
tail -n 3 /nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet/models/paper3/p3_v*/seed*/log.csv
```

**If a job hits the 12 h limit**, submit the same command again; it resumes from `last.pt`. For example, seed 43 of
variant 4:

```bash
cd /nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet && sbatch slurm/paper3/train_v4_rgbi.sh 43
```

## 3. Evaluate (after all training jobs)

```bash
cd /nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet && sbatch slurm/paper3/evaluate.sh
```

- Or chain it to the training jobs with `sbatch --dependency=afterok:<id1>:<id2>:... slurm/paper3/evaluate.sh`.
- Results: `results/paper3/eval/{counts,metrics,paired}.csv` and `report.md`.
- The evaluation is resumable: (variant, seed) pairs already in `counts.csv` are skipped.

## Expected cost

- Measured on the home PC: RTX 4070 Ti SUPER at batch 2.
- The GH200 speed is assumed to be 3-5x faster. Check this with step 1d.
- 80 epochs is the maximum; early stopping usually ends sooner.

| variant | 4070 min/epoch | GH200 h per run, 80 epochs | GH200 h per run, 40 epochs |
|---|---|---|---|
| v1 grey mean, v2 BT.601, v5 film | 11.4 | 3.0-5.1 | 1.5-2.5 |
| v3 RGB | 14.5 | 3.9-6.4 | 1.9-3.2 |
| v4 RGBI | 15.6 | 4.2-6.9 | 2.1-3.5 |
| **all 15 runs** | | **51-86 GPU-h** | **26-43 GPU-h** |
