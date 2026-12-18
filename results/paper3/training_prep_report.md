# Paper 3: training preparation (home PC, 18 Dec 2026)

Branch `paper3-train`. Nothing ran on the cluster and nothing was submitted. No real training was done; only smoke
tests on the home PC's RTX 4070 Ti SUPER (16 GB).

## 1. Configs: `configs/paper3/`

- Written by `scripts/71_paper3_make_configs.py`; `tests/test_paper3_configs.py` checks them.
- The five configs (`v1_grey_mean`, `v2_grey_bt601`, `v3_rgb`, `v4_rgbi`, `v5_grey_film`) are identical apart from
  `name`, `variant` and `n_channels`.

**What is the same for every variant (the v19 recipe, `scripts/07_train_v18.py`):**

- **Data:** split v3 (train 3,020, val 353, test 766); seeds 42, 43 and 44.
- **Optimisation:** SGD with lr 0.001, momentum 0.9 and weight decay 1e-4; batch 8; at most 80 epochs.
- **Schedule:** ReduceLROnPlateau on val IoU (factor 0.5, patience 3, minimum 1e-6). Early stop after 10 epochs
  without a better val IoU, and keep the best val-IoU weights.
- **Loss and augmentations:** IoULoss (label 255 ignored). The seven v19 augmentations with v19's probabilities;
  these now apply to all bands.
- **Model:** the frozen Luminance Enhancer is kept; TF32 is on.

**Three departures from v19, applied identically to every variant.** Please confirm these.

1. **Starting weights: from scratch, not from v12.**
   - Each seed starts from a fresh 1-band BWTreeNet (`torch.manual_seed(seed)` on the CPU), stored as
     `models/paper3/init/grey_init_seed<S>.pt`.
   - For variants 3 and 4 it is inflated (w/3 on R, G, B, 0 on NIR), so all variants of a seed start from the same
     weights.
   - v19 warm-started from v12, which was trained on the modern tiles, including today's test tiles.
     `strata_definitions.md` also says "train from scratch".
   - `"init": "v12"` is implemented if you want it.
2. **Film degradation only in variant 5.** v19's `--degrade` is what defines variant 5. Applying it to every
   variant would make variant 1 equal to variant 5.
   - Variant 5 in train: random degradation after the augmentations, as in v19.
   - Variant 5 in val and test: fixed per tile.
3. **Validation on split v3 `val`**, not Malmö 1970.

**Reproducibility:**

- Seeds cover torch, numpy, random and the shuffle order.
- The augmentations draw their own unseeded randomness inside albumentations (as in v19), so two runs with the same
  seed are not bit-identical.
- The starting weights are deterministic. A regenerated init is identical, and each run records the sha256 of its
  init in `run.json`.

## 2. SLURM jobs: `slurm/paper3/`

- `train.sh` (generic), one `train_v*.sh` per variant (`--array=0-2` runs the three seeds), and `evaluate.sh`.
- Submit commands, prerequisites and a GPU-node check are in `slurm/paper3/README.md`.
- Each job asks for 12 h. Runs resume from `last.pt` when resubmitted (tested here).
- The variant 5 loader imported `historical_degradation` from the repo root, where the file is untracked. It now uses
  the tracked `scripts/historical_degradation.py`, so it will also work on the cluster (tested with the root file
  moved away).

## 3. Smoke test (RTX 4070 Ti SUPER)

- Seed 42, 50 iterations (one epoch over 100 training tiles), batch 2, then one validation pass on 16 val tiles. The
  same validation pass was also run before training.
- Log: `results/paper3/smoke/smoke_train.log`; numbers: `smoke_stats.json`.

| variant | bands | val loss before → after | val IoU before → after | train loss, first 10 → last 10 iters | s / iter (batch 2) | peak GPU memory |
|---|---|---|---|---|---|---|
| v1 grey mean | 1 | 0.724 → 0.676 | 0.085 → 0.263 | 0.700 → 0.701 | 0.426 | 13.9 GB |
| v2 BT.601 | 1 | 0.725 → 0.683 | 0.085 → 0.224 | 0.706 → 0.686 | 0.426 | 13.9 GB |
| v3 RGB | 3 | 0.724 → 0.684 | 0.085 → 0.338 | 0.702 → 0.692 | 0.536 | 14.0 GB |
| v4 RGBI | 4 | 0.724 → 0.645 | 0.085 → 0.435 | 0.701 → 0.648 | 0.574 | 14.0 GB |
| v5 film | 1 | 0.720 → 0.696 | 0.077 → 0.239 | 0.706 → 0.712 | 0.426 | 13.9 GB |

- **No shape or dtype errors.** All five variants train, validate, save `best.pt` and are evaluated.
- **Loss decreases.** Validation loss on the same 16 tiles drops for every variant. The training loss over 50 noisy,
  augmented batches falls for variants 2-4 and is flat for 1 and 5. After 50 iterations the differences between
  variants mean nothing.
- **Memory:** batch 2 needs 14 GB here, so batch 8 needs roughly 55 GB on the 96 GB GH200 (to confirm with the
  README's step 1d).
- **Speed:** 3- and 4-band models are 26-35 % slower per iteration, because the frozen enhancer also runs on the grey
  guide band.
- **Data loading:** 0.07 s per sample in one worker, so the recipe's 4 workers give about 55 samples/s. A GH200 at
  3-5x needs about 15-23 samples/s.

### Estimated cost per full run (GH200)

- Measured: training time per tile, and validation time per tile. Assumed: the GH200 runs 3-5x faster than the RTX
  4070 Ti SUPER (not measured).
- Epoch = 3,020 training tiles + 353 validation tiles.

| variant | 4070 min / epoch | GH200 h, 80 epochs (maximum) | GH200 h, 40 epochs |
|---|---|---|---|
| v1, v2, v5 (1 band) | 11.4 | 3.0-5.1 | 1.5-2.5 |
| v3 RGB | 14.5 | 3.9-6.4 | 1.9-3.2 |
| v4 RGBI | 15.6 | 4.2-6.9 | 2.1-3.5 |
| **15 runs (5 variants x 3 seeds)** | | **51-86 GPU-h** | **26-43 GPU-h** |

## 4. Evaluation: `scripts/73` (strata masks) and `scripts/74` (metrics)

**Strata masks (`scripts/73`).** They are made once per test tile on the 0.5 m grid, are the same for every variant,
and are stored as `data/processed/paper3_strata/<city>/<tile>.tif`. All 766 test masks were made in 27 s.

- **Closed stand / intermediate / open (street trees):** `stand_class`, from the label canopy share within 50 m.
- **Lawn:** NDVI >= 0.3, label not canopy, NMD not arable, water or wetland.
  - **Lawn zone:** lawn plus canopy within 5 m of it. IoU, precision, recall and F1 are defined there.
  - **Lawn alone:** only its false-positive rate (commission) is defined, since it contains no canopy.
- **Shadow: the rule in `strata_definitions.md` does not work on these flights, so I used a different one.** Please
  review this.
  - The defined rule (V <= Otsu of V, blue >= red, blue >= green - 5) flagged 65-85 % of label canopy as shadow in
    Malmö 2024, Gothenburg 2024 and Stockholm 2017, plus grey rock. That is 36 % of all test pixels.
  - Whole-tile Otsu splits dark from bright surfaces, and the blue test does not separate dark canopy under these
    flights' bluish colour balance.
  - **Default now, `--shadow-rule nir`:** V at or below the Otsu threshold of the dark mode of V, and NIR at or below
    the Otsu threshold of NIR (both 3 x 3 means), no NMD water, patches >= 4 m².
  - It flags 10-49 % of canopy, mainly building shadows and shaded gaps. It still catches some dark conifer canopy.
  - **Provisional** until the 60-point check per flight (precision and recall >= 0.85). The old rule is kept as
    `--shadow-rule rgb`. Thresholds are in `results/paper3/shadow_thresholds.json`.
- The NDVI threshold of 0.3 is also still the starting value.

**Metrics (`scripts/74`).**

- **Step 1, counts:** predicts the test tiles for every config x seed that has `best.pt`. It writes
  tp/fp/fn/tn per tile and stratum (`counts.csv`; resumable).
- **Step 2, statistics:**
  - Pooled IoU, precision, recall, F1 and commission per variant and stratum, per seed and with all seeds summed,
    plus the mean and SD across seeds.
  - Paired differences against variant 1 on the same tiles and seeds: pooled metrics and the mean per-tile ΔIoU.
  - Percentile bootstrap 95 % CIs (2,000 resamples), by tile and by 5 km block. The block CI is the honest one,
    because tiles in a block are spatially correlated.
- **Tested on the smoke checkpoints** (40 test tiles, seed 42, 500 resamples): `results/paper3/smoke/eval/`.
  - Each tile's counts add up to its valid pixels, and tp + fn equals the label canopy.
  - Pooled IoU recomputed from the counts matches the report.
  - The values themselves mean nothing after 50 iterations.

## Tests

| test file | result |
|---|---|
| `tests/test_augment_multiband.py` | 8 pass |
| `tests/test_model_channels.py` | 4 pass |
| `tests/test_paper3_configs.py` | 2 pass |
