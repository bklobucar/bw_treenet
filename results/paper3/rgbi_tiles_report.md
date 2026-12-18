# Paper 3: RGBI tiles for all 4,461 modern tiles (home PC, 18 Dec 2026)

Branch `paper3-tiles` (local commits, not pushed). Nothing was copied to the cluster.

## Result

- **4,461 / 4,461 tiles written and grey-identical**: `floor((R+G+B)/3)` of every written RGBI tile equals its
  stored grey tile, pixel for pixel. That covers every row of split v2, `excluded` included.
- Grid identical to the grey tile (1000 x 1000, geotransform, CRS, Byte) for 4,461 / 4,461.
- NIR present and not constant in 4,461 / 4,461 (lowest NIR std 10.4; no zeros in any tile).
- Alignment: 4,459 `ok`, 2 `check` (Stockholm 2011, a seamline in the infrared mosaic; see below).
- **Total size 11.17 GB** (11,165,241,180 bytes; 2.50 MB per tile). Free disk before: 673 GB.
- Run time 14 min with 6 workers. The 20-tile sample estimated 11.3 GB and 7-25 min.

| city | flight | tiles | grey identical | NIR source |
|---|---|---|---|---|
| malmo | 2024 | 597 | 597 | band 4 of the same RGBI file |
| gtb | 2024 | 1,595 | 1,595 | band 4 of the same RGBI file |
| gtb | 2016 | 1,112 | 1,112 | band 1 of `orto-g2-2016/nir/*_im16.tif` |
| sth | 2011 | 545 | 545 | band 1 of `IRF_2000_sth/2011/<sheet>` |
| sth | 2017 | 612 | 612 | band 1 of `IRF_2000_sth/2017/<sheet>` |
| **all** | | **4,461** | **4,461** | |

Files:

- `data/processed/paper3_rgbi/{malmo,gtb,sth}/<tile>.tif`: 4 x Byte (R, G, B, NIR, with band descriptions); tiled
  256; DEFLATE + PREDICTOR=2; no overviews, no nodata.
- `results/paper3/rgbi_source_map.csv`: tile → RGB file, NIR file, NIR band, overview mode. Built from the
  script 63 identity runs in `~/paper3_checks`.
- `results/paper3/rgbi_tiles_check.csv`: one row per tile with every check value.
- `results/paper3/rgbi_tiles_summary.md`: the summary written by the run.
- `results/paper3/rgbi_nir_block_alignment.csv`: block-level alignment (script 69).
- `results/paper3/rgbi_tiles_sha256.txt`: checksums for checking the copy.
- Log: `results/paper3/logs/rgbi_cut.log`; per-tile progress: `results/paper3/logs/rgbi_progress.csv`.

## Methods note: resampling (decided 18 Dec 2026)

All tiles are 0.5 m, nearest neighbour, on the grid of the stored grey tiles. The source pixels differ by flight:

- **Malmö 2024 and Gothenburg 2024:** resampled from the **0.32 m internal overview** of the 0.16 m orthophotos (GDAL's
  default overview choice). This is how the stored 2024 grey tiles were made.
- **Gothenburg 2016 and Stockholm 2011 / 2017:** resampled from the full-resolution 0.25 m (or 0.5 m) pixels, with
  overviews disabled.

Every variant of a tile is computed from the same RGBI pixels. Variant 1 equals the stored grey tile and the labels'
imagery for all 4,461 tiles. So the variants differ only in their bands, never in resampling.

Decision: keep the default overviews for 2024. The details are below.

## Background: overviews differ by flight

The brief said to disable overviews everywhere. **That reproduces the stored grey tiles for Gothenburg 2016 and
Stockholm only.** The 2024 grey tiles (Malmö and Gothenburg, 0.16 m COGs) were made with GDAL's default overview
choice, i.e. nearest from the 0.32 m overview:

| flight | `OVERVIEW_LEVEL=NONE` | GDAL default |
|---|---|---|
| Gothenburg 2016, Stockholm | identical (all 2,269 tiles) | (2016 differs; see commit 4911863) |
| Malmö / Gothenburg 2024 | **65-75 % of pixels differ** (8 of 8 sample tiles fail) | **identical (2,192 / 2,192)** |

- So `rgbi_source_map.csv` has an `overviews` column: `none` for 2016 and Stockholm, `auto` for 2024.
- The 2024 identity runs of 63 (17 Dec, 20:25 and 20:28) came before 63 got `OVERVIEW_LEVEL=NONE` (21:39). They
  passed for that reason; under today's 63 they would fail.
- Consequences:
  - The 2024 RGBI tiles are nearest samples of the 0.32 m overview, not of the 0.16 m pixels. That is the only way
    variant 1 can equal the stored 2024 grey tiles and labels, which are on the same footing.
  - `68 --overviews none` makes the full-resolution version, but the 2024 tiles then fail the grey check.
  - Paper 2 note: the same holds for the 2024 grey tiles used in v19 training. Script 36's `-ovr NONE` (f02d863) is
    right for new era builds, but it is not how the 2024 training tiles were made.

## Verification method (built into the run, on the file as written)

1. **Grid:** size, geotransform, CRS and data type equal to the stored grey tile.
2. **Grey:** `floor((R+G+B)/3)` equals the stored tile exactly. A tile that fails this is not written.
3. **NIR:** std >= 2, share of 0 < 50 %, and more than 16 distinct values.
4. **Alignment:** best integer offset within ±3 px between the gradient magnitudes of NIR and grey. For a separate
   infrared file, also between its red band (band 2) and the RGB red band. Both should be (0, 0).
   - Band order NIR, R, G was confirmed: infrared bands 2 and 3 correlate 0.85-0.99 with RGB red and green.
5. **Block-level (script 69):** red vs red in 16 blocks of 125 m per tile, for the 2,269 tiles with a separate infrared
   file.
   - 35,462 blocks at (0, 0); 15 blocks offset (all Stockholm 2011); 827 with low correlation, mostly water.
   - Gothenburg 2016 and Stockholm 2017 have no offset block.

**Re-running is safe.** A second run skipped all `ok` tiles and recut only the 2 `check` tiles. The check CSV and
all SHA-256 sums were unchanged, so the output is deterministic.

## Tiles to look at: Stockholm 2011, east edge of sheet 658_66_00

| tile | split | 68 status | blocks ok / offset / low corr | what it is |
|---|---|---|---|---|
| sth_664500_6580500 | train | ok | 5 / 0 / 11 | partly water; content differs in part |
| sth_664500_6581000 | train | ok | 2 / 0 / 14 | mostly water; water/land outline differs |
| sth_664500_6581500 | train | **check** | 3 / 6 / 7 | red offset (-1, 0), houses lean differently |
| sth_664500_6582000 | train | **check** | 3 / 2 / 11 | red offset (-3, -1) |
| sth_664500_6582500 | train | ok | 8 / 5 / 3 | 5 blocks offset |
| sth_664500_6586500 | test | ok | 13 / 2 / 1 | 2 blocks offset |

- In this strip the 2011 infrared mosaic was made from different imagery than the RGB: a seamline between separately
  mosaicked orthophotos (`rgbi_sth2011_seam_tiles.png`).
  - The water/land outline differs.
  - Buildings lean differently, so roofs are displaced by 1-12 px.
  - Where the content matches, the offset is (0, 0). This is not a georeferencing error.
- Grey, RGB and labels are unaffected. Only the NIR band (variant 4, NDVI lawn stratum) is affected.
- **Decision (18 Dec 2026):** the six tiles are `excluded` in **split v3** (reason `nir_seam`), from all variants
  (paired design).
  - `data/splits/paper3_split_v3.csv`, made by `scripts/70_paper3_make_split_v3.py`; summary in `split_summary_v3.md`.
  - v2 is unchanged.
  - Five of the tiles are on sheet 658_66_00. sth_664500_6586500 is on 658_66_50, at the same x = 664500 sheet edge.
  - Their RGBI files stay on disk; the loader skips them.

| | train | val | test | excluded | used |
|---|---|---|---|---|---|
| split v2 | 3,025 | 353 | 767 | 316 | 4,145 |
| **split v3** | **3,020** | **353** | **766** | **322** | **4,139** |

## Loader and augmentation (code only, no training)

- **New `BWTreeNet/GuiTest/util/paper3_dataset.py` (`Paper3Dataset`).** It computes the five variants from the RGBI
  tile, as in `strata_definitions.md`:
  - 1 band mean, `(R+G+B)//3`;
  - 2 BT.601, `(299R + 587G + 114B)//1000`, integer and exact;
  - 3 RGB;
  - 4 RGBI;
  - 5 film-degraded grey.
- **Variant 5:**
  - In `train` it is random, and applied after the augmentations, as v19's `DegradeModern`. Each DataLoader worker
    gets its own generator.
  - In `val` / `test` it is fixed per tile: seeded from `(degrade_seed, crc32(tile_id))`.
- The loader reads **split v3** by default. Rows marked `excluded` are always dropped, in every variant, and asking
  for `split="excluded"` raises an error. Sizes: train 3,020, val 353, test 766, all 4,139.
- Labels are read as in `Forest_dataset` (255 = ignore). The output has the same format: int32 (C, H, W), int64
  label, name.
- **Check on real tiles:** variant 1 equals the stored grey for 45 / 45 real tiles (15 per split), and tifffile reads
  them the same as GDAL.
- **`BWTreeNet/GuiTest/util/augmentation.py`:**
  - Flip, blur, distortion and roll kept only `image[0]`. RandomBrightness (its local branch) and RandomScratch did
    the same, so those are fixed too.
  - Now every transform works on one (H, W, C) array, so all bands get the same change.
  - Roll uses `np.roll(..., axis=0)`.
  - Scratch pads and masks per channel.
- **Single-band output is unchanged.** Against the old code with the same random state, the new code gives
  identical results in 105 / 105 cases (7 augmentations x 15 seeds; scratch check, not in the repo). The old code
  returned 1 band from 4-band input in all six transforms.
- **`tests/test_augment_multiband.py`: 8 tests, all pass.**
  - Every band of a 4-band array equals that band transformed alone with the same seed, and the label matches.
  - Identical bands stay identical, and 1- and 3-band layouts work.
  - Flip and roll move bands and label together.
  - Variant definitions and floor edge cases, grey reproduction, `excluded` filter, variant 5 fixed outside train,
    and augmentation inside the loader.
  - Run with `python tests/test_augment_multiband.py`; pytest is not installed in `bwtreenet` here.
- **Model input bands (`BWTreeNet/GuiTest/model/BWTreeNet.py`):** `BWTreeNet(2, n_channels=1 | 3 | 4)`. Variants
  1, 2 and 5 use 1, variant 3 uses 3, and variant 4 uses 4 (`VARIANT_BANDS` in the loader).
  - **Bands path:** only the first conv (`down1.singleconv.0`) sees all bands. Each band passes through the frozen
    Luminance Enhancer and the `255 - x` inversion on its own.
  - **Guide path:** the 1-band "original image" paths (the attention `x_ori / 255` in down1 / down2, and the three
    SharpConnect branches) get a guide band, the band-mean grey `floor((R+G+B)/3)` (= variant 1), enhanced and
    inverted the same way. NIR enters only through the first conv.
  - **Initialisation:** `inflate_input_weights(state_dict, n)` turns any 1-band start (a fresh v19-recipe init, v12
    or v19) into n-band weights. The first-conv kernel w becomes w/3 on each of R, G, B and 0 on NIR; everything else
    is copied.
  - With `n_channels=1` the forward pass is unchanged: bit-identical to the previous code with v19 weights.
  - The fixed SharpConnect kernels are now `.clone()`d. Before, they were expanded views, and loading a state dict
    into a fresh CPU model failed; on the GPU, `.cuda()` already made copies. The values are unchanged.
  - **`tests/test_model_channels.py`: 4 tests pass.** With R = G = B (and any NIR), the RGB and RGBI models match the
    1-band model at initialisation. Max probability difference: 8.5e-7 from a fresh init, 1.4e-6 from v19 weights
    (TF32 off; with TF32 on, about 2.5e-4, rounding only). The class maps agree wherever the classes are not tied.
- **Not done (outside this step):**
  - No training script uses `Paper3Dataset` or `n_channels` yet, and nothing was trained.
  - `RandomScratch` fails on images below about 100 px (its crop height rounds to 0). This was already so, and does
    not matter at 1000 px.

## Copy to Arrhenius (not run)

**1. Home PC: log in to the cluster** (password and code), so the copy can use the open connection. Leave it open.

```bash
ssh arr
```

**2. Home PC, second window: create the target folder.**

```bash
ssh arr 'mkdir -p /nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet/data/processed/paper3_rgbi'
```

**3. Copy (directory sync).** Paths stay relative (`malmo/`, `gtb/`, `sth/`). It can be restarted, and only missing
or changed files are sent. There is no `--delete`.

```bash
cd ~/bw_treenet/data/processed && rsync -a --partial --info=progress2 paper3_rgbi/ arr:/nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet/data/processed/paper3_rgbi/
```

**4. Check that the copy is complete.** This is a checksum dry run. It should list no `.tif` files.

```bash
cd ~/bw_treenet/data/processed && rsync -anci paper3_rgbi/ arr:/nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet/data/processed/paper3_rgbi/ | grep -c '\.tif'
```

**5. Optional, cluster login node, once this branch is pushed and pulled:**

```bash
cd /nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet/data/processed && sha256sum -c --quiet ../../results/paper3/rgbi_tiles_sha256.txt && echo all 4461 OK
```

About 11.2 GB. The cluster project had about 179 GB free at the last check.
