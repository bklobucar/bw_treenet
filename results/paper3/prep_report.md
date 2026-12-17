# Paper 3 preparation report

17 December 2026. Nothing was trained, deleted or downloaded.

## Summary

| Point | Status |
|---|---|
| 1 Greyscale | Solved: **plain band mean, not BT.601** |
| 2 RGB / NIR | **Missing on the cluster for all 4,461 tiles.** Blocks the experiment |
| 3 Strata | Defined; lawn and shadow need the RGB / NIR first |
| 4 Split | Done. Use v2: 3,025 train, 353 val, 767 test, 316 excluded |

**New problem: some labels are incomplete.** Labels stop at a coverage edge, and forest beyond it is labelled "no canopy"
(point 4).

## 1. Greyscale conversion

- **Formula:** `((r + g + b) / 3.0).astype(np.uint8)`: equal weights, decimals cut off.
- **Where:** `scripts/07_prepare_tiles_all_cities.py:136` (Gothenburg, Stockholm); `scripts/03_prepare_training_tiles.py:75`
  (the Malmö version, same formula). Unchanged in every git version.
- **Output:** 8-bit, one band, 0.5 m. Values found: 1-255. No stretching or normalisation. Resampling to 0.5 m is
  nearest neighbour (the GDAL default), done per band before the mean.
- **Evidence from the tiles:**
  - Stockholm 2011: all 545 tiles are pixel-identical to the 2011 sheets that `36` built with the same band mean.
  - Gothenburg 2016: weights fitted against RGB thumbnails are 0.35 / 0.33 / 0.32. Error: 0.9 grey levels for the
    band mean, 2.9 for BT.601. So these tiles are RGB, although their source folder was called `IRF_latest_gtb`.
  - Malmö 2024, Gothenburg 2024 and Stockholm 2017: from the code only.
- The BT.601 comparison you asked for on 5 tiles was not possible, because the RGB is not here.

## 2. Original RGB and NIR

The folders the tiles were cut from exist but are empty (`malmo/rgbi_latest`, `gtb/rgbi_latest/rgbi_latest`,
`gtb/IRF_latest_gtb`, `sth/rgb_latest_sth`, all under `data/raw/`). So **no tile can be cut in RGB today**.

What is needed, from the Lantmäteriet catalogue answers saved by `32` (not from the files themselves):

| Tiles | Collection | Flight dates | Resolution | RGB files | NIR |
|---|---|---|---|---|---|
| Malmö, 597 | `orto-a2-2024` | 2024-05-21 to 07-21 | 0.16 m | 37, 24.0 GB | 4th band, same file |
| Gothenburg, 1,595 | `orto-g2-2024` | 2024-05-18 | 0.16 m | 83, 57.5 GB | 4th band, same file |
| Gothenburg, 1,112 | `orto-g2-2016` | 2016-05-12 | 0.25 m | 52, 11.3 GB | separate infrared files, 11.7 GB |
| Stockholm, 545 | `orto-o2-2011` | 2011-06-04 to 06-29 | 0.5 m | 15, 3.7 GB | separate infrared files, 3.8 GB |
| Stockholm, 612 | `orto-o2-2017` | 2017-05-27 to 07-06 | 0.25 m | 34, 7.7 GB | separate infrared files, 8.1 GB |

- **Total:** about 104 GB for RGB and 24 GB more for the separate infrared files.
- **Coverage:** 4,385 of 4,461 tiles are inside files in the saved catalogue answers. The other 76 (17 Malmö, 59
  Gothenburg 2024) lie in 13 edge cells that `32` never searched. They need a new catalogue search; they are not
  known to be missing.
- **Not checked, because the files are not here:** CRS, data type and band order. Check them on the first file.
- Stockholm is exactly two flights: 2011 in the southern half of each 5 km sheet, 2017 in the northern half.
- The Paper 2 notes say one Malmö tile came from a 2022 flight. I could not tell which.
- **Your home PC may have some of it.** The notes say the Gothenburg folder there holds Stockholm 2023 by mistake and
  the 2016 files are gone, so expect to fetch Gothenburg again.
- Scripts 28-30 repair old film sheets. `36` is the one that downloads, but it makes greyscale and deletes the RGB
  unless run with `--keep-raw`.

## 3. Strata

Definitions: `results/paper3/strata_definitions.md`. Functions: `scripts/paper3_strata.py` (not run on the tiles).

- **Lawn:** NMD2023 (10 m) is here and good enough to check the split. For the paper I recommend a 0.5 m mask from NIR.
- **Shadow:** brightness threshold per flight plus a blue-tint test. Needs RGB.
- **Patch size:** < 25, 25-100, 100-500, > 500 m2.
- **Closed stand:** canopy share >= 60 % within 50 m; open / street trees < 30 %.

## 4. Test split

This section describes v1 (`data/splits/paper3_split_v1.csv`, `split_summary.md`). v2 has the same test set.

- Whole 5 km sheets: 4 in Malmö, 5 in Gothenburg, 5 in Stockholm. The test set is 18.5 % of the usable tiles.
- Train and test have nearly the same mix (canopy 31.6 % in both). The test set has 203 closed-stand tiles and 126
  lawn-heavy urban tiles. Malmö has almost no closed stands, so that result will rest on the other two cities.
- 37 tiles are excluded because they overlap earlier benchmark or validation areas.
- **279 tiles are excluded because the label is incomplete.** In Gothenburg and Stockholm the labels end 1 km outside
  the tätort: canopy share in forest falls from about 60 % to 1-4 % at that distance. In Malmö they end at the
  municipal boundary. These tiles were also in the training data of v12-v19, where they taught "forest = no canopy".
  That may add to the under-calling of closed stands in Paper 2; I have not tested it.

## Decisions (17 December)

1. Main greyscale is the band mean (variant 1). BT.601 is the alternative (variant 2). All five variants are listed in
   `strata_definitions.md`.
2. The 279 tiles with incomplete labels stay out of train, val and test. How to bring some back later:
   `label_mask_proposal.md`.
3. Validation sheets are set: `data/splits/paper3_split_v2.csv`, details in `split_summary_v2.md`. v1 is unchanged.
4. All variants train from scratch.

## Split v2

| | train | val | test | excluded |
|---|---|---|---|---|
| Malmö | 337 | 99 | 97 | 64 |
| Gothenburg | 1,853 | 163 | 477 | 214 |
| Stockholm | 835 | 91 | 193 | 38 |
| All | 3,025 | 353 | 767 | 316 |

- Val is 10.4 % of the v1 training tiles, in whole sheets, with no benchmark or validation areas from earlier work.
- **Malmö is an exception:** val takes 23 % of its training tiles. It has only five possible sheets, and the only set near
  10 % was mostly farmland.
- Val has more farmland than train (11 % against 4 %) and fewer closed-stand tiles (21 % against 25 %), because Malmö
  weighs more in it. Use val for early stopping only, not as a result.

## Before training

- Get the RGB and NIR: commands in `home_pc_commands.md`, full list in `source_files_needed.csv`.
- Edge tiles: 13 catalogue searches in `edge_tile_searches.md`. 46 of the 76 tiles are used in v2, in 8 of the 13 cells.
- **The current augmentations work on one band only.** Flip, blur, distortion and roll read `image[0]`, so they would drop
  all other bands of RGB and RGBI. They must be rewritten before variants 3 and 4 can be trained.
- The model takes one band. RGB and RGBI need a changed input layer, and the frozen luminance enhancer needs a decision
  (recommendation: leave it out in all variants, so they stay comparable).
- **Gothenburg twice:** 209 test locations appear in both 2016 and 2024. Count locations, not tiles, for uncertainty.
- **Flight dates:** Gothenburg 2016-05-12 and 2024-05-18 are "marginal" in your own leaf-on screening. Describe them that
  way.

## Jobs

No GPU jobs were run (0 GPU-hours). The checks used the login node's own Python (numpy, scipy, shapely, Pillow; no GDAL
or rasterio), at low priority. The tile statistics take about 30 seconds. One check of mine was too slow and was
stopped after 8 minutes; a faster version replaced it.
