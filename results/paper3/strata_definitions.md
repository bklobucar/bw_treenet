# Paper 3: input variants and strata

## Input variants (decided 17 Dec 2026)

| No. | Variant | Bands | Definition |
|---|---|---|---|
| 1 | Greyscale, main | 1 | band mean, `floor((R + G + B) / 3)`; same as production and the existing tiles |
| 2 | Greyscale, alternative | 1 | BT.601, `floor(0.299 R + 0.587 G + 0.114 B)` |
| 3 | RGB | 3 | R, G, B |
| 4 | RGBI | 4 | R, G, B + near-infrared |
| 5 | Film-degraded greyscale | 1 | variant 1 + synthetic film degradation (`scripts/historical_degradation.py`) |

- All five are cut from the same 0.5 m RGB / NIR tiles (nearest neighbour), so only the bands differ. Output is 8-bit.
- **Source check:** variant 1 from the new RGB must equal the stored grey tile pixel for pixel. If not, the source file
  is the wrong one.
- All variants train from scratch, on split v2, with 3 seeds each.
- Variant 5 in val and test needs fixed random numbers per tile, so every seed is scored on the same images.

## Strata

Status: proposal, 17 Dec 2026. The functions are in `scripts/paper3_strata.py`. They have been tested on synthetic
arrays only, not run on the tiles. Every mask is made once per tile on the 0.5 m grid and reused for all input
variants, so differences between variants cannot come from the strata.

**First: where the label is valid.** Outside the label product, canopy is labelled 0 although it was never mapped. Gothenburg and Stockholm: > 1000 m from the tätort. Malmö: outside the municipality. Splits v1
and v2 leave out the 279 worst tiles. `label_mask_proposal.md` describes how to mask the zone with 255 later.

### a) Lawn / grass

- **On the cluster:** NMD2023 v2.1, 10 m, all three cities (`data/ext/nmd2023/`). Grass = codes 4231, 4232, 4233.
  It misses 50 Malmö tiles south of N 6155000. No Urban Atlas and no Lantmäteriet land cover were found.
- **Limit:** 10 m is too coarse for small lawns and for the canopy/lawn edge. Use it for tile-level checks only.
- **Proposed for the paper:** low vegetation at 0.5 m = NDVI >= 0.3, label not canopy, NMD not arable, water or
  wetland. It needs the NIR band (prep report, point 2). It also includes shrubs < 3 m, so call it "lawn / low
  vegetation". The NDVI threshold is a starting value, to be set per flight on training tiles.
- **"Canopy next to lawn":** canopy pixels within 5 m of this mask; for false positives, the lawn pixels themselves.

### b) Shadow

- **Rule:** V = max(R, G, B), smoothed 3 x 3, is at or below the flight's threshold, and B >= R and B >= G - 5.
  Shade is lit by blue sky; dark conifers stay greenish. NMD water and patches < 4 m2 are removed.
- **Threshold:** Otsu on the pooled V values of the *training* tiles, one per flight (Malmö 2024, Gothenburg 2016 and
  2024, Stockholm 2011 and 2017). Stockholm 2017 is much darker than 2011, so one common threshold would fail.
- **Check:** 60 random points per flight, half inside and half outside the mask, judged on the RGB without seeing the
  mask. Accept at precision and recall >= 0.85. Also report results with the threshold at +/- 15 %.
- Needs RGB, so it cannot be computed yet. Report canopy in shadow and non-canopy in shadow separately.

### c) Patch size

- 8-connected label patches: **< 25, 25-100, 100-500, > 500 m2** (`patch_size_classes`).
- These are patches, not crowns: touching crowns merge, so > 500 m2 mostly means stands. Write "patch size".
- Patches cut by the tile edge have unknown size. Leave them out of the three smaller classes.
- Report recall per class. Precision per class needs the same classes on the predicted patches.

### d) Closed stand vs open / street trees

- Canopy share of the label within a 50 m radius (`stand_class`):
  **closed >= 60 %, intermediate 30-60 %, open / street trees < 30 %.**
- Defined for every pixel, so false positives are stratified too. At tile edges only the part inside the tile counts.
- Sensitivity: repeat with 50 % and 70 % for the closed limit.
- The splits use the same rule at tile level: a closed-stand tile has >= 30 % of its area as closed-stand canopy.
