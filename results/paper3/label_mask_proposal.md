# Proposal: ignore the unlabelled zone instead of dropping the tiles

Proposal only, 17 Dec 2026. No code yet. Split v2 keeps all 279 incomplete tiles out.

## Problem

The label files use 0 for both "no canopy" and "never mapped". The model is then taught that mapped-looking forest is not
canopy. The fix is to write **255 (ignore)** where nothing was mapped.

## What it could bring back

- 184 of the 279 tiles lie on training sheets (or on sheets with no other usable tiles). The other 95 lie on val and test
  sheets and stay out, so val and test do not change.
- On average 29 % of these 184 tiles is unmapped. 131 of them are at least half mapped.
- They are mostly forest edges in Gothenburg, so they would add closed stands to training.

## How to find the unmapped zone (best source first)

1. **The original Boverket raster** (`tradtackning_binar3m.tif`, Gothenburg and Stockholm). It may have its own nodata
   value outside the mapped area, lost when the 0.5 m copy was made. It is not on the cluster; check the home PC
   (command in `home_pc_commands.md`). If it has one, that is the exact mask.
2. **The tätort outline Boverket used, plus 1000 m.** The 2023 outline is close but not identical: for 63 of the 184
   tiles it shows almost nothing unmapped, although >= 1 ha of forest has no label. An older SCB outline (2018 or 2020)
   should fit better. It would have to be downloaded.
3. **Malmö:** the municipal boundary, from DeSO 2025 (on the cluster).

I do not recommend using NMD forest without labels as the mask. It finds missing forest but not missing street trees,
and it would remove real clearings.

## Steps

1. Build one "mapped" mask per city. Shrink it by 10 m to be safe at the edge.
2. Write new label copies with 255 outside the mask to a new folder (`tiles_masked/labels`). Never change the originals.
3. Bring back a tile only if at least 50 % of it is mapped and the mapped part has at least 1 % canopy.
4. Save the result as split v3. Val and test rows stay as in v2.
5. Also apply the mask to the narrow unmapped strips in tiles already used (about 0.01 % of their area).

## Checks before use

- Canopy share in NMD forest, in 50 m steps from the mask edge: it must not drop inside the mask.
- No NMD-forest patch >= 1 ha without labels inside the mask. Look at every exception.
- Look at 20 tiles by eye, 10 of them from the 63 difficult ones.
- The loader, the loss and the validation score already skip 255. Test that the augmentations keep it as 255 and never
  mix it with 0 or 1 (nearest-neighbour for labels).

## Effect on the paper

All variants must use the same split. Either all runs use v2 or all use v3. I suggest v2 for the main results, and v3 only
if closed stands turn out to be short of training data.
