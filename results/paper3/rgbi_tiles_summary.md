# Paper 3 RGBI tiles: verification summary

Made by `scripts/68_paper3_cut_rgbi.py` on 2026-12-18 08:34. Per-tile results: `results/paper3/rgbi_tiles_check.csv`.

- **Grey identity: 4461 / 4461 tiles identical** (floor((R+G+B)/3) of the written tile vs the stored grey tile, pixel for pixel).
- Grid (size, geotransform, CRS, Byte) equal to the grey tile: 4461 / 4461.
- NIR not empty / constant: 4461 / 4461.
- Total size: 11.17 GB (2.50 MB per tile).

| flight | tiles | status ok | grey identical | NIR ok | align ok | align weak | align offset |
|---|---|---|---|---|---|---|---|
| gtb2016 | 1112 | 1112 | 1112 | 1112 | 1112 | 0 | 0 |
| gtb2024 | 1595 | 1595 | 1595 | 1595 | 1595 | 0 | 0 |
| malmo2024 | 597 | 597 | 597 | 597 | 597 | 0 | 0 |
| sth2011 | 545 | 543 | 545 | 545 | 543 | 0 | 2 |
| sth2017 | 612 | 612 | 612 | 612 | 612 | 0 | 0 |

Status: {'ok': 4459, 'check': 2}.

Tiles not `ok` (first 50):

| tile | status | grey diff px | NIR std | align | NIR-grey offset (peak) | red-red offset (peak) | note |
|---|---|---|---|---|---|---|---|
| sth_664500_6581500 | check | 0 | 51.59 | offset | (0, 0) (0.196) | (-1, 0) (0.581) |  |
| sth_664500_6582000 | check | 0 | 44.23 | offset | (0, 0) (0.086) | (-3, -1) (0.486) |  |
