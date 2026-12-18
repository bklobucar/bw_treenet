# Paper 3 split v3 (train / val / test)

Made by `scripts/70_paper3_make_split_v3.py`. File: `data/splits/paper3_split_v3.csv`. **Use v3 for training**; v1 and v2 are unchanged.

v3 = v2 with six Stockholm 2011 tiles marked `excluded` (reason `nir_seam`): x = 664500, the east edge of sheets
658_66_00 and 658_66_50 (2011 flight), where the infrared mosaic comes from other imagery than the RGB
(`rgbi_tiles_report.md`). They are dropped from every input variant (paired design).

| tile | v2 split | block |
|---|---|---|
| sth_664500_6580500 | train | 658_66_00 |
| sth_664500_6581000 | train | 658_66_00 |
| sth_664500_6581500 | train | 658_66_00 |
| sth_664500_6582000 | train | 658_66_00 |
| sth_664500_6582500 | train | 658_66_00 |
| sth_664500_6586500 | test | 658_66_50 |

Five tiles are on sheet 658_66_00; sth_664500_6586500 is on the sheet north of it, 658_66_50, at the same
x = 664500 east sheet edge (2 offset blocks of 16 in script 69).

| city | train v2 | train v3 | val v2 | val v3 | test v2 | test v3 | excluded v2 | excluded v3 |
|---|---|---|---|---|---|---|---|---|
| malmo | 337 | 337 | 99 | 99 | 97 | 97 | 64 | 64 |
| gtb | 1853 | 1853 | 163 | 163 | 477 | 477 | 214 | 214 |
| sth | 835 | 830 | 91 | 91 | 193 | 192 | 38 | 44 |
| all | 3025 | 3020 | 353 | 353 | 767 | 766 | 316 | 322 |

Exclusion reasons in v3: Gothenburg 1970 fine-tuning validation 18, Gothenburg 1970 held-out tiles 4, Malmö 1959 validation clip 8, Malmö 1970 benchmark (9 tiles) 2, Malmö 1970 benchmark (9 tiles); Malmö 1959 validation clip 1, Stockholm 1970 benchmark clip 4, label_gap 279, nir_seam 6.
