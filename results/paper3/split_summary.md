# Paper 3 split v1

Made by `scripts/59_paper3_make_split.py` from `results/paper3/tile_stats.csv` (`scripts/58_paper3_tile_stats.py`).
File: `data/splits/paper3_split_v1.csv`. Block = 5 km map sheet. All numbers below are printed by the script.

## Size

| city | train | test | excluded | test share of usable | test share of all |
|---|---|---|---|---|---|
| malmo | 436 | 97 | 64 | 18.2 % | 16.2 % |
| gtb | 2016 | 477 | 214 | 19.1 % | 17.6 % |
| sth | 926 | 193 | 38 | 17.2 % | 16.7 % |
| all | 3378 | 767 | 316 | 18.5 % | 17.2 % |

Test sheets:

| city | test sheets | share of usable tiles | sheet sets compared |
|---|---|---|---|
| malmo | 615_36_55, 615_38_50, 616_36_05, 616_37_50 | 18.2 % | 23 |
| gtb | 639_30_55, 640_31_55, 640_32_00, 640_32_05, 641_31_05 | 19.1 % | 7468 |
| sth | 657_67_55, 657_68_00, 658_66_50, 658_68_00, 658_68_50 | 17.2 % | 3660 |

- Gothenburg has every 2016 location again in 2024. The test set is 767 tiles on 558 different locations.
- 266 train tiles touch a test tile at a sheet edge. They share no pixels; there is no buffer between train and test.

## Excluded tiles (neither train nor test; reasons in `results/paper3/split_excluded.csv`)

| reason | tiles |
|---|---|
| benchmark / validation area | 37 |
| label gap only | 279 |

- Benchmark / validation areas: Malmö 1970 benchmark (9 tiles); Malmö 1959 validation clip; Stockholm 1970 benchmark clip; Gothenburg 1970 held-out tiles; Gothenburg 1970 fine-tuning validation. No sheet that contains one of them is a test sheet.
- Label gap: outside the label product canopy is labelled 0 although it was never mapped. Gothenburg and Stockholm
  labels end 1 km outside the tätort, Malmö's at the municipal boundary. Rule: > 5 % of the tile outside the
  product, or an NMD-forest patch of >= 1 ha without any label canopy.

## Stratum mix, % (train | test)

| stratum | malmo train | malmo test | gtb train | gtb test | sth train | sth test | all train | all test |
|---|---|---|---|---|---|---|---|---|
| canopy | 11.3 | 11.1 | 37.0 | 36.8 | 29.6 | 29.3 | 31.6 | 31.6 |
| closed-stand canopy | 1.4 | 2.5 | 25.2 | 26.2 | 13.1 | 13.9 | 18.8 | 20.2 |
| open-grown canopy | 6.2 | 5.2 | 4.0 | 4.2 | 6.1 | 6.3 | 4.9 | 4.9 |
| grass (NMD) | 15.6 | 19.9 | 11.1 | 11.0 | 8.5 | 8.3 | 10.9 | 11.5 |
| built-up (NMD) | 35.1 | 26.2 | 27.8 | 30.0 | 31.7 | 32.0 | 29.7 | 30.0 |
| forest (NMD) | 14.0 | 11.4 | 42.7 | 42.1 | 36.8 | 37.1 | 37.6 | 37.0 |
| arable (NMD) | 22.2 | 19.1 | 2.4 | 3.3 | 1.0 | 2.0 | 4.4 | 5.0 |
| closed-stand tiles | 0.2 | 1.0 | 34.9 | 36.5 | 14.5 | 14.5 | 24.8 | 26.5 |
| lawn-heavy urban tiles | 30.2 | 32.0 | 15.9 | 15.9 | 9.7 | 9.8 | 15.9 | 16.4 |
| canopy p10 / p50 / p90 | 2 / 11 / 22 | 2 / 9 / 24 | 8 / 33 / 72 | 6 / 30 / 79 | 10 / 27 / 53 | 10 / 24 / 58 | 6 / 27 / 66 | 5 / 24 / 73 |

- Closed-stand canopy: canopy share within 50 m >= 60 %; open-grown: < 30 %. Both are % of tile area.
- Closed-stand tile: >= 30 % of the tile is closed-stand canopy (203 in test). Lawn-heavy urban tile: NMD grass >= 15 %
  and built-up >= 20 % (126 in test).
- NMD shares are missing for 50 Malmö tiles south of the NMD clip (N < 6155000); their sheets cannot be test sheets.

## Flight per split

| source | flight year | train | test | excluded |
|---|---|---|---|---|
| gtb | 2024 | 1170 | 268 | 157 |
| gtb_2016 | 2016 | 846 | 209 | 57 |
| malmo | 2024 | 436 | 97 | 64 |
| sth | 2011 | 428 | 97 | 20 |
| sth | 2017 | 498 | 96 | 18 |
