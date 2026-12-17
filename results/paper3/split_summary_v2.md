# Paper 3 split v2 (train / val / test)

Made by `scripts/60_paper3_make_split_v2.py`. File: `data/splits/paper3_split_v2.csv`. Use v2 for training; v1 is
unchanged. v2 has the same test and excluded tiles as v1. Only some v1 training sheets became validation.

## Size

| city | train | val | test | excluded | val share of v1 train |
|---|---|---|---|---|---|
| malmo | 337 | 99 | 97 | 64 | 22.7 % |
| gtb | 1853 | 163 | 477 | 214 | 8.1 % |
| sth | 835 | 91 | 193 | 38 | 9.8 % |
| all | 3025 | 353 | 767 | 316 | 10.4 % |

Validation sheets (whole 5 km sheets; none touches a benchmark or validation area):

| city | val sheets | share of v1 train tiles | sheet sets compared |
|---|---|---|---|
| malmo | 615_37_50, 616_37_55 | 22.7 % | 3 |
| gtb | 639_31_00, 641_32_00, 641_32_05 | 8.1 % | 800 |
| sth | 657_66_00, 657_66_05, 657_66_50, 657_67_05 | 9.8 % | 100 |

- Rules as for the test sheets: closest stratum mix, and at least the train share of closed-stand and lawn-heavy tiles.
- Malmö has only five possible sheets, so it has two exceptions. Its share may reach 25 % (the only set within 8-13 %
  is mostly farmland), and the closed-stand rule is dropped (the training side has one such tile).
- 353 val tiles on 323 locations (Gothenburg 2016 and 2024 repeat the same places).
- `excluded` tiles stay in the file so that it lists all 4,461. Training code must use `train`, `val` and `test` only.

## Stratum mix, %

| stratum | malmo train | malmo val | malmo test | gtb train | gtb val | gtb test | sth train | sth val | sth test | all train | all val | all test |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| canopy | 12.2 | 8.6 | 11.1 | 36.9 | 37.8 | 36.8 | 29.4 | 31.3 | 29.3 | 32.1 | 27.9 | 31.6 |
| closed-stand canopy | 1.5 | 1.0 | 2.5 | 25.1 | 26.1 | 26.2 | 12.9 | 15.2 | 13.9 | 19.1 | 16.2 | 20.2 |
| open-grown canopy | 6.8 | 4.3 | 5.2 | 4.0 | 4.1 | 4.2 | 6.0 | 6.4 | 6.3 | 4.9 | 4.7 | 4.9 |
| grass (NMD) | 15.8 | 15.2 | 19.9 | 11.2 | 10.0 | 11.0 | 8.5 | 8.4 | 8.3 | 10.9 | 11.0 | 11.5 |
| built-up (NMD) | 37.1 | 29.3 | 26.2 | 28.5 | 20.0 | 30.0 | 32.3 | 26.0 | 32.0 | 30.4 | 24.2 | 30.0 |
| forest (NMD) | 15.5 | 9.5 | 11.4 | 42.5 | 44.4 | 42.1 | 36.5 | 38.8 | 37.1 | 38.1 | 33.2 | 37.0 |
| arable (NMD) | 18.1 | 34.5 | 19.1 | 2.4 | 2.4 | 3.3 | 1.0 | 0.9 | 2.0 | 3.6 | 11.1 | 5.0 |
| closed-stand tiles | 0.3 | 0.0 | 1.0 | 34.8 | 36.2 | 36.5 | 14.4 | 15.4 | 14.5 | 25.3 | 20.7 | 26.5 |
| lawn-heavy urban tiles | 28.2 | 36.4 | 32.0 | 15.4 | 21.5 | 15.9 | 9.6 | 11.0 | 9.8 | 15.1 | 22.9 | 16.4 |
| closed-stand tiles, number | 1 | 0 | 1 | 645 | 59 | 174 | 120 | 14 | 28 | 766 | 73 | 203 |
| lawn-heavy urban tiles, number | 84 | 36 | 31 | 286 | 35 | 76 | 80 | 10 | 19 | 450 | 81 | 126 |

Definitions are in `results/paper3/split_summary.md`.
