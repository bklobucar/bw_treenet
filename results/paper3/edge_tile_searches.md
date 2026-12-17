# Catalogue searches still needed for the edge tiles

Made by `scripts/61_paper3_source_files.py`. **No search has been sent and nothing was downloaded.**

76 modern tiles lie in 13 cells of 2.5 x 2.5 km that script `32` never searched. 46 of them are used in split v2;
the other 30 are excluded, so cells with 0 used tiles can wait. Each cell should be one 2024 file (0.16 m, RGB + NIR).

| no. | collection | sheet | E (m) | N (m) | tiles | of these in v2 train/val/test | expected file |
|---|---|---|---|---|---|---|---|
| 1 | orto-a2-2024 | 615_38_00 | 380000-382500 | 6152500-6155000 | 2 | 0 | `o61525_3800_25_mr24` |
| 2 | orto-a2-2024 | 615_38_50 | 382500-385000 | 6157500-6160000 | 5 | 1 | `o61575_3825_25_mr24` |
| 3 | orto-a2-2024 | 616_38_00 | 382500-385000 | 6160000-6162500 | 7 | 3 | `o61600_3825_25_mr24` |
| 4 | orto-a2-2024 | 616_38_00 | 382500-385000 | 6162500-6165000 | 3 | 0 | `o61625_3825_25_mr24` |
| 5 | orto-g2-2024 | 641_31_05 | 317500-320000 | 6412500-6415000 | 3 | 1 | `o64125_3175_25_mr24` |
| 6 | orto-g2-2024 | 641_32_00 | 320000-322500 | 6412500-6415000 | 12 | 8 | `o64125_3200_25_mr24` |
| 7 | orto-g2-2024 | 641_32_00 | 322500-325000 | 6412500-6415000 | 15 | 14 | `o64125_3225_25_mr24` |
| 8 | orto-g2-2024 | 641_32_05 | 325000-327500 | 6412500-6415000 | 2 | 0 | `o64125_3250_25_mr24` |
| 9 | orto-g2-2024 | 639_33_00 | 332500-335000 | 6390000-6392500 | 5 | 3 | `o63900_3325_25_mr24` |
| 10 | orto-g2-2024 | 639_33_00 | 332500-335000 | 6392500-6395000 | 1 | 0 | `o63925_3325_25_mr24` |
| 11 | orto-g2-2024 | 639_33_50 | 332500-335000 | 6395000-6397500 | 8 | 6 | `o63950_3325_25_mr24` |
| 12 | orto-g2-2024 | 639_33_50 | 332500-335000 | 6397500-6400000 | 10 | 10 | `o63975_3325_25_mr24` |
| 13 | orto-g2-2024 | 640_33_00 | 332500-335000 | 6400000-6402500 | 3 | 0 | `o64000_3325_25_mr24` |

The expected names follow the pattern of all cached files from these two flights. Each search should confirm that the file
exists and give its size. The flight must be 2024: these tiles were cut from it.

## Searches

Public catalogue, no login. The answer is text (metadata), not imagery. Ignore neighbouring files in the answer.

```text
https://api.lantmateriet.se/stac-bild/v1/search?bbox=13.099804,55.504296,13.138819,55.526434&datetime=2024-01-01T00:00:00Z/2024-12-31T23:59:59Z&limit=200
https://api.lantmateriet.se/stac-bild/v1/search?bbox=13.137261,55.549808,13.176302,55.571934&datetime=2024-01-01T00:00:00Z/2024-12-31T23:59:59Z&limit=200
https://api.lantmateriet.se/stac-bild/v1/search?bbox=13.136198,55.572260,13.175261,55.594387&datetime=2024-01-01T00:00:00Z/2024-12-31T23:59:59Z&limit=200
https://api.lantmateriet.se/stac-bild/v1/search?bbox=13.135132,55.594712,13.174219,55.616839&datetime=2024-01-01T00:00:00Z/2024-12-31T23:59:59Z&limit=200
https://api.lantmateriet.se/stac-bild/v1/search?bbox=11.926467,57.817653,11.968641,57.840151&datetime=2024-01-01T00:00:00Z/2024-12-31T23:59:59Z&limit=200
https://api.lantmateriet.se/stac-bild/v1/search?bbox=11.968514,57.818664,12.010666,57.841150&datetime=2024-01-01T00:00:00Z/2024-12-31T23:59:59Z&limit=200
https://api.lantmateriet.se/stac-bild/v1/search?bbox=12.010563,57.819662,12.052693,57.842135&datetime=2024-01-01T00:00:00Z/2024-12-31T23:59:59Z&limit=200
https://api.lantmateriet.se/stac-bild/v1/search?bbox=12.052616,57.820645,12.094723,57.843106&datetime=2024-01-01T00:00:00Z/2024-12-31T23:59:59Z&limit=200
https://api.lantmateriet.se/stac-bild/v1/search?bbox=12.194477,57.621651,12.236271,57.644069&datetime=2024-01-01T00:00:00Z/2024-12-31T23:59:59Z&limit=200
https://api.lantmateriet.se/stac-bild/v1/search?bbox=12.192744,57.644081,12.234566,57.666499&datetime=2024-01-01T00:00:00Z/2024-12-31T23:59:59Z&limit=200
https://api.lantmateriet.se/stac-bild/v1/search?bbox=12.191009,57.666510,12.232857,57.688929&datetime=2024-01-01T00:00:00Z/2024-12-31T23:59:59Z&limit=200
https://api.lantmateriet.se/stac-bild/v1/search?bbox=12.189271,57.688940,12.231147,57.711359&datetime=2024-01-01T00:00:00Z/2024-12-31T23:59:59Z&limit=200
https://api.lantmateriet.se/stac-bild/v1/search?bbox=12.187531,57.711369,12.229433,57.733789&datetime=2024-01-01T00:00:00Z/2024-12-31T23:59:59Z&limit=200
```
