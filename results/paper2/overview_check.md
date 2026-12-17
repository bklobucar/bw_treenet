# Overview check for script 36 (Paper 2 digital eras)

2026-12-17. Script: `scripts/67_overview_check.py`. Raw outputs: `results/paper2/overview_check/<city>_<sheet>_<label>/` (grey sheets, v19 prob/canopy, `summary.json`).

## Question
`36_fetch_build_era.py` builds each ~2005/2010/2020 grey sheet with `gdalwarp -r near -tr 0.5 0.5` from Lantmäteriet catalogue files. These are COGs with internal overviews. Does gdalwarp read the averaged 0.5 m overview instead of nearest-sampling the full-resolution data, and does that change v19 canopy cover?

## Status
| Step | Status |
|---|---|
| 1. Download sources of one Gothenburg and one Stockholm ~2005 sheet | **Not done.** Needs the era list (`results/leafon_scan/final_era2005.txt`, cluster only) and your Geotorget login. Commands below. |
| 2. Build current vs `-ovr NONE`, pixel difference | Done on a **proxy** sheet. ~2005 sheets pending step 1. |
| 3. v19 on both, cover, woodedness bins, IoU | Done on the proxy sheet. |
| 4. Compare with the cluster-built ~2005 sheet | Not possible: no ~2005 raster on this PC. |

## Proxy result: Gothenburg 2016, sheet 639_32_50 (E 320–325 km, N 6395–6400 km)
- **Sources:** the 4 downloaded catalogue tiles `o639{50,75}_32{00,25}_25_fm16` (0.25 m RGB, 5 internal overviews each).
- **Method:** the grey sheet was built with 36's exact `gdalwarp` command and grey code. gdalwarp was GDAL 3.13.3 from the `gis56` env; the cluster `gis` env may run another GDAL version.

**Grey (10⁸ px)**

| Comparison | Mean abs diff | % identical | Max diff |
|---|---|---|---|
| 36 as is vs `-ovr 0` (forced first overview) | 0.000 | 100.00 % | 0 |
| 36 as is vs `-ovr NONE` (nearest from 0.25 m) | 5.80 | 12.28 % | 192 |

**36's current command uses the overviews.** Its output equals the forced-overview build exactly.

**v19 canopy** (production settings: tiling, threshold 0.6, tätort 2023 + hydro_v2 water mask; 13.1 km² valid)

| | 36 as is (overview) | `-ovr NONE` | Difference |
|---|---|---|---|
| Canopy cover | 29.69 % | 29.70 % | **−0.01 pp** |
| IoU of the two maps | | | 0.963 (pixel agreement 98.87 %) |

**By 250 m window woodedness** (185 windows ≥ 90 % valid; windows binned by the `-ovr NONE` prediction because no 2010 map is local)

| Cover bin | Windows | Area | 36 as is | `-ovr NONE` | Difference |
|---|---|---|---|---|---|
| 0–10 % | 41 | 22.0 % | 5.98 % | 5.96 % | +0.02 pp |
| 10–25 % | 57 | 30.9 % | 17.19 % | 17.18 % | +0.01 pp |
| 25–50 % | 62 | 33.5 % | 35.92 % | 35.95 % | −0.03 pp |
| 50–75 % | 13 | 7.1 % | 60.71 % | 60.72 % | −0.01 pp |
| 75–100 % | 12 | 6.5 % | 84.88 % | 84.98 % | −0.10 pp |

## Verdict (provisional)
On the proxy sheet, the overview issue is real at the pixel level: only 12 % of grey pixels match. But it does **not** change canopy cover: −0.01 pp overall and at most −0.10 pp in the densest windows, far below 1 pp. The disagreement (IoU 0.96) is crown-edge noise with no bias. So it cannot explain the ~2005 film→digital step.

**Caveat:** this is a 2016 sheet, not a ~2005 one. The ~2005 sources may differ in native resolution, overview layout or flight conditions. If a ~2005 source is natively 0.5 m, gdalwarp does not downsample and the overviews play no part. Steps 1, 2 and 4 on real ~2005 sheets would close this.

## To finish on real ~2005 sheets
1. On the cluster (you run this; read-only), find the list lines and log rows for the two sheets. For Stockholm, pick a closed-stand sheet, e.g. one from the top of `results/film_windows_sth_*`:
   ```bash
   cd /nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet
   grep -E "gtb 640_30_05|sth <STH_SHEET>" results/leafon_scan/final_era2005.txt
   grep -E "640_30_05|<STH_SHEET>" results/era_build/2005_log.csv
   ls data/raw/gtb/2005_OF_gray_gtb/640_30_05_* data/raw/sth/2005_OF_gray_sth/<STH_SHEET>_*
   ```
2. Copy to this PC: the list file, those two built sheets, and optionally the matching 2010 canopy maps for binning as in 40.
   ```bash
   # on this PC
   mkdir -p ~/bw_treenet/results/leafon_scan ~/bw_treenet/results/paper2/cluster_2005
   scp arr:/nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet/results/leafon_scan/final_era2005.txt ~/bw_treenet/results/leafon_scan/
   scp 'arr:/nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet/data/raw/gtb/2005_OF_gray_gtb/640_30_05_*.tif' ~/bw_treenet/results/paper2/cluster_2005/
   scp 'arr:/nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet/results/inference_v19/gtb_2010/640_30_05_*_canopy.tif' ~/bw_treenet/results/paper2/cluster_2005/
   # same for the Stockholm sheet
   ```
3. Download the sources with 36's own code; files are kept in `data/raw/overview_check/`. This needs your Geotorget login:
   ```bash
   cd ~/bw_treenet && conda activate bwtreenet
   read -p "Geotorget user: " GT_USER; read -s -p "Geotorget password: " GT_PASS; echo; export GT_USER GT_PASS
   python scripts/67_overview_check.py fetch --city gtb --sheet 640_30_05 --list results/leafon_scan/final_era2005.txt
   python scripts/67_overview_check.py fetch --city sth --sheet <STH_SHEET> --list results/leafon_scan/final_era2005.txt
   unset GT_PASS
   ```
4. Then I run `67 ... all --label 2005 --cluster <built sheet> --bin-map <2010 canopy> --tatort ~/bwtreenet_usb/vectors/Tatorter_2023.gpkg` for each sheet and update this file.
