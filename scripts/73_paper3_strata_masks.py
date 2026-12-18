#!/usr/bin/env python3
"""73_paper3_strata_masks.py -- stratum masks for Paper 3 evaluation tiles (results/paper3/strata_definitions.md).

One uint8 bit mask per tile, on the tile's 0.5 m grid, made once and used unchanged for every input variant:
    data/processed/paper3_strata/<city>/<tile>.tif     (georeferenced like the grey tile)
bit   1  closed stand          stand_class == 3   (label canopy share >= 60 % within 50 m)
bit   2  intermediate          stand_class == 2   (30-60 %)
bit   4  open / street trees   stand_class == 1   (< 30 %)
bit   8  lawn / low vegetation NDVI >= 0.3, label not canopy (0), NMD not arable (3), water (61, 62) or wetland (2xx)
bit  16  lawn zone             lawn, plus label canopy within 5 m of lawn ("canopy next to lawn")
bit  32  shadow                --shadow-rule nir (default): V = max(R,G,B) and NIR, each 3x3 mean, both at or below
                               the flight's thresholds (V: Otsu of the dark mode, i.e. Otsu on the V values below the
                               whole-tile Otsu; NIR: Otsu), not NMD water, patches >= 4 m2.
                               --shadow-rule rgb: the strata_definitions.md rule (V <= Otsu, B >= R, B >= G - 5).
                               On the test tiles the rgb rule flags 65-85 % of label canopy as shadow in Malmo 2024,
                               Gothenburg 2024 and Stockholm 2017 (it cannot tell dark canopy from shade under these
                               flights' bluish colour balance, and whole-tile Otsu splits dark from bright surfaces);
                               the nir rule flags 10-49 % and mainly building shadows and shaded gaps.
bit  64  NMD water             (61, 62)
bit 128  NMD missing           tile (partly) outside the NMD raster; lawn there uses NDVI and label only
Shadow thresholds: from the pooled V (and NIR) of up to --otsu-tiles training tiles per flight (every 4th pixel),
written to results/paper3/shadow_thresholds.json and reused when present. PROVISIONAL: the 60-point check per flight
in strata_definitions.md has not been done (the nir rule still flags some dark conifer canopy), and the NDVI 0.3
threshold is the starting value.

Needs GDAL, numpy, scipy, the RGBI tiles, labels and data/ext/nmd2023/nmd2023_<city>.tif (bwtreenet env here; the gis
env on the cluster if it has scipy). Resumable (existing masks are kept unless --overwrite).
    python scripts/73_paper3_strata_masks.py --split test --workers 8
"""
import argparse, csv, json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from osgeo import gdal

gdal.UseExceptions(); gdal.PushErrorHandler("CPLQuietErrorHandler")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from paper3_strata import stand_class, shadow_mask, otsu, near                 # noqa: E402
from scipy.ndimage import uniform_filter, label as cc_label                     # noqa: E402

RGBI = os.path.join(ROOT, "data/processed/paper3_rgbi")
OUT = os.path.join(ROOT, "data/processed/paper3_strata")
THR = os.path.join(ROOT, "results/paper3/shadow_thresholds.json")
BITS = dict(closed=1, intermediate=2, open=4, lawn=8, lawn_zone=16, shadow=32, water=64, nmd_missing=128)
NDVI_MIN, LAWN_NEAR_M = 0.3, 5.0


def read_rgbi(city, tid):
    return gdal.Open(os.path.join(RGBI, city, tid + ".tif")).ReadAsArray()


def read_label(city, tid):
    lab = gdal.Open(os.path.join(ROOT, "data/processed", city, "tiles/labels", tid + ".tif")).ReadAsArray()
    lab = np.squeeze(lab).copy(); lab[(lab > 1) & (lab != 255)] = 1
    return lab


def nmd_window(city, gt, shape):
    """NMD class per 0.5 m pixel (10 m cells repeated); 0 where outside the NMD raster."""
    ds = gdal.Open(os.path.join(ROOT, f"data/ext/nmd2023/nmd2023_{city}.tif")); ng = ds.GetGeoTransform()
    f = int(round(ng[1] / abs(gt[1])))
    c0, r0 = (gt[0] - ng[0]) / ng[1], (ng[3] - gt[3]) / -ng[5]
    if abs(c0 - round(c0)) > 1e-6 or abs(r0 - round(r0)) > 1e-6:
        raise RuntimeError("tile not aligned to the NMD 10 m grid")
    c0, r0 = int(round(c0)), int(round(r0)); nc, nr = shape[1] // f, shape[0] // f
    out = np.zeros((nr, nc), np.uint16)
    cs, rs = max(c0, 0), max(r0, 0); ce, re = min(c0 + nc, ds.RasterXSize), min(r0 + nr, ds.RasterYSize)
    if ce > cs and re > rs:
        out[rs - r0:re - r0, cs - c0:ce - c0] = ds.ReadAsArray(cs, rs, ce - cs, re - rs)
    return np.kron(out, np.ones((f, f), np.uint16))


def shadow_nir(a, t_v, t_nir, water, min_m2=4.0, res=0.5):
    v = uniform_filter(a[:3].max(0).astype(np.float32), 3); n = uniform_filter(a[3].astype(np.float32), 3)
    m = (v <= t_v) & (n <= t_nir) & ~water
    lb, k = cc_label(m)
    keep = np.bincount(lb.ravel(), minlength=k + 1) * res**2 >= min_m2; keep[0] = False
    return keep[lb]


def thresholds(rows, n_tiles):
    if os.path.exists(THR):
        return json.load(open(THR))["threshold"]
    by = defaultdict(list)
    for r in rows:
        if r["split"] == "train":
            by[r["flight"]].append(r)
    thr, used = {}, {}
    for f, rs in sorted(by.items()):
        pick = [rs[i] for i in np.linspace(0, len(rs) - 1, min(n_tiles, len(rs))).astype(int)]
        A = [read_rgbi(r["city"], r["tile_id"])[:, ::4, ::4] for r in pick]
        v = np.concatenate([x[:3].max(0).ravel() for x in A]); n = np.concatenate([x[3].ravel() for x in A])
        t = otsu(v)
        thr[f] = dict(v_otsu=t, v_dark=otsu(v[v <= t]), nir=otsu(n)); used[f] = len(pick)
        print(f"shadow thresholds {f}: {thr[f]} ({len(pick)} training tiles)")
    json.dump(dict(threshold=thr, training_tiles=used,
                   method="pooled V = max(R,G,B) and NIR, every 4th pixel; v_otsu = Otsu (rgb rule), "
                          "v_dark = Otsu of V <= v_otsu, nir = Otsu of NIR (nir rule)",
                   status="provisional: 60-point check per flight not done"), open(THR, "w"), indent=1)
    return thr


def make(job):
    r, thr, overwrite, rule = job
    city, tid = r["city"], r["tile_id"]
    out = os.path.join(OUT, city, tid + ".tif")
    if os.path.exists(out) and not overwrite:
        return tid, "kept"
    g = gdal.Open(os.path.join(ROOT, "data/processed", city, "tiles/images", tid + ".tif"))
    a = read_rgbi(city, tid).astype(np.float32); lab = read_label(city, tid)
    nmd = nmd_window(city, g.GetGeoTransform(), lab.shape)
    water = np.isin(nmd, (61, 62)); missing = nmd == 0
    r_, nir = a[0], a[3]
    ndvi = (nir - r_) / np.maximum(nir + r_, 1.0)
    lawn = (ndvi >= NDVI_MIN) & (lab == 0) & ~water & (nmd != 3) & ~((nmd >= 200) & (nmd < 300))
    zone = lawn | ((lab == 1) & near(lawn, LAWN_NEAR_M))
    st = stand_class(lab)
    t = thr[r["flight"]]
    sh = (shadow_nir(a, t["v_dark"], t["nir"], water) if rule == "nir"
          else shadow_mask(a[:3].astype(np.uint8), t["v_otsu"], water=water))
    m = np.zeros(lab.shape, np.uint8)
    for bit, mask in ((1, st == 3), (2, st == 2), (4, st == 1), (8, lawn), (16, zone), (32, sh), (64, water),
                      (128, missing)):
        m[mask] |= bit
    os.makedirs(os.path.dirname(out), exist_ok=True)
    ds = gdal.GetDriverByName("GTiff").Create(out + ".part", m.shape[1], m.shape[0], 1, gdal.GDT_Byte,
                                              ["COMPRESS=DEFLATE", "TILED=YES"])
    ds.SetGeoTransform(g.GetGeoTransform()); ds.SetProjection(g.GetProjection())
    ds.GetRasterBand(1).WriteArray(m); ds.GetRasterBand(1).SetDescription(json.dumps(BITS)); ds = None
    os.replace(out + ".part", out)
    return tid, "made"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", help="split v3 subset to make masks for: test, val or both (val,test)")
    ap.add_argument("--split-csv", default=os.path.join(ROOT, "data/splits/paper3_split_v3.csv"))
    ap.add_argument("--otsu-tiles", type=int, default=60)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--shadow-rule", choices=["nir", "rgb"], default="nir")
    a = ap.parse_args()
    flight = {r["tile_id"]: r["flight"] for r in csv.DictReader(open(os.path.join(ROOT, "results/paper3/rgbi_source_map.csv")))}
    rows = [dict(r, flight=flight[r["tile_id"]]) for r in csv.DictReader(open(a.split_csv))]
    thr = thresholds(rows, a.otsu_tiles)
    want = set(a.split.split(","))
    todo = [r for r in rows if r["split"] in want]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(make, [(r, thr, a.overwrite, a.shadow_rule) for r in todo], chunksize=4))
    print(f"{len(todo)} tiles ({a.split}): {sum(s == 'made' for _, s in res)} made, "
          f"{sum(s == 'kept' for _, s in res)} kept -> {OUT}")


if __name__ == "__main__":
    main()
