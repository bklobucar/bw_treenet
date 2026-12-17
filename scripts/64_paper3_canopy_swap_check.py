#!/usr/bin/env python3
"""64_paper3_canopy_swap_check.py -- does each city's raw Boverket canopy raster match its processed 0.5 m copy, and
do the stored tile labels match the processed copy?

Read-only. Part A compares data/raw/<city>/canopy/tradtackning_binar3m.tif (1 m) with
data/processed/<city>/canopy_binary_05m.tif on a 1 m grid in --windows random 500 m windows, for both the same city
and the other city (a swap shows up as 'no overlap' or low agreement for the same city). Part B compares --tiles
random stored labels (values 0/1 only; 255 and other codes are skipped) with the processed raster at the tile position.

    python scripts/64_paper3_canopy_swap_check.py                 # from the repo root, bwtreenet env
    python scripts/64_paper3_canopy_swap_check.py --root DIR --windows 20 --tiles 30 --seed 0
"""
import argparse, os, random

import numpy as np
from osgeo import gdal

gdal.UseExceptions()
CITIES = ("gtb", "sth")
LABEL_SETS = (("gtb", "gtb_2016"), ("gtb", "gtb_3"), ("sth", "sth"))   # gtb_3* = Gothenburg 2024 tiles


def window(path, x0, y1, size_m, res):
    """size_m x size_m window with top-left (x0, y1), resampled to res by striding / repeating; None if outside."""
    ds = gdal.Open(path, gdal.GA_ReadOnly); gt = ds.GetGeoTransform(); px = abs(gt[1])
    c, r, n = round((x0 - gt[0]) / px), round((gt[3] - y1) / px), round(size_m / px)
    if c < 0 or r < 0 or c + n > ds.RasterXSize or r + n > ds.RasterYSize:
        return None
    a = ds.GetRasterBand(1).ReadAsArray(c, r, n, n)
    k = round(res / px)
    return a[::k, ::k] if k >= 1 and res >= px else np.repeat(np.repeat(a, round(px / res), 0), round(px / res), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    ap.add_argument("--windows", type=int, default=20)
    ap.add_argument("--tiles", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    D = os.path.join(os.path.abspath(a.root), "data"); random.seed(a.seed)
    raw = {c: f"{D}/raw/{c}/canopy/tradtackning_binar3m.tif" for c in CITIES}
    proc = {c: f"{D}/processed/{c}/canopy_binary_05m.tif" for c in CITIES}

    print(f"A) raw 1 m vs processed 0.5 m, compared on a 1 m grid, {a.windows} random 500 m windows of the processed raster")
    for city in CITIES:
        ds = gdal.Open(proc[city]); gt = ds.GetGeoTransform()
        w, h = ds.RasterXSize * abs(gt[1]), ds.RasterYSize * abs(gt[5])
        pts = [(gt[0] + 2 + random.randrange(int(w - 600)), gt[3] - 2 - random.randrange(int(h - 600)))
               for _ in range(a.windows)]
        for rc in CITIES:
            eq = tot = 0
            for x, y in pts:
                p, q = window(proc[city], x, y, 500, 1.0), window(raw[rc], x, y, 500, 1.0)
                if p is not None and q is not None:
                    eq += int((p == q).sum()); tot += p.size
            verdict = "no overlap" if tot == 0 else f"{eq}/{tot} px equal ({100 * eq / tot:.3f} %)"
            print(f"  processed/{city} vs raw/{rc}: {verdict}")

    print(f"B) stored tile labels (0/1 pixels) vs processed canopy at the tile position, {a.tiles} random tiles each")
    for city, pref in LABEL_SETS:
        d = f"{D}/processed/{city}/tiles/labels"
        fs = sorted(f for f in os.listdir(d) if f.startswith(pref) and f.endswith(".tif"))
        eq = tot = 0
        for f in random.sample(fs, min(a.tiles, len(fs))):
            ds = gdal.Open(os.path.join(d, f)); lab, gt = ds.ReadAsArray(), ds.GetGeoTransform()
            c = window(proc[city], gt[0], gt[3], lab.shape[1] * abs(gt[1]), abs(gt[1]))
            m = lab <= 1
            eq += int((lab[m] == c[m]).sum()); tot += int(m.sum())
        print(f"  {pref}*: {eq}/{tot} px equal to processed/{city} ({100 * eq / max(tot, 1):.3f} %)")


if __name__ == "__main__":
    main()
