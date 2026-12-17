#!/usr/bin/env python3
"""63_paper3_grey_identity.py -- are the stored grey tiles pixel-identical to the band mean of a local RGB source?

Read-only on all data. For every tile in --tiles (prefix --prefix), every raster in --src (one or more folders,
not recursive) whose extent contains the tile is a candidate. Grey is rebuilt exactly as 03 / 07 did it: each of
bands 1-3 read with GDAL ReadAsArray(buf_xsize, buf_ysize) at 0.5 m (nearest), then floor((R + G + B) / 3) as uint8,
over the whole source file, ignoring internal overviews. The tile window is taken from the tile's own geotransform.

A tile is `identical` if at least one candidate matches every pixel; `source` names it. Otherwise the best candidate
is reported as `differs`, or `no local file` if no candidate contains the tile. The flight year is read from the
source name (`_YYYY.tif` or `_xxYY.tif`).

Examples (bwtreenet env):
    python scripts/63_paper3_grey_identity.py --prefix sth_ --tiles data/processed/sth/tiles/images \
        --src data/raw/sth/rgb_latest_sth --out ~/paper3_checks/sth_grey_identity.csv
    python scripts/63_paper3_grey_identity.py --prefix malmo_ --tiles data/processed/malmo/tiles/images \
        --src data/raw/malmo/rgbi_latest --out ~/paper3_checks/malmo2024_grey_identity.csv
"""
import argparse, csv, os, re, sys
from collections import Counter, defaultdict

import numpy as np
from osgeo import gdal

gdal.UseExceptions()
RES, TILE = 0.5, 1000


def extent(path):
    ds = gdal.Open(path, gdal.GA_ReadOnly); gt = ds.GetGeoTransform()
    return gt[0], gt[3] + ds.RasterYSize * gt[5], gt[0] + ds.RasterXSize * gt[1], gt[3]  # xmin, ymin, xmax, ymax


def year_of(name):
    m = re.search(r"_((?:19|20)\d\d)[a-z]?\.tiff?$", name) or re.search(r"_[a-z]{2}(\d\d)\.tiff?$", name, re.I)
    return "" if not m else (m[1] if len(m[1]) == 4 else "20" + m[1])


def grey(path):
    """Whole-file band-mean grey at 0.5 m, as in 03 / 07. Internal overviews are ignored: the files 03 / 07 read had
    none, and the catalogue (COG) downloads do, so GDAL would otherwise read the averaged 0.5 m overview instead of
    sampling the 0.25 m pixels (nearest)."""
    ds = gdal.OpenEx(path, gdal.OF_RASTER | gdal.OF_READONLY, open_options=["OVERVIEW_LEVEL=NONE"])
    gt = ds.GetGeoTransform()
    s = abs(gt[1]) / RES; w, h = int(ds.RasterXSize * s), int(ds.RasterYSize * s)
    if ds.RasterCount < 3:
        sys.exit(f"{path}: {ds.RasterCount} band(s), need RGB")
    acc = np.zeros((h, w), np.float32)
    for i in (1, 2, 3):
        acc += ds.GetRasterBand(i).ReadAsArray(buf_xsize=w, buf_ysize=h).astype(np.float32)
    return (acc / 3.0).astype(np.uint8), gt[0], gt[3]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", required=True, help="plain tile name prefix, e.g. sth_, malmo_, gtb_2016_, gtb_3 (Gothenburg 2024)")
    ap.add_argument("--tiles", required=True, help="folder of stored grey tiles")
    ap.add_argument("--src", required=True, nargs="+", help="folder(s) with RGB / RGBI source rasters")
    ap.add_argument("--split", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                                    "data/splits/paper3_split_v2.csv"))
    ap.add_argument("--out", required=True, help="per-tile CSV")
    a = ap.parse_args()

    split = {r["tile_id"]: r["split"] for r in csv.DictReader(open(a.split))} if os.path.exists(a.split) else {}
    srcs = []
    for d in a.src:
        for f in sorted(os.listdir(os.path.expanduser(d))):
            if f.lower().endswith((".tif", ".tiff")):
                p = os.path.join(os.path.expanduser(d), f)
                srcs.append((p, extent(p)))
    tiles = defaultdict(list)          # source path -> tiles it contains
    rows = {}
    tdir = os.path.expanduser(a.tiles)
    for f in sorted(os.listdir(tdir)):
        if not (f.startswith(a.prefix) and f.endswith(".tif")):
            continue
        gt = gdal.Open(os.path.join(tdir, f), gdal.GA_ReadOnly).GetGeoTransform()
        x0, y1 = gt[0], gt[3]
        cand = [p for p, (xa, ya, xb, yb) in srcs
                if xa <= x0 + 1e-6 and yb >= y1 - 1e-6 and xb >= x0 + TILE * RES - 1e-6 and ya <= y1 - TILE * RES + 1e-6]
        tid = f[:-4]
        rows[tid] = dict(tile_id=tid, split=split.get(tid, "?"), result="no local file", source="", year="",
                         share_equal="", max_abs_diff="", candidates=len(cand))
        for p in cand:
            tiles[p].append((tid, f, x0, y1))
    if not rows:
        sys.exit(f"no tiles in {tdir} start with {a.prefix!r}")
    print(f"{len(rows)} tiles, {len(srcs)} source files, {len(tiles)} sources contain tiles", flush=True)

    for p in sorted(tiles):
        g, gx, gy = grey(p)
        for tid, f, x0, y1 in tiles[p]:
            c, r = round((x0 - gx) / RES), round((gy - y1) / RES)
            t = gdal.Open(os.path.join(tdir, f), gdal.GA_ReadOnly).ReadAsArray()
            d = np.abs(g[r:r + TILE, c:c + TILE].astype(np.int16) - t)
            eq = float((d == 0).mean()); row = rows[tid]
            if row["result"] == "identical":
                continue
            if d.max() == 0 or row["share_equal"] == "" or eq > float(row["share_equal"]):
                row.update(result="identical" if d.max() == 0 else "differs", source=os.path.basename(p),
                           year=year_of(os.path.basename(p)), share_equal=f"{eq:.6f}", max_abs_diff=int(d.max()))
        print(f"  {os.path.basename(p)}: {len(tiles[p])} tiles", flush=True)

    out = os.path.expanduser(a.out)
    with open(out, "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(next(iter(rows.values())).keys())); w.writeheader()
        w.writerows(rows.values())
    print("\nresult by split:")
    for k, v in sorted(Counter((r["split"], r["result"]) for r in rows.values()).items()):
        print(f"  {k[0]:9s} {k[1]:14s} {v}")
    print("identical tiles by source year:", dict(Counter(r["year"] for r in rows.values() if r["result"] == "identical")))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
