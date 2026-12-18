#!/usr/bin/env python3
"""69_paper3_nir_block_alignment.py -- local (block-level) RGB / infrared alignment of the Paper 3 RGBI tiles cut by 68.

Only for tiles whose NIR comes from a separate infrared file (Gothenburg 2016, Stockholm 2011 / 2017). Each written
tile's red band is compared with band 2 (red) of its infrared file in 16 blocks of 250 x 250 px (125 m): best integer
offset within +/-3 px. A block is `ok` at (0, 0), `offset` otherwise, and `low_corr` when it has no texture (std < 4,
e.g. water) or the best correlation is < 0.6 (the two mosaics show different content there, e.g. a seamline).
68's whole-tile check can miss a local seamline; this finds it.

    python scripts/69_paper3_nir_block_alignment.py results/paper3/rgbi_nir_block_alignment.csv    (bwtreenet env)
"""
import os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import csv, sys, numpy as np, importlib.util
from concurrent.futures import ProcessPoolExecutor
from osgeo import gdal; gdal.PushErrorHandler("CPLQuietErrorHandler")
spec = importlib.util.spec_from_file_location("m", "scripts/68_paper3_cut_rgbi.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
def one(src_rows):
    nir_path, rows = src_rows
    ds = m.open_src(nir_path, rows[0]["overviews"]); (red,), gt = m.read_05m(ds, [2])
    out = []
    for r in rows:
        t = r["tile_id"]; g = gdal.Open(f"data/processed/paper3_rgbi/{r['city']}/{t}.tif"); tg = g.GetGeoTransform()
        R = g.GetRasterBand(1).ReadAsArray(); c = round((tg[0]-gt[0])/0.5); rr = round((gt[3]-tg[3])/0.5)
        ref = red[rr:rr+1000, c:c+1000]; n_ok = n_off = n_low = 0
        for by in range(0, 1000, 250):
            for bx in range(0, 1000, 250):
                a = R[by:by+250, bx:bx+250]; b = ref[by:by+250, bx:bx+250]
                if a.std() < 4: n_low += 1; continue          # featureless (water)
                dx, dy, pk = m.best_shift(a, b, 3)
                if pk < 0.6: n_low += 1
                elif (dx, dy) == (0, 0): n_ok += 1
                else: n_off += 1
        out.append(dict(tile_id=t, flight=r["flight"], split=r["split"], blocks_ok=n_ok, blocks_offset=n_off, blocks_low_corr=n_low))
    return out
if __name__ == "__main__":
    split = {r["tile_id"]: r["split"] for r in csv.DictReader(open("data/splits/paper3_split_v2.csv"))}
    by = {}
    for r in csv.DictReader(open("results/paper3/rgbi_source_map.csv")):
        if r["nir"] != r["rgb"]:
            r["split"] = split[r["tile_id"]]; by.setdefault(r["nir"], []).append(r)
    res = []
    with ProcessPoolExecutor(8) as ex:
        for o in ex.map(one, by.items()): res += o
    with open(sys.argv[1], "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(res[0]), lineterminator="\n"); w.writeheader(); w.writerows(sorted(res, key=lambda r: r["tile_id"]))
    import collections
    for f in sorted({r["flight"] for r in res}):
        s = [r for r in res if r["flight"] == f]; B = lambda k: sum(r[k] for r in s)
        print(f, len(s), "tiles; blocks ok/offset/low-corr:", B("blocks_ok"), B("blocks_offset"), B("blocks_low_corr"),
              "; tiles with >=4 offset blocks:", sum(r["blocks_offset"] >= 4 for r in s), "; tiles with >=8 low-corr blocks:", sum(r["blocks_low_corr"] >= 8 for r in s))
    bad = [r for r in res if r["blocks_offset"] >= 4]
    print("tiles with >=4 offset blocks:", [(r["tile_id"], r["split"], r["blocks_offset"]) for r in bad][:40])
