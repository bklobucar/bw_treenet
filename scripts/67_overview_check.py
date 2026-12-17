#!/usr/bin/env python3
"""67_overview_check.py -- does 36_fetch_build_era.py's 0.5 m grey depend on the sources' internal overviews, and does
that change v19 canopy cover?

36 builds each 5 km sheet with `gdalwarp -r near -tr 0.5 0.5` from Lantmäteriet's catalogue files. Those are COGs with
internal overviews (0.25 m data + a 0.5 m overview, ...), and gdalwarp picks an overview by default when it
downsamples, so "nearest" may really be the averaged overview. The training tiles (03 / 07) were nearest-sampled
from files without overviews. For one sheet this script:

  build    makes the grey sheet three ways, all with 36's exact gdalwarp + grey code:
             current   36 as it was before 2026-12-17 (gdalwarp default, -ovr AUTO); 36 now passes -ovr NONE
             noovr     the same plus -ovr NONE (nearest from the full-resolution data)
             ovr0      the same plus -ovr 0 (forced first overview), to show which one `current` equals
           and reports mean abs diff / % identical between them (and a cluster-built sheet, --cluster).
  infer    runs production v19 (19_production_inference.py's model, tiling, threshold, tätort + water mask)
           on `current` and `noovr`.
  compare  canopy cover % of each, IoU of the two canopy maps, and cover by 250 m window woodedness
           (windows >= 90 % valid, bins 0-10/10-25/25-50/50-75/75-100 % as in 40_film_digital_windows.py; binned
           by --bin-map if given, else by the `noovr` prediction).
  fetch    (optional) downloads the sheet's sources with 36's own item_info / download code and keeps them.
           Needs the Geotorget login (GT_USER / GT_PASS or prompt); Blaž runs this step himself.

Sources come either from --src FILE ... (already local) or from --list (a 32_leafon_scan.py list, as given to 36)
plus --sheet, after `fetch`. Output: results/paper2/overview_check/<city>_<sheet>_<label>/ and a JSON summary.

    python scripts/67_overview_check.py fetch   --city gtb --sheet 640_30_05 --list results/leafon_scan/final_era2005.txt
    python scripts/67_overview_check.py all     --city gtb --sheet 640_30_05 --list results/leafon_scan/final_era2005.txt \
        --label 2005 [--cluster data/raw/gtb/2005_OF_gray_gtb/640_30_05_2008.tif]
    python scripts/67_overview_check.py all     --city gtb --sheet 639_32_50 --label 2016proxy \
        --src data/raw/gtb/orto-g2-2016/rgb/o639{50,75}_32{00,25}_25_fm16.tif
GDAL command-line tools: --gdal-bin (default: the gis56 env, which has a working PROJ database).
"""
import argparse, glob, importlib.util, json, os, subprocess, sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
VARIANTS = {"current": [], "noovr": ["-ovr", "NONE"], "ovr0": ["-ovr", "0"]}
GREY_PY = ("import sys,numpy as np\nfrom osgeo import gdal\n"          # verbatim from 36_fetch_build_era.py
           "src=gdal.Open(sys.argv[1]);r,g,b=[src.GetRasterBand(k).ReadAsArray().astype(np.float32) for k in (1,2,3)]\n"
           "gray=np.floor((r+g+b)/3.0).astype(np.uint8)\n"
           "drv=gdal.GetDriverByName('GTiff');o=drv.Create(sys.argv[2],src.RasterXSize,src.RasterYSize,1,gdal.GDT_Byte,['COMPRESS=LZW','TILED=YES'])\n"
           "o.SetGeoTransform(src.GetGeoTransform());o.SetProjection(src.GetProjection())\n"
           "bd=o.GetRasterBand(1);bd.WriteArray(gray);bd.SetNoDataValue(0);o.FlushCache()")


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, "scripts", file))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def sources(a):
    if a.src:
        return [os.path.abspath(p) for p in a.src]
    s36 = load("s36", "36_fetch_build_era.py")
    tl = s36.read_list(a.list).get((a.city, a.sheet))
    if not tl:
        sys.exit(f"{a.city} {a.sheet} not in {a.list}")
    return [os.path.join(a.raw, f"{t}.tif") for _, t in tl]


def cmd_fetch(a):
    import base64, getpass
    s36 = load("s36", "36_fetch_build_era.py")
    tl = s36.read_list(a.list).get((a.city, a.sheet))
    if not tl:
        sys.exit(f"{a.city} {a.sheet} not in {a.list}")
    os.makedirs(a.raw, exist_ok=True); cache = os.path.join(a.raw, "stac_items"); os.makedirs(cache, exist_ok=True)
    info = {t: s36.item_info(c, t, cache) for c, t in tl}
    print(f"{a.city} {a.sheet}: {len(tl)} tile(s), years {sorted({i['year'] for i in info.values()})}, "
          f"{sum(i['size'] or 0 for i in info.values()) / 1e9:.2f} GB -> {a.raw} (kept)")
    user = os.environ.get("GT_USER") or input("Geotorget user name: ").strip()
    pw = os.environ.get("GT_PASS") or getpass.getpass("Geotorget password (not shown, not stored): ")
    auth = "Basic " + base64.b64encode(f"{user}:{pw}".encode()).decode(); del pw
    for c, t in tl:
        print(f"  {t}  {(info[t]['size'] or 0) / 1e6:.0f} MB", flush=True)
        s36.download(info[t]["href"], os.path.join(a.raw, f"{t}.tif"), auth, info[t]["size"])
    json.dump({t: info[t] for _, t in tl}, open(os.path.join(a.raw, f"{a.city}_{a.sheet}_items.json"), "w"), indent=1)


def read(p):
    from osgeo import gdal
    gdal.UseExceptions()
    return gdal.Open(p).ReadAsArray()


def diff(x, y):
    m = (x > 0) & (y > 0)
    d = np.abs(x[m].astype(np.int16) - y[m])
    return dict(mean_abs_diff=round(float(d.mean()), 4), pct_identical=round(100 * float((d == 0).mean()), 4),
                max_abs_diff=int(d.max()), px=int(m.sum()))


def cmd_build(a, out):
    from osgeo import gdal
    gdal.UseExceptions()
    s36 = load("s36", "36_fetch_build_era.py")
    src = sources(a)
    for p in src:
        if not os.path.exists(p):
            sys.exit(f"missing source {p}: run `fetch` first")
    ovr = {}
    for p in src:
        ds = gdal.Open(p); ovr[os.path.basename(p)] = ds.GetRasterBand(1).GetOverviewCount(); ds = None
    bands = gdal.Open(src[0]).RasterCount
    x0, y0, x1, y1 = s36.sheet_box(a.sheet)
    for v, extra in VARIANTS.items():
        dst = os.path.join(out, f"grey_{v}.tif")
        if os.path.exists(dst):
            continue
        tmp = os.path.join(out, f"_warp_{v}.tif")
        cmd = [os.path.join(a.gdal_bin, "gdalwarp"), "-overwrite", "-t_srs", "EPSG:3006", "-te", str(x0), str(y0),
               str(x1), str(y1), "-tr", "0.5", "0.5", "-r", "near", *extra, "-dstnodata", "0", "-co", "TILED=YES",
               "-multi", "-wo", "NUM_THREADS=ALL_CPUS", *src, tmp]
        subprocess.run(cmd, check=True, capture_output=True)
        if bands >= 3:
            subprocess.run([os.path.join(a.gdal_bin, "python"), "-c", GREY_PY, tmp, dst], check=True)   # GDAL env with a PROJ db
        else:
            subprocess.run([os.path.join(a.gdal_bin, "gdal_translate"), "-b", "1", "-ot", "Byte", "-a_nodata", "0",
                            "-co", "COMPRESS=LZW", "-co", "TILED=YES", tmp, dst], check=True, capture_output=True)
        os.remove(tmp)
        print(f"  built {v}: {' '.join(extra) or '(36 as is)'}", flush=True)
    g = {v: read(os.path.join(out, f"grey_{v}.tif")) for v in VARIANTS}
    res = dict(sources=[os.path.relpath(p, REPO) if p.startswith(REPO) else p for p in src], overviews=ovr, bands=bands,
               current_vs_noovr=diff(g["current"], g["noovr"]), current_vs_ovr0=diff(g["current"], g["ovr0"]),
               gdalwarp=subprocess.run([os.path.join(a.gdal_bin, "gdalwarp"), "--version"], capture_output=True,
                                       text=True).stdout.strip())
    if a.cluster:
        c = read(a.cluster)
        res["cluster"] = os.path.relpath(a.cluster, REPO)
        res["cluster_vs_current"] = diff(c, g["current"]) if c.shape == g["current"].shape else f"shape {c.shape}"
        res["cluster_vs_noovr"] = diff(c, g["noovr"]) if c.shape == g["noovr"].shape else f"shape {c.shape}"
    for k, v in res.items():
        print(f"  {k}: {v}")
    return res


def cmd_infer(a, out):
    import geopandas as gpd, rasterio
    s19 = load("s19", "19_production_inference.py")
    if a.tatort:
        s19.TATORT = a.tatort
    tat = gpd.read_file(s19.TATORT, layer=s19.TATORT_LAYER) if os.path.exists(s19.TATORT) else None
    if tat is None:
        sys.exit(f"no tätort at {s19.TATORT}: pass --tatort")
    hydro = gpd.read_file(s19.HYDRO[a.city]) if os.path.exists(s19.HYDRO[a.city]) else None
    model, dev, torch = s19.load_model()
    for v in ("current", "noovr"):
        pc = os.path.join(out, f"{v}_canopy.tif")
        if os.path.exists(pc):
            continue
        with rasterio.open(os.path.join(out, f"grey_{v}.tif")) as src:              # as 19 does for a gray era
            img = src.read(1).astype(np.float32)
            nodv = 0 if src.nodata is None else src.nodata
            # Everything is SWEREF 99 TM; where an env's PROJ database is missing rasterio may describe the sheet's CRS
            # differently from the vectors, so label the vectors with the sheet's CRS instead of reprojecting.
            for g in (tat, hydro):
                if g is not None and g.crs is not None and g.crs.to_epsg() != 3006:
                    sys.exit(f"vector CRS {g.crs} is not EPSG:3006")
            if src.crs.to_epsg() != 3006 and "SWEREF" not in src.crs.to_wkt():
                sys.exit(f"sheet CRS {src.crs} is not SWEREF 99 TM")
            tat_s = tat.set_crs(src.crs, allow_override=True)
            hyd_s = None if hydro is None else hydro.set_crs(src.crs, allow_override=True)
            valid = (img != nodv) & s19.build_mask(src, tat_s, hyd_s)
            base = dict(driver="GTiff", height=src.height, width=src.width, count=1, crs=src.crs,
                        transform=src.transform, compress="lzw")
        prob = s19.infer_frame(model, dev, torch, img)
        prob[~valid] = 0.0
        binary = ((prob >= s19.THRESHOLD) & valid).astype(np.uint8)
        with rasterio.open(os.path.join(out, f"{v}_prob.tif"), "w", dtype=rasterio.float32, nodata=-1.0, **base) as d:
            o = prob.astype(np.float32); o[~valid] = -1.0; d.write(o, 1)
        with rasterio.open(pc, "w", dtype=rasterio.uint8, nodata=0, **base) as d:
            d.write(binary, 1)
        print(f"  v19 on {v}: {100 * binary.sum() / max(valid.sum(), 1):.2f} % canopy of {100 * valid.mean():.1f} % valid",
              flush=True)


def cmd_compare(a, out):
    from osgeo import gdal
    gdal.UseExceptions()
    pv = {v: read(os.path.join(out, f"{v}_prob.tif")) for v in ("current", "noovr")}
    valid = (pv["current"] >= 0) & (pv["noovr"] >= 0)                            # measure only where prob >= 0
    c, n = (read(os.path.join(out, "current_canopy.tif")) > 0) & valid, (read(os.path.join(out, "noovr_canopy.tif")) > 0) & valid
    V = int(valid.sum())
    res = dict(valid_km2=round(V * 0.25 / 1e6, 3), cover_current=round(100 * c.sum() / V, 3),
               cover_noovr=round(100 * n.sum() / V, 3), iou=round(float((c & n).sum() / max((c | n).sum(), 1)), 4),
               agreement=round(100 * float((c == n)[valid].mean()), 3))
    res["diff_pp"] = round(res["cover_current"] - res["cover_noovr"], 3)
    if a.bin_map:
        bm = gdal.Warp("", a.bin_map, format="MEM", outputBounds=load("s36", "36_fetch_build_era.py").sheet_box(a.sheet),
                       xRes=0.5, yRes=0.5, resampleAlg="near", srcNodata="None").ReadAsArray() > 0
        res["bins_by"] = os.path.relpath(a.bin_map, REPO)
    else:
        bm, res["bins_by"] = n, "noovr prediction"
    k = 500                                                                        # 250 m at 0.5 m
    ny, nx = (valid.shape[0] // k) * k, (valid.shape[1] // k) * k
    blk = lambda x: x[:ny, :nx].reshape(ny // k, k, nx // k, k).sum(axis=(1, 3)).astype(np.float64)
    nv, nc, nn, nb = blk(valid), blk(c), blk(n), blk(bm & valid)
    keep = nv >= 0.9 * k * k
    nv, nc, nn, nb = nv[keep], nc[keep], nn[keep], nb[keep]
    cov_b = nb / nv
    res["windows"], res["bins"] = int(keep.sum()), []
    for lo, hi in ((0, .1), (.1, .25), (.25, .5), (.5, .75), (.75, 1.01)):
        m = (cov_b >= lo) & (cov_b < hi)
        if m.any():
            A = nv[m].sum()
            res["bins"].append(dict(bin=f"{int(100 * lo)}-{min(100, int(100 * hi))} %", windows=int(m.sum()),
                                    area_share=round(100 * A / nv.sum(), 1), cover_current=round(100 * nc[m].sum() / A, 2),
                                    cover_noovr=round(100 * nn[m].sum() / A, 2),
                                    diff_pp=round(100 * (nc[m].sum() - nn[m].sum()) / A, 2)))
    print(f"  cover current {res['cover_current']} %, noovr {res['cover_noovr']} %, diff {res['diff_pp']:+} pp, "
          f"IoU {res['iou']}")
    for b in res["bins"]:
        print(f"    {b}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("fetch", "build", "infer", "compare", "all"))
    ap.add_argument("--city", required=True, choices=("malmo", "gtb", "sth"))
    ap.add_argument("--sheet", required=True, help="5 km sheet code as in 36, e.g. 640_30_05")
    ap.add_argument("--label", default="2005", help="output folder suffix")
    ap.add_argument("--src", nargs="+", help="local source tiles (instead of --list + fetch)")
    ap.add_argument("--list", help="the 32_leafon_scan.py tile list 36 was run with")
    ap.add_argument("--raw", default=os.path.join(REPO, "data/raw/overview_check"), help="where fetch keeps the sources")
    ap.add_argument("--cluster", help="the cluster-built sheet from 36, to compare with")
    ap.add_argument("--bin-map", help="canopy map to class 250 m windows by (e.g. production 2010); default noovr")
    ap.add_argument("--tatort", default=None, help="Tatorter_2023.gpkg if not at 19's path")
    ap.add_argument("--gdal-bin", default=os.path.expanduser("~/miniconda3/envs/gis56/bin"))
    a = ap.parse_args()
    if not a.src and not a.list:
        sys.exit("give --src or --list")
    if a.step == "fetch":
        return cmd_fetch(a)
    out = os.path.join(REPO, "results/paper2/overview_check", f"{a.city}_{a.sheet}_{a.label}")
    os.makedirs(out, exist_ok=True)
    js = os.path.join(out, "summary.json")
    summ = json.load(open(js)) if os.path.exists(js) else {}
    if a.step in ("build", "all"):
        summ["build"] = cmd_build(a, out)
    if a.step in ("infer", "all"):
        cmd_infer(a, out)
    if a.step in ("compare", "all"):
        summ["compare"] = cmd_compare(a, out)
    json.dump(summ, open(js, "w"), indent=1)
    print(f"-> {js}")


if __name__ == "__main__":
    main()
