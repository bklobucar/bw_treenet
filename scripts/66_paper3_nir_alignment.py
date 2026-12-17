#!/usr/bin/env python3
"""66_paper3_nir_alignment.py -- does every tile of a flight have an infrared (NIR) source, and does each NIR sheet
line up with its RGB sheet?

Read-only. Sheets are paired by name: <item>_fmYY.tif (RGB) <-> <item>_imYY.tif (infrared), e.g.
o63925_3100_25_fm16 <-> o63925_3100_25_im16. For each pair it compares extent (geotransform), pixel size, raster size
and CRS (WKT text, so no PROJ database is needed), and that the infrared file has 3 Byte bands (NIR in band 1).
For each tile in --tiles with --prefix it then checks that one NIR sheet contains the whole 500 m tile.

    python scripts/66_paper3_nir_alignment.py --rgb data/raw/gtb/orto-g2-2016/rgb --nir data/raw/gtb/orto-g2-2016/nir \
        --tiles data/processed/gtb/tiles/images --prefix gtb_2016_ --out ~/paper3_checks/gtb2016_nir_alignment.csv
Exit status 1 if any sheet is unpaired or misaligned, or any tile lacks NIR.
"""
import argparse, csv, os, re, sys

from osgeo import gdal

gdal.UseExceptions()
TILE_M = 500.0


def info(path):
    ds = gdal.Open(path, gdal.GA_ReadOnly)
    return dict(gt=ds.GetGeoTransform(), size=(ds.RasterXSize, ds.RasterYSize), bands=ds.RasterCount,
                dtype=gdal.GetDataTypeName(ds.GetRasterBand(1).DataType), wkt=ds.GetProjection())


def ext(i):
    gt, (w, h) = i["gt"], i["size"]
    return gt[0], gt[3] + h * gt[5], gt[0] + w * gt[1], gt[3]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rgb", required=True)
    ap.add_argument("--nir", required=True)
    ap.add_argument("--tiles", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--out", required=True, help="per-sheet CSV")
    a = ap.parse_args()

    key = lambda f: re.sub(r"_[fi]m(\d\d)\.tif$", r"_\1", f)
    rgb = {key(f): f for f in os.listdir(a.rgb) if re.search(r"_fm\d\d\.tif$", f)}
    nir = {key(f): f for f in os.listdir(a.nir) if re.search(r"_im\d\d\.tif$", f)}
    rows, bad = [], 0
    nir_ext = []
    for k in sorted(set(rgb) | set(nir)):
        r = dict(sheet=k, rgb=rgb.get(k, ""), nir=nir.get(k, ""), result="")
        if not (k in rgb and k in nir):
            r["result"] = "no RGB" if k not in rgb else "no NIR"
        else:
            i, j = info(os.path.join(a.rgb, rgb[k])), info(os.path.join(a.nir, nir[k]))
            prob = []
            if i["gt"] != j["gt"]: prob.append(f"geotransform {i['gt']} vs {j['gt']}")
            if i["size"] != j["size"]: prob.append(f"size {i['size']} vs {j['size']}")
            if i["wkt"] != j["wkt"]: prob.append("CRS differs")
            if "SWEREF99 TM" not in j["wkt"] and 'EPSG",3006' not in j["wkt"].replace(" ", ""): prob.append("NIR CRS not SWEREF99 TM")
            if (j["bands"], j["dtype"]) != (3, "Byte"): prob.append(f"NIR {j['bands']} bands {j['dtype']}")
            r.update(xmin=ext(j)[0], ymin=ext(j)[1], pixel=j["gt"][1], width=j["size"][0], height=j["size"][1])
            r["result"] = "; ".join(prob) or "aligned"
            nir_ext.append((k, ext(j)))
        bad += r["result"] != "aligned"
        rows.append(r)

    tiles = sorted(f for f in os.listdir(a.tiles) if f.startswith(a.prefix) and f.endswith(".tif"))
    if not tiles:
        sys.exit(f"no tiles in {a.tiles} start with {a.prefix!r}")
    per_sheet, missing = {k: 0 for k, _ in nir_ext}, []
    for f in tiles:
        gt = gdal.Open(os.path.join(a.tiles, f)).GetGeoTransform()
        x0, y1 = gt[0], gt[3]
        hit = [k for k, (xa, ya, xb, yb) in nir_ext
               if xa <= x0 + 1e-6 and yb >= y1 - 1e-6 and xb >= x0 + TILE_M - 1e-6 and ya <= y1 - TILE_M + 1e-6]
        if hit:
            per_sheet[hit[0]] += 1
        else:
            missing.append(f[:-4])
    for r in rows:
        r["tiles"] = per_sheet.get(r["sheet"], 0)

    with open(os.path.expanduser(a.out), "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=["sheet", "rgb", "nir", "result", "xmin", "ymin", "pixel", "width", "height",
                                          "tiles"], lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    print(f"{len(rgb)} RGB sheets, {len(nir)} NIR sheets; {sum(r['result'] == 'aligned' for r in rows)} pairs aligned, "
          f"{bad} problems")
    for r in rows:
        if r["result"] != "aligned":
            print(f"  {r['sheet']}: {r['result']}")
    print(f"{len(tiles)} tiles with prefix {a.prefix}: {len(tiles) - len(missing)} inside a NIR sheet, "
          f"{len(missing)} without" + (": " + ", ".join(missing[:10]) if missing else ""))
    print(f"-> {a.out}")
    if bad or missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
