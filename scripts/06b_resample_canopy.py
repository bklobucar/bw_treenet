import os
from osgeo import gdal

gdal.UseExceptions()

# ── cities to resample ─────────────────────────────────────────────────────
CITIES = {
    "gtb": {
        "input":  os.path.expanduser(
            "~/bw_treenet/data/raw/gtb/canopy/tradtackning_binar3m.tif"),
        "output": os.path.expanduser(
            "~/bw_treenet/data/processed/gtb/canopy_binary_05m.tif"),
    },
    "sth": {
        "input":  os.path.expanduser(
            "~/bw_treenet/data/raw/sth/canopy/tradtackning_binar3m.tif"),
        "output": os.path.expanduser(
            "~/bw_treenet/data/processed/sth/canopy_binary_05m.tif"),
    },
}

TARGET_RES = 0.5

# ── guard: the raw gtb and sth canopy folders were swapped once (found Dec 2026) ──
# Expected extent of each city's canopy raster in EPSG:3006 (xmin, ymin, xmax, ymax), generous boxes:
# Gothenburg ~11.7-12.3 E (E 306658-333891, N 6390558-6414037), Stockholm ~17.8-18.2 E (E 661138-681047,
# N 6573304-6590374). Every input is checked before anything is written; a mismatch aborts the whole run.
EXPECTED_EXTENT = {
    "gtb": (280_000, 6_360_000, 380_000, 6_450_000),
    "sth": (630_000, 6_540_000, 720_000, 6_620_000),
}


def check_extent(city, path):
    ds = gdal.Open(path)
    gt = ds.GetGeoTransform()
    xmin, ymax = gt[0], gt[3]
    xmax, ymin = xmin + ds.RasterXSize * gt[1], ymax + ds.RasterYSize * gt[5]
    wkt = ds.GetProjection().replace(" ", "")
    ds = None
    ex = EXPECTED_EXTENT[city]
    inside = ex[0] <= xmin and ex[1] <= ymin and xmax <= ex[2] and ymax <= ex[3]
    # Without a PROJ database GDAL reports only LOCAL_CS, so the CRS can be refuted only when it is a projected one.
    projected = wkt.startswith(("PROJCS", "PROJCRS"))
    epsg_ok = not projected or 'EPSG",3006' in wkt or "SWEREF99TM" in wkt
    if not (inside and epsg_ok):
        other = [c for c, e in EXPECTED_EXTENT.items()
                 if c != city and e[0] <= xmin and e[1] <= ymin and xmax <= e[2] and ymax <= e[3]]
        raise SystemExit(
            f"ABORT: {path}\n  extent ({xmin:.0f}, {ymin:.0f}) - ({xmax:.0f}, {ymax:.0f}) is not inside the "
            f"expected {city} box {ex}" + (f"; it looks like {other[0]}" if other else "")
            + ("" if epsg_ok else "; CRS is not EPSG:3006")
            + "\n  Nothing was written. Fix the raw folder (data/raw/<city>/canopy) before rerunning.")
    print(f"  extent check {city}: OK ({xmin:.0f}, {ymin:.0f}) - ({xmax:.0f}, {ymax:.0f})")


for city, paths in CITIES.items():
    check_extent(city, paths["input"])

for city, paths in CITIES.items():
    os.makedirs(os.path.dirname(paths["output"]), exist_ok=True)
    print(f"\nProcessing {city}...")

    # open source
    src = gdal.Open(paths["input"])
    gt  = src.GetGeoTransform()
    src_res = abs(gt[1])

    xmin = gt[0]
    ymax = gt[3]
    xmax = xmin + src.RasterXSize * src_res
    ymin = ymax - src.RasterYSize * src_res

    out_width  = int((xmax - xmin) / TARGET_RES)
    out_height = int((ymax - ymin) / TARGET_RES)

    print(f"  Source    : {src.RasterXSize} x {src.RasterYSize} @ {src_res}m")
    print(f"  Target    : {out_width} x {out_height} @ {TARGET_RES}m")
    print(f"  Extent    : ({xmin:.0f}, {ymin:.0f}) - ({xmax:.0f}, {ymax:.0f})")

    # resample using nearest neighbour to preserve binary values
    gdal.Warp(
        paths["output"],
        src,
        width=out_width,
        height=out_height,
        resampleAlg=gdal.GRA_NearestNeighbour,
        creationOptions=["COMPRESS=LZW", "TILED=YES",
                         "BLOCKXSIZE=256", "BLOCKYSIZE=256"]
    )
    src = None

    # verify
    ds  = gdal.Open(paths["output"])
    bnd = ds.GetRasterBand(1)
    stats = bnd.ComputeStatistics(False)
    print(f"  Output min={stats[0]} max={stats[1]} mean={stats[2]:.4f}")
    print(f"  File size : {os.path.getsize(paths['output'])/1e6:.1f} MB")
    ds = None
    print(f"  Done.")

print("\nAll cities resampled.")