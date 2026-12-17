#!/usr/bin/env python3
"""58_paper3_tile_stats.py -- per-tile statistics of the modern training tiles (Paper 3 split and checks).

Reads data/processed/<city>/tiles/{images,labels}/*.tif (1000 x 1000 px, 0.5 m, uncompressed Byte) and writes
results/paper3/tile_stats.csv, one row per tile:
  tile_id, city, source (malmo | gtb | gtb_2016 | sth), xmin, ymax, sheet (5 km sheet code NNN_EE_ab)
  canopy        canopy share of the tile, from the label
  closed        share of the tile that is canopy in a closed stand  (canopy share within 50 m >= 0.60)
  open          share of the tile that is open-grown canopy         (canopy share within 50 m <  0.30)
  label_other   share of label pixels that are neither 0 nor 1
  img_canopy, img_other   mean grey value on canopy / elsewhere
  img_zero, img_255, img_min, img_max, sharp (mean absolute difference between neighbouring pixels)
  flight        sth: 2011 (southern half of a 5 km sheet) or 2017 (northern half), see results/paper3/prep_report.md
  grass, built, forest, arable   NMD2023 shares of the tile (empty where the NMD clip does not cover the tile)
  uncovered     share of the tile outside the label product, where canopy is labelled 0 without being mapped:
                gtb, sth: > 1000 m from the 2023 tatort (Boverket product); malmo: outside the municipality (1280)
  missed_ha     largest connected NMD-forest patch without any label canopy within 30 m, ha

The 50 m window is evaluated on 5 m cells and, at tile edges, only over the part inside the tile.
Read-only on data/. Needs only numpy, scipy, shapely and Pillow, so it runs with the login node's python3 (no GDAL;
the NMD clips are plain row-wise deflate TIFFs and the GeoPackages are read through sqlite3):
    nice python3 scripts/58_paper3_tile_stats.py
"""
import csv, glob, os, re, sqlite3, struct, zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy.ndimage import convolve, distance_transform_edt, label

NAME = re.compile(r"^(malmo|gtb_2016|gtb|sth)_(\d+)_(\d+)\.tif$")
CELL, RADIUS, CLOSED, OPEN = 5.0, 50.0, 0.60, 0.30
OUT = "results/paper3/tile_stats.csv"
DESO = ("DeSO_2025", "sp_geometry", "kommunkod")                                       # table, geometry, municipality code

k = int(RADIUS // CELL)
yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
DISC = ((yy**2 + xx**2) * CELL**2 <= RADIUS**2).astype(np.float32)
NORM = convolve(np.ones((100, 100), np.float32), DISC, mode="constant")


GRASS, BUILT, ARABLE = (4231, 4232, 4233), (51, 52, 53), (3,)          # NMD2023 v2.1 codes, as in script 53
FOREST = (*range(111, 118), *range(121, 128))
COVER_M = 1000.0
yy, xx = np.mgrid[-6:7, -6:7]
NEAR = (yy**2 + xx**2 <= 36).astype(np.float32)                         # 30 m on 5 m cells


def read_nmd(path):
    """(array, xmin, ymax) of a row-wise deflate UInt16 TIFF without predictor (the data/ext/nmd2023 clips)."""
    b = open(path, "rb").read()
    o = struct.unpack("<I", b[4:8])[0]
    tags = {}
    for i in range(struct.unpack("<H", b[o:o + 2])[0]):
        tag, typ, n, val = struct.unpack("<HHII", b[o + 2 + 12 * i:o + 14 + 12 * i])
        tags[tag] = (typ, n, val)
    assert tags[259][2] == 8 and tags[258][2] == 16 and tags[278][2] == 1 and tags[317][2] == 1, path

    def arr(tag):
        typ, n, val = tags[tag]
        return np.frombuffer(b, "<u2" if typ == 3 else "<u4", n, val)
    a = np.stack([np.frombuffer(zlib.decompress(b[p:p + n]), "<u2") for p, n in zip(arr(273).tolist(), arr(279).tolist())])
    assert a.shape == (tags[257][2], tags[256][2])
    x0, y0 = np.frombuffer(b, "<f8", 6, tags[33922][2])[3:5]
    return a, float(x0), float(y0)


def gpkg_parts(path, table, col, where="1"):
    db = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    for (g,) in db.execute(f'select "{col}" from "{table}" where {where}'):
        head = 8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(g[3] >> 1) & 7]
        yield from shapely.get_parts(shapely.from_wkb(bytes(g[head:])))


def raster(parts, x0, y0, n=10.0, shape=None):
    """polygons -> bool array on an n m grid with upper-left corner (x0, y0)"""
    h, w = shape
    out = np.zeros((h, w), bool)
    box = shapely.box(x0, y0 - h * n, x0 + w * n, y0)
    for p in parts:
        if p.intersects(box):
            im = Image.new("L", (w, h)); d = ImageDraw.Draw(im)
            for k, ring in enumerate([p.exterior, *p.interiors]):
                d.polygon([((a - x0) / n, (y0 - c) / n) for a, c in shapely.get_coordinates(ring)], fill=0 if k else 1)
            out |= np.asarray(im) == 1
    return out


def load_context():
    """city -> (NMD, x0, y0, label coverage mask, xc, yc); masks on 10 m grids aligned to the tiles"""
    tat = list(gpkg_parts("data/Tatorter_2023.gpkg", "Tatorter_2023", "sp_geometry"))
    ctx = {}
    for city, (xc, yc) in dict(malmo=(360000, 6180000), gtb=(300000, 6420000), sth=(650000, 6600000)).items():
        shp = (3500, 4000)
        if city == "malmo":
            cov = raster(gpkg_parts("data/ext/DeSO_2025.gpkg", DESO[0], DESO[1], f"{DESO[2]}='1280'"), xc, yc, shape=shp)
        else:
            cov = distance_transform_edt(~raster(tat, xc, yc, shape=shp)) * 10 <= COVER_M
        ctx[city] = (*read_nmd(f"data/ext/nmd2023/nmd2023_{city}.tif"), cov, xc, yc)
    return ctx


def context(city, x, y, cells):
    nmd, x0, y0, cov, xc, yc = CTX[city]
    c, r = int((x - xc) / 10), int((yc - y) / 10)
    w = cov[r:r + 50, c:c + 50]; assert w.shape == (50, 50)
    out = dict(grass="", built="", forest="", arable="", uncovered=round(float(1 - w.mean()), 4), missed_ha="")
    c, r = int((x - x0) / 10), int((y0 - y) / 10)
    if c >= 0 and r >= 0 and (n := nmd[r:r + 50, c:c + 50]).shape == (50, 50):
        for k, codes in dict(grass=GRASS, built=BUILT, forest=FOREST, arable=ARABLE).items():
            out[k] = round(float(np.isin(n, codes).mean()), 4)
        bad = np.kron(np.isin(n, FOREST), np.ones((2, 2), bool)) & (convolve(cells, NEAR, mode="constant") < 1e-6)
        lb, _ = label(bad)
        out["missed_ha"] = round(float(max(np.bincount(lb.ravel())[1:], default=0)) * 25 / 1e4, 3)
    return out


def sheet(x, y):
    """5 km sheet code of the tile whose upper-left corner is (x, y)."""
    n, e = (y - 500) // 5000 * 5, x // 5000 * 5
    return f"{n // 10}_{e // 10}_{n % 10}{e % 10}"


def stats(path):
    name = os.path.basename(path)
    src, x, y = NAME.match(name).groups()
    x, y = int(x), int(y)
    img = np.asarray(Image.open(path))
    lab = np.asarray(Image.open(path.replace("/images/", "/labels/")))
    can = lab == 1
    cells = can.reshape(100, 10, 100, 10).mean((1, 3), dtype=np.float32)
    local = convolve(cells, DISC, mode="constant") / NORM
    f = img.astype(np.float32)
    n = int(can.sum())
    return dict(tile_id=name[:-4], city=src.split("_")[0], source=src, xmin=x, ymax=y, sheet=sheet(x, y),
                canopy=round(n / can.size, 5), closed=round(float((cells * (local >= CLOSED)).mean()), 5),
                open=round(float((cells * (local < OPEN)).mean()), 5),
                label_other=round(float((lab > 1).mean()), 5),
                img_canopy=round(float(f[can].mean()), 2) if n else "",
                img_other=round(float(f[~can].mean()), 2) if n < can.size else "",
                img_zero=round(float((img == 0).mean()), 5), img_255=round(float((img == 255).mean()), 5),
                img_min=int(img.min()), img_max=int(img.max()),
                sharp=round(float(np.abs(np.diff(f, axis=1)).mean()), 3),
                flight={"malmo": "2024", "gtb": "2024", "gtb_2016": "2016"}.get(
                    src, "2011" if (y - 500) % 5000 < 2500 else "2017"),
                **context(src.split("_")[0], x, y, cells))


if __name__ == "__main__":
    CTX = load_context()
    files = sorted(glob.glob("data/processed/*/tiles/images/*.tif"))
    with ThreadPoolExecutor(4) as ex:
        rows = list(ex.map(stats, files))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} tiles -> {OUT}")
