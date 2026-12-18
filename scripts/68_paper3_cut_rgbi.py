#!/usr/bin/env python3
"""68_paper3_cut_rgbi.py -- cut a 4-band uint8 RGBI tile (R, G, B, NIR) for every Paper 3 tile, and verify it.

Tiles and sources come from results/paper3/rgbi_source_map.csv (4,461 rows, all of split v2 including `excluded`).
The map was built from the four grey-identity runs of script 63 (~/paper3_checks/*_grey_identity*.csv), so every RGB
source in it already reproduced its stored grey tile:
    Malmo 2024       data/raw/malmo/rgbi_latest/*_mr24.tif              NIR = band 4 of the same file
    Gothenburg 2024  data/raw/gtb/rgbi_latest/rgbi_latest/*_mr24.tif    NIR = band 4 of the same file
    Gothenburg 2016  data/raw/gtb/orto-g2-2016/{rgb/*_fm16, nir/*_im16} NIR = band 1 of the infrared file (as in 66)
    Stockholm 2011 / 2017  data/raw/sth/rgb_latest_sth/<sheet> + data/raw/sth/IRF_2000_sth/<year>/<sheet>, NIR = band 1
(Infrared files are false-colour NIR, R, G; band 2 correlates 0.85-0.99 with the RGB red band.)

Resampling is the one 03 / 07 / 63 used for the grey tiles: each band of the WHOLE source file is read with GDAL
ReadAsArray(buf_xsize, buf_ysize) at 0.5 m (nearest), and the tile window is cut from that array at the stored grey
tile's own geotransform. Overviews follow the map's `overviews` column, i.e. what reproduces the stored grey tiles:
    none  Gothenburg 2016, Stockholm: OVERVIEW_LEVEL=NONE, nearest from the 0.25 / 0.5 m pixels (as 63 since 4911863)
    auto  Malmo / Gothenburg 2024 (0.16 m COGs): GDAL's default overview choice, i.e. nearest from the 0.32 m
          overview. The stored 2024 grey tiles were made that way: with OVERVIEW_LEVEL=NONE ~65-75 % of their pixels
          differ, with the default 0 differ (checked on one tile of each; the 2024 runs of 63 predate its fix).
--overviews none forces OVERVIEW_LEVEL=NONE for every source (the 2024 tiles then fail the grey check). A separate infrared file must
have the same geotransform and size as its RGB file, so its pixels are sampled at the same positions.

Output: data/processed/paper3_rgbi/<city>/<tile>.tif, 1000 x 1000 x 4 Byte, geotransform and CRS copied from the
stored grey tile, tiled 256 x 256, DEFLATE + PREDICTOR=2, no overviews, no nodata.

Verification, on the file as written (re-opened from disk), for every tile:
  * grid: size, geotransform and CRS equal to the stored grey tile;
  * grey: floor((R + G + B) / 3) equals the stored grey tile pixel for pixel;
  * NIR: not empty or constant (std >= 2, share of 0 < 50 %, more than 16 distinct values);
  * alignment: best integer offset (within +/-3 px) between the gradient magnitudes of NIR and grey is (0, 0); for a
    separate infrared file also between its red band (band 2) and the RGB red band. A tile whose gradient peak
    correlation is < 0.15 is reported as `weak` (no clear edges, e.g. water) instead of failing; `red_ok` means the
    red-band check found (0, 0) but the NIR gradient did not (NIR and red are bands of the same infrared file).
A tile that fails the grey check is not written (any older file is removed). Results go to the progress file
(<log-dir>/rgbi_progress.csv, appended per tile) and, at the end, to results/paper3/rgbi_tiles_check.csv and
results/paper3/rgbi_tiles_summary.md.

Resumable: a tile whose output exists and has an `ok` row in the progress file is skipped; a source file whose
tiles are all done is not read. Run in the background (bwtreenet env):

    nohup python scripts/68_paper3_cut_rgbi.py --workers 6 > results/paper3/logs/rgbi_cut.out 2>&1 &
    tail -f results/paper3/logs/rgbi_cut.log

Size / time estimate on a sample, written to a scratch folder (no progress file in the repo is touched):
    python scripts/68_paper3_cut_rgbi.py --sample 20 --out-root /tmp/rgbi_sample --log-dir /tmp/rgbi_sample
"""
import argparse, csv, json, os, random, shutil, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from osgeo import gdal

gdal.UseExceptions()
gdal.SetConfigOption("CPL_LOG", os.devnull)                  # PROJ database warnings (no proj.db in this env)
gdal.PushErrorHandler("CPLQuietErrorHandler")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, TILE, SHIFT = 0.5, 1000, 3
CO = ["TILED=YES", "BLOCKXSIZE=256", "BLOCKYSIZE=256", "COMPRESS=DEFLATE", "PREDICTOR=2", "ZLEVEL=6",
      "INTERLEAVE=PIXEL"]
FIELDS = ["tile_id", "city", "flight", "status", "grid_ok", "grey_identical", "grey_n_diff", "grey_max_diff",
          "nir_mean", "nir_std", "nir_zero_share", "nir_unique", "nir_ok", "align_nir_dx", "align_nir_dy",
          "align_nir_peak", "align_red_dx", "align_red_dy", "align_red_peak", "align", "bytes", "rgb_source",
          "nir_source", "nir_band", "overviews", "note"]


def open_src(path, overviews):
    opts = ["OVERVIEW_LEVEL=NONE"] if overviews == "none" else []
    return gdal.OpenEx(path, gdal.OF_RASTER | gdal.OF_READONLY, open_options=opts)


def read_05m(ds, bands):
    """Bands of the whole file at 0.5 m, nearest, exactly as 63's grey(): ReadAsArray(buf_xsize, buf_ysize)."""
    gt = ds.GetGeoTransform()
    s = abs(gt[1]) / RES
    w, h = int(ds.RasterXSize * s), int(ds.RasterYSize * s)
    return [ds.GetRasterBand(b).ReadAsArray(buf_xsize=w, buf_ysize=h) for b in bands], gt


def best_shift(a, b, m=SHIFT):
    """Integer (dx, dy) in [-m, m] that maximises the correlation of b shifted against a, and that correlation."""
    a = a.astype(np.float32); b = b.astype(np.float32)
    ac = a[m:-m, m:-m]; ac = (ac - ac.mean()) / (ac.std() + 1e-6)
    best = (-2.0, 0, 0)
    for dy in range(-m, m + 1):
        for dx in range(-m, m + 1):
            bc = b[m + dy:b.shape[0] - m + dy, m + dx:b.shape[1] - m + dx]
            r = float((ac * ((bc - bc.mean()) / (bc.std() + 1e-6))).mean())
            if r > best[0]:
                best = (r, dx, dy)
    return best[1], best[2], best[0]


def grad(x):
    x = x.astype(np.float32)
    gx = np.zeros_like(x); gy = np.zeros_like(x)
    gx[:, 1:-1] = x[:, 2:] - x[:, :-2]; gy[1:-1] = x[2:] - x[:-2]
    return np.hypot(gx, gy)


def verify(path, grey_path, red_ref=None):
    """Checks on the written RGBI tile against the stored grey tile. Returns a dict of FIELDS values."""
    t, g = gdal.Open(path), gdal.Open(grey_path)
    out = {}
    out["grid_ok"] = int(t.RasterXSize == g.RasterXSize == TILE and t.RasterYSize == g.RasterYSize == TILE
                         and t.RasterCount == 4 and t.GetGeoTransform() == g.GetGeoTransform()
                         and t.GetProjection() == g.GetProjection()
                         and all(t.GetRasterBand(i).DataType == gdal.GDT_Byte for i in (1, 2, 3, 4)))
    a = t.ReadAsArray()                                       # (4, H, W) uint8
    grey = g.ReadAsArray()
    mine = ((a[0].astype(np.uint16) + a[1] + a[2]) // 3).astype(np.uint8)
    d = np.abs(mine.astype(np.int16) - grey.astype(np.int16)) if mine.shape == grey.shape else np.full((1,), 255)
    out.update(grey_identical=int(d.max() == 0), grey_n_diff=int((d != 0).sum()), grey_max_diff=int(d.max()))
    nir = a[3]
    out.update(nir_mean=f"{nir.mean():.2f}", nir_std=f"{nir.std():.2f}", nir_zero_share=f"{(nir == 0).mean():.4f}",
               nir_unique=int(np.unique(nir).size))
    out["nir_ok"] = int(nir.std() >= 2 and (nir == 0).mean() < 0.5 and out["nir_unique"] > 16)
    dx, dy, pk = best_shift(grad(grey), grad(nir))
    out.update(align_nir_dx=dx, align_nir_dy=dy, align_nir_peak=f"{pk:.3f}")
    ok = (dx, dy) == (0, 0)
    weak = pk < 0.15
    if red_ref is not None:                                   # infrared file's red band vs RGB red
        rdx, rdy, rpk = best_shift(a[0], red_ref)
        out.update(align_red_dx=rdx, align_red_dy=rdy, align_red_peak=f"{rpk:.3f}")
        ok_red = (rdx, rdy) == (0, 0)
        out["align"] = ("ok" if ok else "weak" if weak else "red_ok") if ok_red else "offset"
    else:
        out.update(align_red_dx="", align_red_dy="", align_red_peak="")
        out["align"] = "ok" if ok else ("weak" if weak else "offset")
    return out


def write_tile(path, arr, grey_ds):
    tmp = path + ".part"
    ds = gdal.GetDriverByName("GTiff").Create(tmp, TILE, TILE, 4, gdal.GDT_Byte, CO)
    ds.SetGeoTransform(grey_ds.GetGeoTransform()); ds.SetProjection(grey_ds.GetProjection())
    for i, (name, ci) in enumerate([("R", gdal.GCI_RedBand), ("G", gdal.GCI_GreenBand), ("B", gdal.GCI_BlueBand),
                                    ("NIR", gdal.GCI_Undefined)]):
        b = ds.GetRasterBand(i + 1); b.WriteArray(arr[i]); b.SetDescription(name); b.SetColorInterpretation(ci)
    ds.FlushCache(); ds = None
    os.replace(tmp, path)


def process_source(job):
    """Read one RGB source (and its NIR file), cut, write and verify all its pending tiles."""
    rgb, nir, nir_band, ovr, tiles, out_root = job
    t0 = time.time()
    res = []
    try:
        rds = open_src(os.path.join(ROOT, rgb), ovr)
        if rds.RasterCount < 3:
            raise RuntimeError(f"{rgb}: {rds.RasterCount} bands")
        same = nir == rgb
        bands = [1, 2, 3] + ([nir_band] if same else [])
        arrs, gt = read_05m(rds, bands)
        red_full = None
        note = ""
        if not same:
            nds = open_src(os.path.join(ROOT, nir), ovr)
            if (nds.GetGeoTransform(), nds.RasterXSize, nds.RasterYSize) != (rds.GetGeoTransform(), rds.RasterXSize,
                                                                             rds.RasterYSize):
                raise RuntimeError(f"NIR grid differs from RGB: {nir}")
            (n_arr, red_full), _ = read_05m(nds, [nir_band, 2])
            arrs.append(n_arr)
        t_read = time.time() - t0
    except Exception as e:                                    # whole source fails: every tile gets the error
        for r in tiles:
            res.append(dict(tile_id=r["tile_id"], city=r["city"], flight=r["flight"], status="error",
                            rgb_source=rgb, nir_source=nir, nir_band=nir_band, overviews=ovr,
                            note=f"source: {e}"))
        return res, dict(rgb=rgb, read_s=time.time() - t0, tiles=0)
    for r in tiles:
        tid, city = r["tile_id"], r["city"]
        row = dict(tile_id=tid, city=city, flight=r["flight"], rgb_source=rgb, nir_source=nir, nir_band=nir_band,
                   overviews=ovr, note=note)
        try:
            gpath = os.path.join(ROOT, "data/processed", city, "tiles/images", tid + ".tif")
            gds = gdal.Open(gpath)
            tg = gds.GetGeoTransform()
            if abs(tg[1] - RES) > 1e-9 or abs(tg[5] + RES) > 1e-9 or (gds.RasterXSize, gds.RasterYSize) != (TILE, TILE):
                raise RuntimeError(f"grey tile grid {tg} {gds.RasterXSize}x{gds.RasterYSize}")
            c = round((tg[0] - gt[0]) / RES); rr = round((gt[3] - tg[3]) / RES)
            if abs(c * RES - (tg[0] - gt[0])) > 1e-6 or abs(rr * RES - (gt[3] - tg[3])) > 1e-6:
                raise RuntimeError("tile not on the source's 0.5 m grid")
            if c < 0 or rr < 0 or c + TILE > arrs[0].shape[1] or rr + TILE > arrs[0].shape[0]:
                raise RuntimeError("tile outside source")
            tile = np.stack([x[rr:rr + TILE, c:c + TILE] for x in arrs])
            red_ref = None if red_full is None else red_full[rr:rr + TILE, c:c + TILE]
            os.makedirs(os.path.join(out_root, city), exist_ok=True)
            path = os.path.join(out_root, city, tid + ".tif")
            write_tile(path, tile, gds)
            row.update(verify(path, gpath, red_ref))
            row["bytes"] = os.path.getsize(path)
            if not row["grey_identical"] or not row["grid_ok"]:
                os.remove(path); row["status"] = "fail"; row["note"] = "grey or grid differs; tile removed"
            elif not row["nir_ok"] or row["align"] == "offset":
                row["status"] = "check"
            else:
                row["status"] = "ok"
        except Exception as e:
            row.update(status="error", note=str(e))
        res.append(row)
    return res, dict(rgb=rgb, read_s=t_read, tiles=len(tiles), total_s=time.time() - t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default=os.path.join(ROOT, "results/paper3/rgbi_source_map.csv"))
    ap.add_argument("--out-root", default=os.path.join(ROOT, "data/processed/paper3_rgbi"))
    ap.add_argument("--log-dir", default=os.path.join(ROOT, "results/paper3/logs"))
    ap.add_argument("--check-csv", default=os.path.join(ROOT, "results/paper3/rgbi_tiles_check.csv"))
    ap.add_argument("--summary", default=os.path.join(ROOT, "results/paper3/rgbi_tiles_summary.md"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sample", type=int, default=0, help="only N tiles, 4 per flight-source (size/time estimate)")
    ap.add_argument("--overviews", choices=["none", "auto"], help="override the map's per-flight overview mode")
    ap.add_argument("--min-free-gb", type=float, default=50.0, help="stop before starting if less is free")
    a = ap.parse_args()

    os.makedirs(a.log_dir, exist_ok=True); os.makedirs(a.out_root, exist_ok=True)
    log = open(os.path.join(a.log_dir, "rgbi_cut.log"), "a")
    def say(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
        print(line, flush=True); log.write(line + "\n"); log.flush()

    rows = list(csv.DictReader(open(a.map)))
    free = shutil.disk_usage(a.out_root).free / 1e9
    if free < a.min_free_gb:
        sys.exit(f"only {free:.0f} GB free at {a.out_root}, need {a.min_free_gb:.0f}")

    if a.sample:                                              # a few sources per flight, 4 tiles each
        by_src = defaultdict(list)
        for r in rows:
            by_src[(r["flight"], r["rgb"])].append(r)
        rnd = random.Random(0); flights = sorted({k[0] for k in by_src}); pick = []
        per = max(1, a.sample // (4 * len(flights)))
        for f in flights:
            srcs = sorted(k for k in by_src if k[0] == f and len(by_src[k]) >= 4)
            for k in rnd.sample(srcs, min(per, len(srcs))):
                pick += rnd.sample(by_src[k], 4)
        rows = pick[:max(a.sample, 4 * len(flights))]

    prog_path = os.path.join(a.log_dir, "rgbi_progress.csv")
    done = {}
    if os.path.exists(prog_path) and not a.sample:
        for r in csv.DictReader(open(prog_path)):
            done[r["tile_id"]] = r                            # later rows win
    todo = [r for r in rows if not (done.get(r["tile_id"], {}).get("status") == "ok"
                                    and os.path.exists(os.path.join(a.out_root, r["city"], r["tile_id"] + ".tif")))]
    jobs = defaultdict(list)
    for r in todo:
        jobs[(r["rgb"], r["nir"], int(r["nir_band"]), a.overviews or r["overviews"])].append(r)
    say(f"start: {len(rows)} tiles, {len(rows) - len(todo)} already ok, {len(todo)} to cut from {len(jobs)} sources; "
        f"{free:.0f} GB free; workers {a.workers}; out {a.out_root}")

    new_file = not os.path.exists(prog_path) or a.sample
    prog = open(prog_path, "w" if a.sample else "a", newline="")
    pw = csv.DictWriter(prog, fieldnames=FIELDS, lineterminator="\n", extrasaction="ignore")
    if new_file:
        pw.writeheader()
    t0, n_done, stats = time.time(), 0, []
    ordered = sorted(jobs.items(), key=lambda kv: -len(kv[1]))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(process_source, (*k, v, a.out_root)) for k, v in ordered]
        for f in as_completed(futs):
            res, st = f.result()
            stats.append(st)
            for r in res:
                pw.writerow(r); done[r["tile_id"]] = r
            prog.flush()
            n_done += len(res)
            el = time.time() - t0
            bad = [r["tile_id"] for r in res if r["status"] != "ok"]
            say(f"{n_done}/{len(todo)}  {os.path.basename(st['rgb'])}: {len(res)} tiles, read {st['read_s']:.1f} s"
                f"{'  NOT OK: ' + ', '.join(bad[:5]) if bad else ''}  | elapsed {el / 60:.1f} min, "
                f"eta {el / n_done * (len(todo) - n_done) / 60:.1f} min")
    prog.close()

    if a.sample:
        res = [done[r["tile_id"]] for r in rows]
        by_flight = defaultdict(list)
        for s in stats:
            by_flight[next(r["flight"] for r in rows if r["rgb"] == s["rgb"])].append(s)
        all_rows = list(csv.DictReader(open(a.map)))
        n_src = Counter(); n_tiles = Counter()
        for r in all_rows:
            n_tiles[r["flight"]] += 1
        for f in {r["flight"] for r in all_rows}:
            n_src[f] = len({r["rgb"] for r in all_rows if r["flight"] == f})
        mean_b = np.mean([int(r["bytes"]) for r in res if r.get("bytes")])
        per_tile_s = np.mean([(s["total_s"] - s["read_s"]) / max(1, s["tiles"]) for s in stats])
        cpu_s = sum(n_src[f] * np.mean([s["read_s"] for s in by_flight[f]]) for f in n_src) + per_tile_s * len(all_rows)
        est = dict(sample_tiles=len(res), status=dict(Counter(r["status"] for r in res)),
                   mean_tile_bytes=int(mean_b), est_total_gb=round(mean_b * len(all_rows) / 1e9, 2),
                   read_s_per_source={f: round(float(np.mean([s["read_s"] for s in v])), 1) for f, v in by_flight.items()},
                   sources_per_flight=dict(n_src), per_tile_s=round(float(per_tile_s), 2),
                   est_serial_hours=round(cpu_s / 3600, 2), est_hours_at_workers=round(cpu_s / 3600 / a.workers, 2),
                   workers=a.workers, free_gb=round(free, 1))
        say("sample estimate: " + json.dumps(est))
        json.dump(est, open(os.path.join(a.log_dir, "sample_estimate.json"), "w"), indent=1)
        return

    final = [done.get(r["tile_id"], dict(tile_id=r["tile_id"], city=r["city"], flight=r["flight"], status="missing"))
             for r in rows]
    with open(a.check_csv, "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=FIELDS, lineterminator="\n", extrasaction="ignore")
        w.writeheader(); w.writerows(final)
    write_summary(final, a)
    say(f"done: {dict(Counter(r['status'] for r in final))} -> {a.check_csv}, {a.summary}")


def write_summary(final, a):
    n = len(final)
    ident = sum(str(r.get("grey_identical")) == "1" for r in final)
    tb = sum(int(r["bytes"]) for r in final if r.get("bytes"))
    L = ["# Paper 3 RGBI tiles: verification summary", "",
         f"Made by `scripts/68_paper3_cut_rgbi.py` on {time.strftime('%Y-%m-%d %H:%M')}. Per-tile results: "
         f"`{os.path.relpath(a.check_csv, ROOT)}`.", "",
         f"- **Grey identity: {ident} / {n} tiles identical** (floor((R+G+B)/3) of the written tile vs the stored grey "
         "tile, pixel for pixel).",
         f"- Grid (size, geotransform, CRS, Byte) equal to the grey tile: {sum(str(r.get('grid_ok')) == '1' for r in final)} / {n}.",
         f"- NIR not empty / constant: {sum(str(r.get('nir_ok')) == '1' for r in final)} / {n}.",
         f"- Total size: {tb / 1e9:.2f} GB ({tb / max(1, ident) / 1e6:.2f} MB per tile).", "",
         "| flight | tiles | status ok | grey identical | NIR ok | align ok | align weak | align offset |",
         "|---|---|---|---|---|---|---|---|"]
    for f in sorted({r["flight"] for r in final}):
        s = [r for r in final if r["flight"] == f]
        L.append(f"| {f} | {len(s)} | {sum(r['status'] == 'ok' for r in s)} | "
                 f"{sum(str(r.get('grey_identical')) == '1' for r in s)} | {sum(str(r.get('nir_ok')) == '1' for r in s)} | "
                 f"{sum(r.get('align') == 'ok' for r in s)} | {sum(r.get('align') == 'weak' for r in s)} | "
                 f"{sum(r.get('align') == 'offset' for r in s)} |")
    bad = [r for r in final if r["status"] != "ok"]
    L += ["", f"Status: {dict(Counter(r['status'] for r in final))}.", ""]
    if bad:
        L += ["Tiles not `ok` (first 50):", "",
              "| tile | status | grey diff px | NIR std | align | NIR-grey offset (peak) | red-red offset (peak) | note |",
              "|---|---|---|---|---|---|---|---|"]
        L += [f"| {r['tile_id']} | {r['status']} | {r.get('grey_n_diff', '')} | {r.get('nir_std', '')} | "
              f"{r.get('align', '')} | ({r.get('align_nir_dx', '')}, {r.get('align_nir_dy', '')}) "
              f"({r.get('align_nir_peak', '')}) | ({r.get('align_red_dx', '')}, {r.get('align_red_dy', '')}) "
              f"({r.get('align_red_peak', '')}) | {r.get('note', '')} |" for r in bad[:50]]
    weak = [r for r in final if r.get("align") == "weak"]
    if weak:
        L += ["", f"`weak` alignment ({len(weak)} tiles): no clear edges for the NIR/grey gradient check (peak "
              "correlation < 0.15); for separate infrared files the red-band check still found offset (0, 0)."]
    open(a.summary, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
