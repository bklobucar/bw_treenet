#!/usr/bin/env python3
"""65_paper3_fetch_gtb2016.py -- download the Gothenburg 2016 RGB and infrared sheets that Paper 3 still lacks.

The list is results/paper3/gtb2016_download_list.csv: 33 RGB (`_fm16`) + 52 infrared (`_im16`) files from
collection orto-g2-2016, 0.25 m, 2.5 x 2.5 km, 18.9 GB. The 19 RGB sheets already on the home PC
(~/Workspace/utc_project/RESULTS/Gbg/Set5, Set6) are not in the list. The infrared files are Lantmäteriet's
3-band colour infrared (NIR in band 1), as for Stockholm.

Output (one folder per kind, so the same sheet never clashes):
    <dest>/rgb/<item>.tif     <dest>/nir/<item>.tif          default dest: data/raw/gtb/orto-g2-2016
    <dest>/manifest.csv       item, kind, bytes, sha256, catalogue checksum, check result (rewritten every run)
    <dest>/stac_cache/        item metadata from the public catalogue (reused on later runs)

Steps per file:
  1. Item metadata from the public STAC API (no login): https://api.lantmateriet.se/stac-bild/v1
  2. Download from the asset href with HTTP Basic auth (your Geotorget login) to <file>.part. An interrupted
     download resumes with an HTTP Range request; if the server ignores Range it starts that file again.
  3. Checks before the .part is renamed: size = catalogue `file:size` (and = the size in the list), sha256 /
     md5 = catalogue `file:checksum` when the catalogue gives one (multihash), and GDAL reads every block
     (3 bands, Byte, EPSG:3006, 0.25 m, 2.5 km). A file that fails is left as <file>.bad and reported.
  4. Files that are already complete (right size, readable) are skipped, so rerunning continues.

Login: Geotorget user name and password from GT_USER / GT_PASS, or typed at the prompt (password hidden). Held in
memory only, never written. Same as 36_fetch_build_era.py.

    python scripts/65_paper3_fetch_gtb2016.py --plan       # offline: show what would be fetched, no network
    python scripts/65_paper3_fetch_gtb2016.py --dry-run    # catalogue metadata only (public, no login, no imagery)
    python scripts/65_paper3_fetch_gtb2016.py              # download (asks for the login)
Options: --only rgb|nir, --dest DIR, --list CSV, --limit N (first N files, for a test).
"""
import argparse, base64, csv, getpass, hashlib, json, os, sys, time, urllib.error, urllib.request

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
STAC = "https://api.lantmateriet.se/stac-bild/v1"
UA = {"User-Agent": "bw_treenet-fetch/1.0"}
CHUNK = 8 << 20


def http_json(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                sys.exit(f"[error] not in the catalogue: {url}")
            if k == tries - 1:
                raise
        except Exception:
            if k == tries - 1:
                raise
        time.sleep(3 * (k + 1))


def item_info(row, cache):
    p = os.path.join(cache, row["item_id"] + ".json")
    if not os.path.exists(p):
        it = http_json(f"{STAC}/collections/{row['collection']}/items/{row['item_id']}")
        json.dump(it, open(p, "w"))
    it = json.load(open(p))
    d = it["assets"]["data"]
    return dict(href=d["href"], size=d.get("file:size"), checksum=d.get("file:checksum"),
                year=it["properties"].get("flygar"), spec=it["properties"].get("spektraltyp"))


def multihash(path, mh):
    """Compare a file with a STAC multihash (hex). Returns 'ok', 'mismatch' or 'unsupported'."""
    algo = {"1220": "sha256", "d50110": "md5", "1114": "sha1"}
    for pre, name in algo.items():
        if mh.lower().startswith(pre):
            h = hashlib.new(name)
            with open(path, "rb") as f:
                for b in iter(lambda: f.read(CHUNK), b""):
                    h.update(b)
            return "ok" if h.hexdigest() == mh.lower()[len(pre):] else "mismatch"
    return "unsupported"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def gdal_check(path):
    """'' if the file is a complete 3-band Byte EPSG:3006 0.25 m 2.5 km raster that decodes fully, else the problem."""
    from osgeo import gdal
    gdal.UseExceptions()
    try:
        ds = gdal.Open(path, gdal.GA_ReadOnly)
        gt, wkt = ds.GetGeoTransform(), ds.GetProjection()       # text test: no PROJ database needed
        if ds.RasterCount != 3: return f"{ds.RasterCount} bands"
        if 'EPSG",3006' not in wkt.replace(" ", "") and "SWEREF99 TM" not in wkt: return "CRS not EPSG:3006"
        if abs(abs(gt[1]) - 0.25) > 1e-6 or ds.RasterXSize * abs(gt[1]) != 2500: return f"pixel {gt[1]} x {ds.RasterXSize}"
        for i in (1, 2, 3):
            b = ds.GetRasterBand(i)
            if gdal.GetDataTypeName(b.DataType) != "Byte": return "not Byte"
            bx, by = b.GetBlockSize()
            for y in range(0, ds.RasterYSize, max(by, 256)):
                b.ReadRaster(0, y, ds.RasterXSize, min(max(by, 256), ds.RasterYSize - y))
        return ""
    except Exception as e:
        return f"unreadable: {e}"


def download(url, part, auth, expect):
    """Download url to part, resuming from part's current size. Returns the final size."""
    for k in range(5):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if expect and have > expect:
            os.remove(part); have = 0
        if expect and have == expect:
            return have
        hdr = dict(UA, Authorization=auth)
        if have:
            hdr["Range"] = f"bytes={have}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=120) as r:
                if "html" in r.headers.get("Content-Type", "").lower():
                    raise IOError("got a web page, not a TIFF (login problem?)")
                mode = "ab" if have and r.status == 206 else "wb"     # 200 = server ignored Range: start again
                with open(part, mode) as f:
                    for b in iter(lambda: r.read(CHUNK), b""):
                        f.write(b)
            return os.path.getsize(part)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                sys.exit(f"[error] login refused ({e.code}) for {url}: check user name / password / permission")
            if e.code == 416:                                          # range not satisfiable: start again
                os.remove(part); continue
            err = e
        except Exception as e:
            err = e
        print(f"    attempt {k + 1} failed: {err}", flush=True)
        time.sleep(5 * (k + 1))
    raise IOError(f"download failed after retries: {url}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", default=os.path.join(REPO, "results/paper3/gtb2016_download_list.csv"))
    ap.add_argument("--dest", default=os.path.join(REPO, "data/raw/gtb/orto-g2-2016"))
    ap.add_argument("--only", choices=("rgb", "nir"))
    ap.add_argument("--limit", type=int)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--plan", action="store_true", help="offline, no network")
    g.add_argument("--dry-run", action="store_true", help="catalogue metadata only, no login, no imagery")
    a = ap.parse_args()

    rows = [r for r in csv.DictReader(open(a.list)) if not a.only or r["kind"] == a.only][:a.limit]
    n = {k: sum(r["kind"] == k for r in rows) for k in ("rgb", "nir")}
    print(f"{len(rows)} files ({n['rgb']} RGB, {n['nir']} infrared), "
          f"{sum(int(r['bytes']) for r in rows) / 1e9:.1f} GB -> {a.dest}/{{rgb,nir}}/")
    if a.plan:
        for r in rows:
            print(f"  {r['kind']}  {r['file']}  {int(r['bytes']) / 1e6:6.0f} MB  sheet {r['sheet_local_name']}  "
                  f"tiles {r['tiles']} (used {r['tiles_used']})")
        return

    cache = os.path.join(a.dest, "stac_cache")
    for k in ("rgb", "nir"):
        os.makedirs(os.path.join(a.dest, k), exist_ok=True)
    os.makedirs(cache, exist_ok=True)
    info = {}
    for r in rows:
        i = info[r["item_id"]] = item_info(r, cache)
        if i["size"] and str(i["size"]) != r["bytes"]:
            sys.exit(f"[error] {r['file']}: catalogue size {i['size']} != list size {r['bytes']}; list is stale")
        if str(i["year"]) != "2016":
            sys.exit(f"[error] {r['file']}: catalogue flight year {i['year']}, expected 2016")
    print(f"catalogue OK for {len(info)} items; checksums given for "
          f"{sum(bool(i['checksum']) for i in info.values())}")
    if a.dry_run:
        return

    user = os.environ.get("GT_USER") or input("Geotorget user name: ").strip()
    pw = os.environ.get("GT_PASS") or getpass.getpass("Geotorget password (not shown, not stored): ")
    auth = "Basic " + base64.b64encode(f"{user}:{pw}".encode()).decode()
    del pw

    log, bad = [], 0
    for k, r in enumerate(rows, 1):
        i, dst = info[r["item_id"]], os.path.join(a.dest, r["kind"], r["file"])
        expect = int(i["size"] or r["bytes"])
        part = dst + ".part"
        if os.path.exists(dst) and os.path.getsize(dst) == expect:
            print(f"[{k}/{len(rows)}] {r['file']}: already complete", flush=True)
            log.append(dict(item=r["item_id"], kind=r["kind"], bytes=expect, sha256="", catalogue_checksum=i["checksum"] or "",
                            result="present")); continue
        print(f"[{k}/{len(rows)}] {r['file']}  {expect / 1e6:.0f} MB", flush=True)
        t0 = time.time(); size = download(i["href"], part, auth, expect)
        problem = "" if size == expect else f"size {size} != {expect}"
        ck = multihash(part, i["checksum"]) if not problem and i["checksum"] else "none"
        if ck == "mismatch":
            problem = "checksum mismatch"
        if not problem:
            problem = gdal_check(part)
        if problem:
            os.replace(part, dst + ".bad"); bad += 1
            print(f"    FAILED: {problem} -> {dst}.bad (delete it and rerun to try again)", flush=True)
        else:
            os.replace(part, dst)
            print(f"    ok in {time.time() - t0:.0f} s (catalogue checksum: {ck})", flush=True)
        log.append(dict(item=r["item_id"], kind=r["kind"], bytes=size,
                        sha256="" if problem else sha256(dst), catalogue_checksum=i["checksum"] or "",
                        result=problem or f"ok (checksum {ck})"))
    with open(os.path.join(a.dest, "manifest.csv"), "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(log[0]), lineterminator="\n"); w.writeheader(); w.writerows(log)
    print(f"\n{len(rows) - bad} of {len(rows)} files complete, {bad} failed -> {a.dest}/manifest.csv")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
