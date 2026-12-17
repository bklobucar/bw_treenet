#!/usr/bin/env python3
"""61_paper3_source_files.py -- which Lantmäteriet files the 4,461 modern tiles need, and which catalogue searches
are still missing. Offline: reads only the search answers cached by 32 (results/leafon_scan/cache) and tile_stats.csv.

    python3 scripts/61_paper3_source_files.py
Writes results/paper3/source_files_needed.csv (file, collection, year, city, bands, res_m, bytes, tiles, known) and
results/paper3/edge_tile_searches.md. known = no: the edge cell was never searched; the name follows the naming
pattern of its flight (checked here against every cached file of the two flights) and its size is unknown.
"""
import csv, glob, json, os, sys
from collections import Counter, defaultdict
import importlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
to_wgs = importlib.import_module("32_leafon_scan").sweref_to_wgs84
FLIGHT = {("malmo", "2024"): "orto-a2-2024", ("gtb", "2024"): "orto-g2-2024", ("gtb_2016", "2016"): "orto-g2-2016",
          ("sth", "2011"): "orto-o2-2011", ("sth", "2017"): "orto-o2-2017"}
EDGE = ("orto-a2-2024", "orto-g2-2024")
BANDS = {"rgbi": "RGB+NIR", "rgb": "RGB", "cir": "infrared"}


def main():
    items = defaultdict(dict)
    for f in glob.glob("results/leafon_scan/cache/*.json"):
        for i in json.load(open(f)):
            if i["collection"] in FLIGHT.values():
                xs, ys = [p[0] for p in i["poly"]], [p[1] for p in i["poly"]]
                items[i["collection"], i["spec"]][i["id"]] = (min(xs), min(ys), max(xs), max(ys), i)
    name = lambda x, y: f"o{y // 100:05d}_{x // 100:04d}_25_mr24"
    for c in EDGE:
        assert all(name(round(b[0]), round(b[1])) == k for k, b in items[c, "rgbi"].items()), c
    split = {r["tile_id"]: r["split"] for r in csv.DictReader(open("data/splits/paper3_split_v2.csv"))}
    need, cells = {}, defaultdict(list)
    for r in csv.DictReader(open("results/paper3/tile_stats.csv")):
        col = FLIGHT[r["source"], r["flight"]]; x, y = int(r["xmin"]), int(r["ymax"]) - 500
        for spec in [s for c, s in items if c == col]:
            hit = [k for k, b in items[col, spec].items() if b[0] <= x + 1 and b[1] <= y + 1 and b[2] >= x + 499 and b[3] >= y + 499]
            if hit:
                i = items[col, spec][hit[0]][4]
                need.setdefault((col, spec, hit[0]), [r["city"], i["year"], i["res"], i["size"], 0, "yes"])[4] += 1
            else:
                assert col in EDGE
                c = (col, x // 2500 * 2500, y // 2500 * 2500)
                cells[c].append((r["sheet"], split[r["tile_id"]]))
                need.setdefault((col, spec, name(*c[1:])), [r["city"], 2024, 0.16, "", 0, "no"])[4] += 1
    with open("results/paper3/source_files_needed.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file", "collection", "year", "city", "bands", "res_m", "bytes", "tiles", "known"])
        w.writerows([k + ".tif", c, v[1], v[0], BANDS[s], v[2], v[3], v[4], v[5]] for (c, s, k), v in sorted(need.items()))
    rows, urls = [], []
    for n, ((col, x, y), t) in enumerate(sorted(cells.items()), 1):
        c = [to_wgs(x + i, y + j) for i in (50, 2450) for j in (50, 2450)]
        box = [min(p[0] for p in c), min(p[1] for p in c), max(p[0] for p in c), max(p[1] for p in c)]
        s = Counter(q[1] for q in t)
        rows.append((n, col, t[0][0], f"{x}-{x + 2500}", f"{y}-{y + 2500}", len(t), len(t) - s["excluded"], f"`{name(x, y)}`"))
        urls.append(f"https://api.lantmateriet.se/stac-bild/v1/search?bbox={','.join(f'{v:.6f}' for v in box)}"
                    "&datetime=2024-01-01T00:00:00Z/2024-12-31T23:59:59Z&limit=200")
    head = ["no.", "collection", "sheet", "E (m)", "N (m)", "tiles", "of these in v2 train/val/test", "expected file"]
    md = "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])
    n, u = sum(r[5] for r in rows), sum(r[6] for r in rows)
    open("results/paper3/edge_tile_searches.md", "w").write(f"""# Catalogue searches still needed for the edge tiles

Made by `scripts/61_paper3_source_files.py`. **No search has been sent and nothing was downloaded.**

{n} modern tiles lie in {len(rows)} cells of 2.5 x 2.5 km that script `32` never searched. {u} of them are used in split v2;
the other {n - u} are excluded, so cells with 0 used tiles can wait. Each cell should be one 2024 file (0.16 m, RGB + NIR).

{md}

The expected names follow the pattern of all cached files from these two flights. Each search should confirm that the file
exists and give its size. The flight must be 2024: these tiles were cut from it.

## Searches

Public catalogue, no login. The answer is text (metadata), not imagery. Ignore neighbouring files in the answer.

```text
{chr(10).join(urls)}
```
""")
    tot = defaultdict(lambda: [0, 0])
    for (c, s, k), v in need.items():
        tot[c, s, v[5]][0] += 1; tot[c, s, v[5]][1] += v[3] or 0
    for k, v in sorted(tot.items()):
        print(*k, v[0], "files", f"{v[1] / 1e9:.1f} GB")
    print(n, "edge tiles,", u, "used,", len(rows), "cells")


if __name__ == "__main__":
    main()
