#!/usr/bin/env python3
"""60_paper3_make_split_v2.py -- split v2 = split v1 with validation sheets taken out of its training side.

Test and excluded tiles are copied from v1 unchanged. Validation: whole 5 km sheets, 8-13 % of each city's v1 train
tiles, chosen by the same function and rules as the v1 test sheets (59: choose). Two exceptions for Malmö, which has
only five sheets to choose from: up to 25 % (the only set within 8-13 % is mostly farmland), and no closed-stand
rule (only one closed-stand tile is left there). Deterministic; an existing v2 is never overwritten (--force).   python3 scripts/60_paper3_make_split_v2.py      (login node python3, no GDAL)
Writes data/splits/paper3_split_v2.csv (tile_id, city, block_id, split = train | val | test | excluded) and
results/paper3/split_summary_v2.md.
"""
import csv, importlib, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
s59 = importlib.import_module("59_paper3_make_split")
OUT, MD = "data/splits/paper3_split_v2.csv", "results/paper3/split_summary_v2.md"
LOW, HIGH = 0.08, {"malmo": 0.25, "gtb": 0.13, "sth": 0.13}
NEED = {"malmo": ("t_lawn",), "gtb": ("t_closed", "t_lawn"), "sth": ("t_closed", "t_lawn")}
CITIES, SPLITS = ("malmo", "gtb", "sth"), ("train", "val", "test")


def main():
    if os.path.exists(OUT) and "--force" not in sys.argv:
        sys.exit(f"{OUT} exists: the split is locked (--force to rebuild)")
    rows, blocked = s59.load()
    v1 = {r["tile_id"]: r["split"] for r in csv.DictReader(open(s59.OUT))}
    assert set(v1) == {r["tile_id"] for r in rows}
    note = []
    for r in rows:
        r["split"] = v1[r["tile_id"]]
        assert (r["split"] == "excluded") == bool(r["why"])
    for city in CITIES:
        use = [r for r in rows if r["city"] == city and r["split"] == "train"]
        best, tried, strict = s59.choose(use, blocked, LOW, HIGH[city], need=NEED[city])
        assert best and strict, city
        for r in use:
            if r["sheet"] in best[1]:
                r["split"] = "val"
        note.append((city, ", ".join(best[1]), f"{100 * best[2]:.1f} %", tried))

    sides = {}
    for r in rows:
        if r["split"] != "excluded":
            sides.setdefault((r["city"], r["sheet"]), set()).add(r["split"])
        assert (r["split"] == v1[r["tile_id"]]) or (v1[r["tile_id"]], r["split"]) == ("train", "val")
    assert all(len(v) == 1 for v in sides.values())
    assert not any(r["split"] in ("val", "test") and r["sheet"] in blocked for r in rows)
    pos = {s: {(r["xmin"], r["ymax"]) for r in rows if r["split"] == s} for s in SPLITS}
    assert not (pos["train"] & pos["val"] or pos["train"] & pos["test"] or pos["val"] & pos["test"])
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["tile_id", "city", "block_id", "split"])
        w.writerows([r["tile_id"], r["city"], r["sheet"], r["split"]] for r in rows)

    sel = lambda c, s: [r for r in rows if c in (r["city"], "all") and r["split"] == s]
    t1 = []
    for c in (*CITIES, "all"):
        a = [len(sel(c, s)) for s in (*SPLITS, "excluded")]
        t1.append((c, *a, f"{100 * a[1] / (a[0] + a[1]):.1f} %"))
    lab = ["canopy", "closed-stand canopy", "open-grown canopy", "grass (NMD)", "built-up (NMD)", "forest (NMD)",
           "arable (NMD)", "closed-stand tiles", "lawn-heavy urban tiles"]
    t2 = [(n, *[f"{100 * np.nanmean([r[k] for r in sel(c, s)]):.1f}" for c in (*CITIES, "all") for s in SPLITS])
          for n, k in zip(lab, s59.MIX)]
    t2.append(("closed-stand tiles, number", *[sum(r["t_closed"] == 1 for r in sel(c, s)) for c in (*CITIES, "all") for s in SPLITS]))
    t2.append(("lawn-heavy urban tiles, number", *[sum(r["t_lawn"] == 1 for r in sel(c, s)) for c in (*CITIES, "all") for s in SPLITS]))
    nv = len(sel("all", "val"))
    md = f"""# Paper 3 split v2 (train / val / test)

Made by `scripts/60_paper3_make_split_v2.py`. File: `data/splits/paper3_split_v2.csv`. Use v2 for training; v1 is
unchanged. v2 has the same test and excluded tiles as v1. Only some v1 training sheets became validation.

## Size

{s59.table(["city", "train", "val", "test", "excluded", "val share of v1 train"], t1)}

Validation sheets (whole 5 km sheets; none touches a benchmark or validation area):

{s59.table(["city", "val sheets", "share of v1 train tiles", "sheet sets compared"], note)}

- Rules as for the test sheets: closest stratum mix, and at least the train share of closed-stand and lawn-heavy tiles.
- Malmö has only five possible sheets, so it has two exceptions. Its share may reach 25 % (the only set within 8-13 %
  is mostly farmland), and the closed-stand rule is dropped (the training side has one such tile).
- {nv} val tiles on {len(pos["val"])} locations (Gothenburg 2016 and 2024 repeat the same places).
- `excluded` tiles stay in the file so that it lists all 4,461. Training code must use `train`, `val` and `test` only.

## Stratum mix, %

{s59.table(["stratum"] + [f"{c} {s}" for c in (*CITIES, "all") for s in SPLITS], t2)}

Definitions are in `results/paper3/split_summary.md`.
"""
    open(MD, "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
