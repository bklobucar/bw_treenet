#!/usr/bin/env python3
"""59_paper3_make_split.py -- locked train/test split of the 4,461 modern tiles for Paper 3.

Block = 5 km map sheet (NNN_EE_ab, as everywhere in the project). Gothenburg's 2016 and 2024 tiles of one place
share a sheet, so they always fall on the same side. Tiles are `excluded` (neither train nor test) when
  benchmark  the footprint overlaps an earlier benchmark or validation area (EVAL below), or
  label_gap  the label is incomplete: > 5 % of the tile lies outside the label product, or an NMD-forest patch
             >= 1 ha has no label canopy (tile_stats.csv: uncovered, missed_ha).
Per city, every set of 2-5 sheets with 15-20 % of the usable tiles is scored, and the set whose stratum mix is
closest to the rest of the city is taken, provided the test side has at least the train side's share of
closed-stand tiles and of lawn-heavy urban tiles. Sheets that touch an EVAL area, or have no NMD data, cannot be
test sheets. No random numbers: same inputs -> same split. An existing split is never overwritten (--force).

Run 58 first; then (login node python3, no GDAL):  python3 scripts/59_paper3_make_split.py
Writes data/splits/paper3_split_v1.csv (tile_id, city, block_id, split), results/paper3/split_excluded.csv and
results/paper3/split_summary.md.
"""
import csv, glob, itertools, os, sys
from collections import Counter, defaultdict
import numpy as np
from PIL import Image

OUT, EXC, MD = "data/splits/paper3_split_v1.csv", "results/paper3/split_excluded.csv", "results/paper3/split_summary.md"
EVAL = {"Malmö 1970 benchmark (9 tiles)": "data/processed/malmo/tiles_1970/images/*.tif",
        "Malmö 1959 validation clip": "data/processed/malmo/validation/mmo_clip.tif",
        "Stockholm 1970 benchmark clip": "data/processed/sth/validation/sth_1970_clip.tif",
        "Gothenburg 1970 held-out tiles": "data/processed/gtb/tiles_1970/images/*.tif",
        "Gothenburg 1970 fine-tuning validation": "data/processed/gtb/tiles_1970new/images/*.tif"}
MIX = ["canopy", "closed", "open", "grass", "built", "forest", "arable", "t_closed", "t_lawn"]
LOW, HIGH, MAX_SHEETS = 0.15, 0.20, 5


def boxes(pattern):
    out = []
    for f in sorted(glob.glob(pattern)):
        im = Image.open(f); t = im.tag_v2
        x, y, r = t[33922][3], t[33922][4], t[33550][0]
        out.append((x, y - im.size[1] * r, x + im.size[0] * r, y))
    assert out, pattern
    return out


def num(v):
    return float(v) if v != "" else np.nan


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] +
                     ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def choose(use, blocked, low, high, kmin=2, kmax=MAX_SHEETS, need=("t_closed", "t_lawn")):
    """Set of sheets with low..high of the tiles in `use` whose stratum mix is closest to the rest.

    Returns ((score, sheets, share), number of sets in the size range, strict). strict: the set has at least the
    rest's share of every stratum in `need`; if no set has, the closest set is returned, strict=False.
    """
    S = defaultdict(list)
    for r in use:
        S[r["sheet"]].append([r[k] for k in MIX])
    names = sorted(S)
    n = np.array([len(S[s]) for s in names], float)
    tot = np.array([np.nansum(S[s], 0) for s in names]); cnt = np.array([(~np.isnan(S[s])).sum(0) for s in names])
    sd = np.nanstd(np.concatenate([S[s] for s in names]), 0)
    cand = [i for i, s in enumerate(names) if s not in blocked and cnt[i].min() == n[i]]
    best, tried = {True: None, False: None}, 0
    for k in range(kmin, kmax + 1):
        for c in itertools.combinations(cand, k):
            c = list(c); share = n[c].sum() / n.sum()
            if not low <= share <= high:
                continue
            tried += 1
            te = tot[c].sum(0) / cnt[c].sum(0); tr = (tot.sum(0) - tot[c].sum(0)) / (cnt.sum(0) - cnt[c].sum(0))
            ok = all(te[MIX.index(q)] >= tr[MIX.index(q)] for q in need)
            score = float((np.abs(te - tr) / sd).sum())
            if best[ok] is None or score < best[ok][0] - 1e-9:
                best[ok] = (score, [names[i] for i in c], share)
    return best[True] or best[False], tried, best[True] is not None


def load():
    """tile rows with numeric strata, the reason for exclusion (why) and the sheets that touch an EVAL area"""
    rows = list(csv.DictReader(open("results/paper3/tile_stats.csv")))
    assert len(rows) == 4461
    ev = {k: boxes(p) for k, p in EVAL.items()}
    blocked = set()
    for r in rows:
        x, y = int(r["xmin"]), int(r["ymax"])
        hit = [k for k, bs in ev.items() if any(a < x + 500 and c > x and b < y and d > y - 500 for a, b, c, d in bs)]
        if hit:
            blocked.add(r["sheet"])
        gap = num(r["uncovered"]) > 0.05 or num(r["missed_ha"]) >= 1
        r["why"] = "; ".join(hit + (["label_gap"] if gap else []))
        for k in MIX[:-2]:
            r[k] = num(r[k])
        r["t_closed"] = float(r["closed"] >= 0.30)
        r["t_lawn"] = np.nan if np.isnan(r["grass"]) else float(r["grass"] >= 0.15 and r["built"] >= 0.20)
    return rows, blocked


def main():
    if os.path.exists(OUT) and "--force" not in sys.argv:
        sys.exit(f"{OUT} exists: the split is locked (--force to rebuild)")
    rows, blocked = load()
    test, note = set(), []
    for city in ("malmo", "gtb", "sth"):
        use = [r for r in rows if r["city"] == city and not r["why"]]
        best, tried, strict = choose(use, blocked, LOW, HIGH)
        assert best and strict, city
        test |= {(city, s) for s in best[1]}
        note.append((city, ", ".join(best[1]), f"{100 * best[2]:.1f} %", tried))
    for r in rows:
        r["split"] = "excluded" if r["why"] else "test" if (r["city"], r["sheet"]) in test else "train"
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["tile_id", "city", "block_id", "split"])
        w.writerows([r["tile_id"], r["city"], r["sheet"], r["split"]] for r in rows)
    with open(EXC, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["tile_id", "city", "block_id", "reason", "uncovered", "missed_ha"])
        w.writerows([r["tile_id"], r["city"], r["sheet"], r["why"], r["uncovered"], r["missed_ha"]] for r in rows if r["why"])

    # checks: whole sheets, no test tile on an EVAL area, complete
    side = defaultdict(set)
    for r in rows:
        if r["split"] != "excluded":
            side[r["city"], r["sheet"]].add(r["split"])
    assert all(len(v) == 1 for v in side.values()) and not {s for _, s in test} & blocked
    pos = {s: {(int(r["xmin"]), int(r["ymax"])) for r in rows if r["split"] == s} for s in ("train", "test")}
    assert not pos["train"] & pos["test"]
    touch = sum(any((int(r["xmin"]) + i, int(r["ymax"]) + j) in pos["test"] for i in (-500, 0, 500) for j in (-500, 0, 500))
                for r in rows if r["split"] == "train")

    def sel(city, split):
        return [r for r in rows if (city == "all" or r["city"] == city) and r["split"] == split]
    cities = ("malmo", "gtb", "sth", "all")
    cn = Counter((r["city"], r["split"]) for r in rows)
    t1 = []
    for c in cities:
        a = [len(sel(c, s)) for s in ("train", "test", "excluded")]
        t1.append((c, *a, f"{100 * a[1] / (a[0] + a[1]):.1f} %", f"{100 * a[1] / sum(a):.1f} %"))
    lab = dict(canopy="canopy", closed="closed-stand canopy", open="open-grown canopy", grass="grass (NMD)",
               built="built-up (NMD)", forest="forest (NMD)", arable="arable (NMD)", t_closed="closed-stand tiles",
               t_lawn="lawn-heavy urban tiles")
    mean = lambda q, k: f"{100 * np.nanmean([r[k] for r in q]):.1f}"
    t2 = [(lab[k], *[mean(sel(c, s), k) for c in cities for s in ("train", "test")]) for k in MIX]
    qs = lambda q: " / ".join(f"{100 * v:.0f}" for v in np.quantile([r["canopy"] for r in q], [.1, .5, .9]))
    t2.append(("canopy p10 / p50 / p90", *[qs(sel(c, s)) for c in cities for s in ("train", "test")]))
    fl = Counter((r["source"] if r["city"] != "sth" else "sth", r["flight"], r["split"]) for r in rows)
    t3 = [(k[0], k[1], *[fl[(*k, s)] for s in ("train", "test", "excluded")]) for k in sorted({k[:2] for k in fl})]
    why = Counter("label gap only" if r["why"] == "label_gap" else "benchmark / validation area" for r in rows if r["why"])
    nt = lambda k: sum(r[k] == 1 for r in rows if r["split"] == "test")
    uniq = len(pos["test"])
    md = f"""# Paper 3 split v1

Made by `scripts/59_paper3_make_split.py` from `results/paper3/tile_stats.csv` (`scripts/58_paper3_tile_stats.py`).
File: `data/splits/paper3_split_v1.csv`. Block = 5 km map sheet. All numbers below are printed by the script.

## Size

{table(["city", "train", "test", "excluded", "test share of usable", "test share of all"], t1)}

Test sheets:

{table(["city", "test sheets", "share of usable tiles", "sheet sets compared"], note)}

- Gothenburg has every 2016 location again in 2024. The test set is {len(sel('all', 'test'))} tiles on {uniq} different locations.
- {touch} train tiles touch a test tile at a sheet edge. They share no pixels; there is no buffer between train and test.

## Excluded tiles (neither train nor test; reasons in `results/paper3/split_excluded.csv`)

{table(["reason", "tiles"], sorted(why.items()))}

- Benchmark / validation areas: {"; ".join(EVAL)}. No sheet that contains one of them is a test sheet.
- Label gap: outside the label product canopy is labelled 0 although it was never mapped. Gothenburg and Stockholm
  labels end 1 km outside the tätort, Malmö's at the municipal boundary. Rule: > 5 % of the tile outside the
  product, or an NMD-forest patch of >= 1 ha without any label canopy.

## Stratum mix, % (train | test)

{table(["stratum"] + [f"{c} {s}" for c in cities for s in ("train", "test")], t2)}

- Closed-stand canopy: canopy share within 50 m >= 60 %; open-grown: < 30 %. Both are % of tile area.
- Closed-stand tile: >= 30 % of the tile is closed-stand canopy ({nt('t_closed')} in test). Lawn-heavy urban tile: NMD grass >= 15 %
  and built-up >= 20 % ({nt('t_lawn')} in test).
- NMD shares are missing for {sum(np.isnan(r['grass']) for r in rows)} Malmö tiles south of the NMD clip (N < 6155000); their sheets cannot be test sheets.

## Flight per split

{table(["source", "flight year", "train", "test", "excluded"], t3)}
"""
    open(MD, "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
