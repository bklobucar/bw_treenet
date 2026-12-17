#!/usr/bin/env python3
"""62_paper3_check_sources.py -- which of the RGB / infrared files Paper 3 needs are in a folder tree?

Compares results/paper3/source_files_needed.csv (from 61) with every .tif under --root, first by file name, then by
exact size (for renamed files). Standard library only; read-only on the imagery. Home PC or cluster:
    python3 scripts/62_paper3_check_sources.py --root ~/bw_treenet/data/raw --out ~
Writes <out>/paper3_have.txt (full paths, complete files only) and <out>/paper3_missing.txt (names).
"""
import argparse, csv, os
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True); ap.add_argument("--out", default=".")
    a = ap.parse_args()
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    need = list(csv.DictReader(open(os.path.join(repo, "results/paper3/source_files_needed.csv"))))
    names, sizes, n = defaultdict(list), defaultdict(list), 0
    for d, _, fs in os.walk(os.path.expanduser(a.root), followlinks=True):
        for f in fs:
            if f.lower().endswith((".tif", ".tiff")):
                p = os.path.join(d, f); s = os.path.getsize(p); n += 1
                names[f.lower()].append((p, s)); sizes[s].append(p)
    have, missing, tab = [], [], defaultdict(lambda: [0] * 5)
    for r in need:
        t = tab[r["collection"], r["year"], r["city"], r["bands"]]; t[0] += 1
        size = int(r["bytes"]) if r["bytes"] else None
        hit = names.get(r["file"].lower(), [])
        good = [p for p, s in hit if size in (None, s)]
        if good:
            t[1] += 1; have.append(good[0])
        elif size and sizes.get(size):
            t[2] += 1; have.append(sizes[size][0]); print(f"renamed: {r['file']} = {sizes[size][0]}")
        else:
            t[3 if hit else 4] += 1; missing.append(r["file"])
            if hit:
                print(f"wrong size: {hit[0][0]} has {hit[0][1]} bytes, expected {size}")
    print(f"\n{n} .tif files under {a.root}\n")
    print(f"{'collection':14s} {'year':5s} {'city':6s} {'bands':9s} {'needed':>6s} {'found':>6s} {'renamed':>8s} {'wrong size':>11s} {'missing':>8s}")
    for k, t in sorted(tab.items()):
        print(f"{k[0]:14s} {k[1]:5s} {k[2]:6s} {k[3]:9s} {t[0]:6d} {t[1]:6d} {t[2]:8d} {t[3]:11d} {t[4]:8d}")
    out = os.path.expanduser(a.out)
    for f, q in (("paper3_have.txt", have), ("paper3_missing.txt", missing)):
        with open(os.path.join(out, f), "w") as h:
            h.writelines(x + "\n" for x in q)
    print(f"\n{len(have)} of {len(need)} files found, {sum(os.path.getsize(p) for p in have) / 1e9:.1f} GB -> {out}/paper3_have.txt")


if __name__ == "__main__":
    main()
