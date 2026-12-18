#!/usr/bin/env python3
"""70_paper3_make_split_v3.py -- split v3 = split v2 with the six Stockholm 2011 NIR-seam tiles marked `excluded`.

The six tiles lie at x = 664500 on the east edge of the Stockholm 2011 sheets: five on 658_66_00, one on 658_66_50. There the infrared mosaic was
made from other imagery than the RGB (results/paper3/rgbi_tiles_report.md, scripts 68 / 69). They are dropped from
ALL input variants, so every variant is trained and scored on the same tiles (paired design). v2 is not changed.

Columns: tile_id, city, block_id, split (train | val | test | excluded), exclude_reason (empty unless excluded;
v2 exclusions take their reason from results/paper3/split_excluded.csv, the new ones `nir_seam`).

    python3 scripts/70_paper3_make_split_v3.py        (plain Python 3, no extra packages)
"""
import csv, os
from collections import Counter

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V2, V3, MD = "data/splits/paper3_split_v2.csv", "data/splits/paper3_split_v3.csv", "results/paper3/split_summary_v3.md"
NIR_SEAM = ["sth_664500_6580500", "sth_664500_6581000", "sth_664500_6581500", "sth_664500_6582000",
            "sth_664500_6582500", "sth_664500_6586500"]

rows = list(csv.DictReader(open(V2)))
reason = {r["tile_id"]: r["reason"] for r in csv.DictReader(open("results/paper3/split_excluded.csv"))}
ids = {r["tile_id"] for r in rows}
assert all(t in ids for t in NIR_SEAM), "NIR-seam tile missing from v2"
before = {r["tile_id"]: r["split"] for r in rows}
for r in rows:
    if r["tile_id"] in NIR_SEAM:
        assert r["split"] != "excluded", r["tile_id"]
        r["split"], r["exclude_reason"] = "excluded", "nir_seam"
    elif r["split"] == "excluded":
        r["exclude_reason"] = reason.get(r["tile_id"], "")
        assert r["exclude_reason"], f"{r['tile_id']}: no reason in split_excluded.csv"
    else:
        r["exclude_reason"] = ""
with open(V3, "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=["tile_id", "city", "block_id", "split", "exclude_reason"], lineterminator="\n")
    w.writeheader(); w.writerows(rows)

c2 = Counter((r["city"], before[r["tile_id"]]) for r in rows)
c3 = Counter((r["city"], r["split"]) for r in rows)
S = ("train", "val", "test", "excluded")
L = ["# Paper 3 split v3 (train / val / test)", "",
     f"Made by `scripts/70_paper3_make_split_v3.py`. File: `{V3}`. **Use v3 for training**; v1 and v2 are unchanged.", "",
     "v3 = v2 with six Stockholm 2011 tiles marked `excluded` (reason `nir_seam`): x = 664500, the east edge of sheets",
     "658_66_00 and 658_66_50 (2011 flight), where the infrared mosaic comes from other imagery than the RGB",
     "(`rgbi_tiles_report.md`). They are dropped from every input variant (paired design).", "",
     "| tile | v2 split | block |", "|---|---|---|"]
L += [f"| {t} | {before[t]} | {next(r['block_id'] for r in rows if r['tile_id'] == t)} |" for t in NIR_SEAM]
L += ["", "Five tiles are on sheet 658_66_00; sth_664500_6586500 is on the sheet north of it, 658_66_50, at the same",
      "x = 664500 east sheet edge (2 offset blocks of 16 in script 69).", "", "| city | " + " | ".join(f"{s} v2 | {s} v3" for s in S) + " |",
      "|---|" + "---|" * (2 * len(S))]
for city in ("malmo", "gtb", "sth", "all"):
    g = (lambda c, s: sum(v for (cc, ss), v in c.items() if ss == s and (city == "all" or cc == city)))
    L.append(f"| {city} | " + " | ".join(f"{g(c2, s)} | {g(c3, s)}" for s in S) + " |")
L += ["", "Exclusion reasons in v3: " + ", ".join(f"{k} {v}" for k, v in
                                               sorted(Counter(r['exclude_reason'] for r in rows if r['split'] == 'excluded').items())) + "."]
open(MD, "w").write("\n".join(L) + "\n")
print("\n".join(L))
