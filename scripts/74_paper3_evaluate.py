#!/usr/bin/env python3
"""74_paper3_evaluate.py -- Paper 3 test evaluation: per variant, overall and by stratum, plus paired differences
against variant 1 (band-mean grey) with bootstrap confidence intervals.

Step 1, counts (needs torch; GPU if there is one): for every config x seed with <out_dir>/<name>/seed<S>/best.pt,
predict every tile of the split (argmax = p(canopy) > 0.5, the variant computed by Paper3Dataset; variant 5 uses its
fixed per-tile degradation) and count tp / fp / fn / tn per tile and stratum over valid pixels (label != 255).
Strata come from the masks of scripts/73 (data/processed/paper3_strata), the same for every variant:
    all, closed_stand (bit 1), intermediate (2), street_trees (4, open / street-tree setting), lawn_zone (16: lawn
    plus canopy within 5 m of it), lawn (8: non-canopy only, so only its false-positive rate is defined),
    shadow (32, provisional).
Counts are appended to <out>/counts.csv; a (config, seed) already there is skipped (resumable).

Step 2, statistics (numpy only; --stats-only skips step 1):
  * metrics.csv: pooled IoU, precision, recall, F1 (lawn: commission = fp / (fp + tn)) per variant, stratum and seed,
    and over all seeds (counts summed over seeds), with the mean and sd across seeds;
  * paired.csv: variant v minus variant 1 on the same tiles and the same seeds (counts summed over seeds), for the
    pooled metrics and the mean per-tile IoU difference (tiles with canopy in label or either prediction), with
    percentile bootstrap 95 % CIs. Two resampling units: `tile`, and `block` (5 km block_id from the split; tiles
    of a block are spatially correlated, so this CI is the honest one);
  * report.md: the main tables.

    python scripts/74_paper3_evaluate.py --configs configs/paper3/v*.json --seeds 42 43 44 --out results/paper3/eval
Smoke test (smoke checkpoints, 40 test tiles):
    python scripts/74_paper3_evaluate.py --configs configs/paper3/v*.json --seeds 42 --runs-dir models/paper3_smoke \
        --max-tiles 40 --boot 500 --out results/paper3/smoke/eval
"""
import argparse, csv, json, os, sys, time
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STRATA = [("all", 0), ("closed_stand", 1), ("intermediate", 2), ("street_trees", 4), ("lawn_zone", 16),
          ("lawn", 8), ("shadow", 32)]
CNT = ("tp", "fp", "fn", "tn")


def rel(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


# ── step 1: counts ───────────────────────────────────────────────────────────
def count_run(cfg, seed, ckpt, tiles, batch, strata_root, dev):
    import torch, tifffile
    sys.path.insert(0, os.path.join(ROOT, "BWTreeNet", "GuiTest"))
    from model.BWTreeNet import BWTreeNet
    from util.paper3_dataset import Paper3Dataset
    from torch.utils.data import DataLoader, Subset
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = bool(cfg["tf32"])
    ds = Paper3Dataset(split_csv=rel(cfg["split_csv"]), split=cfg["test_split"], variant=cfg["variant"],
                       rgbi_root=rel(cfg["rgbi_root"]), label_root=rel(cfg["label_root"]),
                       degrade_seed=cfg["degrade_seed"])
    idx = [ds.tile_ids.index(t) for t in tiles]
    rows_by_tile = {r["tile_id"]: r for r in ds.rows}
    model = BWTreeNet(cfg["n_class"], n_channels=cfg["n_channels"])
    model.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    model.to(dev).eval()
    out = []
    with torch.no_grad():
        for images, labels, names in DataLoader(Subset(ds, idx), batch_size=batch, num_workers=4):
            pred = model(images.to(dev, dtype=torch.float32)).argmax(1).cpu().numpy().astype(bool)
            for p, lab, name in zip(pred, labels.numpy(), names):
                tid = name[:-4]; city = rows_by_tile[tid]["city"]
                m = tifffile.imread(os.path.join(strata_root, city, tid + ".tif"))
                valid = lab != 255; t = lab == 1
                for sname, bit in STRATA:
                    region = valid if bit == 0 else valid & ((m & bit) > 0)
                    out.append(dict(config=cfg["name"], variant=cfg["variant"], seed=seed, tile_id=tid,
                                    block_id=rows_by_tile[tid]["block_id"], city=city, stratum=sname,
                                    tp=int((p & t & region).sum()), fp=int((p & ~t & region).sum()),
                                    fn=int((~p & t & region).sum()), tn=int((~p & ~t & region).sum())))
    return out


# ── step 2: statistics ───────────────────────────────────────────────────────
def metrics(c):
    """c: (..., 4) tp, fp, fn, tn -> dict of arrays (nan where undefined)."""
    tp, fp, fn, tn = (c[..., i].astype(float) for i in range(4))
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(iou=tp / (tp + fp + fn), precision=tp / (tp + fp), recall=tp / (tp + fn),
                    f1=2 * tp / (2 * tp + fp + fn), commission=fp / (fp + tn))


def boot_weights(units, n_boot, rng):
    """(n_boot, n_tiles) resampling weights: units resampled with replacement, each tile weighted by how often its
    unit was drawn."""
    u, inv = np.unique(units, return_inverse=True)
    draws = rng.integers(0, len(u), (n_boot, len(u)))
    w_u = np.stack([np.bincount(d, minlength=len(u)) for d in draws])
    return w_u[:, inv].astype(float)


def stats(rows, n_boot, out_dir, seed=0):
    rng = np.random.default_rng(seed)
    data = defaultdict(dict)                                   # (variant, seed, stratum) -> tile -> counts
    block, name = {}, {}
    for r in rows:
        data[(int(r["variant"]), int(r["seed"]), r["stratum"])][r["tile_id"]] = np.array([int(r[k]) for k in CNT])
        block[r["tile_id"]] = r["block_id"]; name[int(r["variant"])] = r["config"]
    variants = sorted(name); snames = [s for s, _ in STRATA]
    seeds_of = {v: sorted({s for (vv, s, _) in data if vv == v}) for v in variants}
    mkeys = ("iou", "precision", "recall", "f1", "commission")

    met_rows = []
    for v in variants:
        for st in snames:
            per_seed = {}
            for s in seeds_of[v]:
                d = data[(v, s, st)]
                per_seed[s] = {k: float(x) for k, x in metrics(np.sum(list(d.values()), 0)).items()}
                met_rows.append(dict(config=name[v], variant=v, stratum=st, seed=s, n_tiles=len(d), **per_seed[s]))
            tiles = sorted(set.intersection(*(set(data[(v, s, st)]) for s in seeds_of[v])))
            pooled = metrics(sum(np.sum([data[(v, s, st)][t] for t in tiles], 0) for s in seeds_of[v]))
            row = dict(config=name[v], variant=v, stratum=st, seed="all", n_tiles=len(tiles),
                       **{k: float(x) for k, x in pooled.items()})
            for k in mkeys:
                xs = [per_seed[s][k] for s in seeds_of[v]]
                row[k + "_seed_mean"], row[k + "_seed_sd"] = float(np.mean(xs)), (float(np.std(xs, ddof=1)) if len(xs) > 1 else float("nan"))
            met_rows.append(row)

    pair_rows = []
    for v in variants:
        if v == 1 or 1 not in variants:
            continue
        seeds = sorted(set(seeds_of[v]) & set(seeds_of[1]))
        if not seeds:
            continue
        for st in snames:
            tiles = sorted(set.intersection(*(set(data[(vv, s, st)]) for vv in (1, v) for s in seeds)))
            A = np.array([sum(data[(v, s, st)][t] for s in seeds) for t in tiles], float)   # (n, 4)
            B = np.array([sum(data[(1, s, st)][t] for s in seeds) for t in tiles], float)
            est = {k: metrics(A.sum(0))[k] - metrics(B.sum(0))[k] for k in mkeys}
            mA, mB = metrics(A)["iou"], metrics(B)["iou"]
            has = ~np.isnan(mA) & ~np.isnan(mB)
            dt = (mA - mB)[has]
            for unit in ("tile", "block"):
                W = boot_weights(np.array([block[t] if unit == "block" else t for t in tiles]), n_boot, rng)
                bA, bB = metrics(W @ A), metrics(W @ B)
                row = dict(config=name[v], variant=v, vs="p3_v1_grey_mean", stratum=st, unit=unit,
                           seeds=" ".join(map(str, seeds)), n_tiles=len(tiles),
                           n_units=len(set(block[t] for t in tiles)) if unit == "block" else len(tiles))
                for k in mkeys:
                    d = bA[k] - bB[k]
                    row[f"d_{k}"] = float(est[k])
                    row[f"d_{k}_lo"], row[f"d_{k}_hi"] = (np.nanpercentile(d, [2.5, 97.5]).tolist()
                                                          if np.isfinite(d).any() else (float("nan"),) * 2)
                if has.any():
                    Wt = W[:, has]
                    bd = (Wt @ dt) / np.maximum(Wt.sum(1), 1e-9)
                    row.update(mean_tile_d_iou=float(dt.mean()), mean_tile_d_iou_lo=float(np.percentile(bd, 2.5)),
                               mean_tile_d_iou_hi=float(np.percentile(bd, 97.5)), n_tiles_iou=int(has.sum()),
                               share_tiles_better=float((dt > 0).mean()))
                pair_rows.append(row)

    def write(path, rs):
        keys = list(dict.fromkeys(k for r in rs for k in r))
        with open(path, "w", newline="") as h:
            w = csv.DictWriter(h, fieldnames=keys, lineterminator="\n"); w.writeheader(); w.writerows(rs)
    write(os.path.join(out_dir, "metrics.csv"), met_rows)
    if pair_rows:
        write(os.path.join(out_dir, "paired.csv"), pair_rows)

    f = lambda x: "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"
    L = ["# Paper 3 evaluation", "", f"Made by `scripts/74_paper3_evaluate.py` on {time.strftime('%Y-%m-%d %H:%M')}. "
         f"Seeds: {', '.join(f'v{v}: {seeds_of[v]}' for v in variants)}. Bootstrap: {n_boot} resamples.", "",
         "## Pooled metrics (counts summed over tiles and seeds)", "",
         "| stratum | variant | tiles | IoU | precision | recall | F1 | commission | IoU seed sd |", "|---|---|---|---|---|---|---|---|---|"]
    for st in snames:
        for r in (r for r in met_rows if r["stratum"] == st and r["seed"] == "all"):
            L.append(f"| {st} | {r['config']} | {r['n_tiles']} | {f(r['iou'])} | {f(r['precision'])} | "
                     f"{f(r['recall'])} | {f(r['f1'])} | {f(r['commission'])} | {f(r['iou_seed_sd'])} |")
    if pair_rows:
        L += ["", "## Paired differences vs variant 1 (block bootstrap, 95 % CI)", "",
              "| stratum | variant | blocks | d IoU [CI] | d F1 [CI] | d precision [CI] | d recall [CI] | mean tile d IoU [CI] | tiles better |",
              "|---|---|---|---|---|---|---|---|---|"]
        ci = lambda r, k: f"{f(r[k])} [{f(r[k + '_lo'])}, {f(r[k + '_hi'])}]"
        for st in snames:
            for r in (r for r in pair_rows if r["stratum"] == st and r["unit"] == "block"):
                key = "d_commission" if st == "lawn" else "d_iou"
                L.append(f"| {st} | {r['config']} | {r['n_units']} | {ci(r, key)}{' (commission)' if st == 'lawn' else ''} | "
                         f"{ci(r, 'd_f1')} | {ci(r, 'd_precision')} | {ci(r, 'd_recall')} | "
                         f"{ci(r, 'mean_tile_d_iou') if 'mean_tile_d_iou' in r else ''} | {f(r.get('share_tiles_better'))} |")
    open(os.path.join(out_dir, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:12])); print(f"-> {out_dir}/metrics.csv, paired.csv, report.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, help="default: the config's seeds")
    ap.add_argument("--runs-dir", help="override the configs' out_dir")
    ap.add_argument("--strata-root", default=os.path.join(ROOT, "data/processed/paper3_strata"))
    ap.add_argument("--max-tiles", type=int, help="first N test tiles spread over the split (smoke tests)")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(ROOT, "results/paper3/eval"))
    ap.add_argument("--stats-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(rel(a.out), exist_ok=True)
    counts_path = os.path.join(rel(a.out), "counts.csv")
    have = set()
    if os.path.exists(counts_path):
        have = {(r["config"], int(r["seed"])) for r in csv.DictReader(open(counts_path))}

    if not a.stats_only:
        import torch
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for cpath in a.configs:
            cfg = json.load(open(rel(cpath)))
            rows = [r for r in csv.DictReader(open(rel(cfg["split_csv"]))) if r["split"] == cfg["test_split"]]
            tiles = [r["tile_id"] for r in rows]
            if a.max_tiles:
                tiles = [tiles[i] for i in np.unique(np.linspace(0, len(tiles) - 1, a.max_tiles).astype(int))]
            missing = [t for t in tiles if not os.path.exists(
                os.path.join(a.strata_root, t.split("_")[0], t + ".tif"))]
            if missing:
                sys.exit(f"{len(missing)} tiles have no strata mask (run scripts/73 first), e.g. {missing[0]}")
            for s in (a.seeds or cfg["seeds"]):
                ckpt = os.path.join(rel(a.runs_dir or cfg["out_dir"]), cfg["name"], f"seed{s}", "best.pt")
                if (cfg["name"], s) in have:
                    print(f"skip {cfg['name']} seed {s}: already counted"); continue
                if not os.path.exists(ckpt):
                    print(f"skip {cfg['name']} seed {s}: no {ckpt}"); continue
                t0 = time.time()
                out = count_run(cfg, s, ckpt, tiles, a.batch, a.strata_root, dev)
                new = not os.path.exists(counts_path)
                with open(counts_path, "a", newline="") as h:
                    w = csv.DictWriter(h, fieldnames=list(out[0]), lineterminator="\n")
                    if new:
                        w.writeheader()
                    w.writerows(out)
                print(f"{cfg['name']} seed {s}: {len(tiles)} tiles in {time.time() - t0:.0f} s")
    stats(list(csv.DictReader(open(counts_path))), a.boot, rel(a.out))


if __name__ == "__main__":
    main()
