#!/usr/bin/env python3
"""72_paper3_train.py -- train one Paper 3 input variant with one seed (v19 recipe; configs/paper3/*.json).

    python scripts/72_paper3_train.py --config configs/paper3/v1_grey_mean.json --seed 42        (bwtreenet env)

The loop is 07_train_v18.py's: SGD + ReduceLROnPlateau on val IoU, early stop after `patience` epochs without a better
val IoU, IoULoss, the same augmentations, best weights by val IoU. Added for Paper 3:
  * Paper3Dataset (split v3, variant computed on the fly from the RGBI tiles), BWTreeNet(n_channels=...);
  * init "scratch": models/paper3/init/grey_init_seed<S>.pt, a fresh 1-band model made with torch.manual_seed(S) on
    the CPU, written once (atomically; identical content if two jobs race) and inflated for 3 / 4 bands, so all
    variants of a seed start from the same weights (sha256 in run.json);
  * seeds for torch / numpy / random and the DataLoader shuffle (albumentations draws its own unseeded randomness,
    so augmentations are not bit-reproducible, as in v19);
  * resume: models/paper3/<name>/seed<S>/last.pt is written every epoch; a rerun continues from it (SLURM limits);
  * per-iteration time and peak GPU memory in iter_log.csv; epochs in log.csv; settings in run.json.
Smoke test (small subsets, few iterations, own output folder):
    python scripts/72_paper3_train.py --config configs/paper3/v4_rgbi.json --seed 42 --smoke \
        --max-iters 50 --train-tiles 24 --val-tiles 8 --batch 2 --out-dir models/paper3_smoke
"""
import argparse, csv, hashlib, json, os, random, sys, time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "BWTreeNet", "GuiTest"))
from model.BWTreeNet import BWTreeNet, inflate_input_weights                    # noqa: E402
from loss.lossfunction import IoULoss                                            # noqa: E402
from util import augmentation as aug_mod                                         # noqa: E402
from util.paper3_dataset import Paper3Dataset, VARIANT_BANDS                     # noqa: E402

V12 = os.path.join(ROOT, "models", "bwtreenet_v12_best.pt")


def rel(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def init_weights(cfg, seed):
    """1-band starting weights (path, state dict) for this seed."""
    if cfg["init"] == "v12":
        sd = torch.load(V12, map_location="cpu", weights_only=False)
        base = BWTreeNet(cfg["n_class"]).state_dict()                    # fixed Sharp kernels as in 07
        sd = {k: (base[k] if ("SharpFeature.weight" in k or "SharpOri.weight" in k) else v) for k, v in sd.items()}
        return V12, sd
    if cfg["init"] != "scratch":
        raise ValueError(f"init must be scratch or v12, got {cfg['init']}")
    path = os.path.join(rel(cfg["init_dir"]), f"grey_init_seed{seed}.pt")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.manual_seed(seed)
        sd = BWTreeNet(cfg["n_class"], n_channels=1).state_dict()
        tmp = f"{path}.{os.getpid()}.part"
        torch.save(sd, tmp); os.replace(tmp, path)
        print(f"[init] wrote {path}")
    return path, torch.load(path, map_location="cpu")


def build_augs(cfg):
    out = []
    for a in cfg["augmentations"]:
        kw = {k: v for k, v in a.items() if k != "name"}
        out.append(getattr(aug_mod, a["name"])(**kw))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, help="one of the config's seeds")
    ap.add_argument("--seed-index", type=int, help="index into the config's seeds (SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--out-dir", help="override the config's out_dir")
    ap.add_argument("--batch", type=int, help="override batch_size (smoke tests on small GPUs only)")
    ap.add_argument("--workers", type=int, help="override num_workers")
    ap.add_argument("--smoke", action="store_true", help="small subsets, stop after --max-iters; no resume")
    ap.add_argument("--max-iters", type=int, default=50)
    ap.add_argument("--train-tiles", type=int, default=24)
    ap.add_argument("--val-tiles", type=int, default=8)
    ap.add_argument("--epochs", type=int, help="override epochs (smoke only)")
    a = ap.parse_args()

    cfg = json.load(open(rel(a.config)))
    if (a.seed is None) == (a.seed_index is None):
        sys.exit("give exactly one of --seed / --seed-index")
    seed = cfg["seeds"][a.seed_index] if a.seed is None else a.seed
    if seed not in cfg["seeds"] and not a.smoke:
        sys.exit(f"seed {seed} not in config seeds {cfg['seeds']}")
    if (a.batch or a.epochs) and not a.smoke:
        sys.exit("--batch / --epochs overrides are for --smoke only (full runs follow the config)")
    assert VARIANT_BANDS[cfg["variant"]] == cfg["n_channels"], "config n_channels does not match the variant"
    batch = a.batch or cfg["batch_size"]
    workers = cfg["num_workers"] if a.workers is None else a.workers
    run_dir = os.path.join(rel(a.out_dir or cfg["out_dir"]), cfg["name"], f"seed{seed}")
    os.makedirs(run_dir, exist_ok=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = bool(cfg["tf32"])
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    seed_all(seed)

    # ── data ──────────────────────────────────────────────────────────────────
    kw = dict(split_csv=rel(cfg["split_csv"]), variant=cfg["variant"], rgbi_root=rel(cfg["rgbi_root"]),
              label_root=rel(cfg["label_root"]), degrade_seed=cfg["degrade_seed"])
    train_set = Paper3Dataset(split=cfg["train_split"], transform=build_augs(cfg), **kw)
    val_set = Paper3Dataset(split=cfg["val_split"], **kw)
    if a.smoke:                                           # fixed, spread-out subsets
        pick = lambda ds, n: Subset(ds, np.linspace(0, len(ds) - 1, min(n, len(ds))).astype(int).tolist())
        train_set, val_set = pick(train_set, a.train_tiles), pick(val_set, a.val_tiles)
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=batch, shuffle=True, num_workers=workers, pin_memory=True,
                              generator=g, drop_last=False, persistent_workers=workers > 0)
    val_loader = DataLoader(val_set, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True)

    # ── model ─────────────────────────────────────────────────────────────────
    init_path, init_sd = init_weights(cfg, seed)
    model = BWTreeNet(cfg["n_class"], n_channels=cfg["n_channels"])
    model.load_state_dict(inflate_input_weights(init_sd, cfg["n_channels"]), strict=True)
    if not cfg["luminance_enhancer"]:
        raise NotImplementedError("Paper 3 follows v19, which keeps the Luminance Enhancer")
    model.to(dev)
    o, s, e = cfg["optimizer"], cfg["scheduler"], cfg["early_stopping"]
    optimizer = torch.optim.SGD(model.parameters(), lr=o["lr"], momentum=o["momentum"], weight_decay=o["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode=s["mode"], factor=s["factor"],
                                                           patience=s["patience"], min_lr=s["min_lr"])

    best_path, last_path = os.path.join(run_dir, "best.pt"), os.path.join(run_dir, "last.pt")
    log_path, it_path = os.path.join(run_dir, "log.csv"), os.path.join(run_dir, "iter_log.csv")
    start_epoch, best_iou, no_improve = 1, -1.0, 0
    epochs = a.epochs or cfg["epochs"]
    if os.path.exists(last_path) and not a.smoke:
        ck = torch.load(last_path, map_location="cpu", weights_only=False)      # RNG states must stay on the CPU
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch, best_iou, no_improve = ck["epoch"] + 1, ck["best_iou"], ck["no_improve"]
        torch.set_rng_state(ck["torch_rng"]); np.random.set_state(ck["np_rng"]); random.setstate(ck["py_rng"])
        g.set_state(ck["loader_rng"])
        print(f"[resume] from epoch {ck['epoch']} (best val IoU {best_iou:.4f}, {no_improve} epochs without gain)")
        if ck.get("early_stopped") or ck["epoch"] >= epochs:
            print("[resume] run had already finished"); return
    else:
        for p, head in ((log_path, "epoch,train_loss,val_loss,val_iou,lr,epoch_s\n"),
                        (it_path, "epoch,iter,loss,iter_s,max_mem_gb\n")):
            open(p, "w").write(head)
    run = dict(config=cfg, config_file=a.config, seed=seed, batch=batch, workers=workers, smoke=a.smoke,
               init=init_path, init_sha256=sha256(init_path) if os.path.exists(init_path) else "",
               device=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", torch=torch.__version__,
               train_tiles=len(train_set), val_tiles=len(val_set), started=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(run, open(os.path.join(run_dir, "run.json"), "w"), indent=1)
    print(f"[cfg] {cfg['name']} seed {seed}: variant {cfg['variant']} ({cfg['n_channels']} band), train "
          f"{len(train_set)}, val {len(val_set)}, batch {batch}, {dev} {run['device']}, init {os.path.basename(init_path)}")

    def validate():
        model.eval(); vl, ious = [], []
        with torch.no_grad():
            for images, labels, _ in val_loader:
                images = images.to(dev, dtype=torch.float32)
                labels = labels.to(dev, dtype=torch.long)
                out = model(images)
                vl.append(IoULoss(out, labels).loss_function().item())
                preds = out.argmax(dim=1)
                inter = ((preds == 1) & (labels == 1) & (labels != 255)).sum().item()
                union = (((preds == 1) | (labels == 1)) & (labels != 255)).sum().item()
                if union > 0:
                    ious.append(inter / union)
        return float(np.mean(vl)), (float(np.mean(ious)) if ious else 0.0)

    if a.smoke:                                           # reference: the same val tiles before any training
        v0, i0 = validate()
        print(f"epoch 000 (before training)  val={v0:.4f}  val_iou={i0:.4f}")
        open(log_path, "a").write(f"0,,{v0:.5f},{i0:.5f},,\n")
        run["val_before"] = dict(val_loss=v0, val_iou=i0)

    n_iter, stop = 0, False
    for epoch in range(start_epoch, epochs + 1):
        t_ep = time.time(); lr = optimizer.param_groups[0]["lr"]
        model.train(); tr = []
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t_it = time.time()
        with open(it_path, "a") as itf:
            for i, (images, labels, _) in enumerate(train_loader):
                images = images.to(dev, dtype=torch.float32, non_blocking=True)
                labels = labels.to(dev, dtype=torch.long, non_blocking=True)
                optimizer.zero_grad()
                out = model(images)
                loss = IoULoss(out, labels).loss_function()
                loss.backward(); optimizer.step()
                tr.append(loss.item())                    # .item() synchronises, so the timing is real
                now = time.time()
                mem = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0
                itf.write(f"{epoch},{i},{tr[-1]:.5f},{now - t_it:.4f},{mem:.3f}\n"); t_it = now
                n_iter += 1
                if a.smoke and n_iter >= a.max_iters:
                    stop = True; break
        t_val = time.time()
        vloss, viou = validate()
        tl = float(np.mean(tr))
        run.setdefault("val_s", []).append(round(time.time() - t_val, 2))
        scheduler.step(viou)
        dt = time.time() - t_ep
        print(f"epoch {epoch:03d}/{epochs}  train={tl:.4f}  val={vloss:.4f}  val_iou={viou:.4f}  lr={lr:.2e}  "
              f"{dt / 60:.1f} min", flush=True)
        open(log_path, "a").write(f"{epoch},{tl:.5f},{vloss:.5f},{viou:.5f},{lr:.2e},{dt:.1f}\n")
        if viou > best_iou:
            best_iou, no_improve = viou, 0
            torch.save(model.state_dict(), best_path + ".part"); os.replace(best_path + ".part", best_path)
            print(f"  --> best val IoU {best_iou:.4f}: {best_path}")
        else:
            no_improve += 1
        done = stop or no_improve >= e["patience"] or epoch == epochs
        if no_improve >= e["patience"]:
            print(f"early stop at epoch {epoch}")
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        epoch=epoch, best_iou=best_iou, no_improve=no_improve,
                        early_stopped=no_improve >= e["patience"],
                        torch_rng=torch.get_rng_state(), np_rng=np.random.get_state(), py_rng=random.getstate(),
                        loader_rng=g.get_state()), last_path + ".part")
        os.replace(last_path + ".part", last_path)
        if done:
            break
    run.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), best_val_iou=best_iou, last_epoch=epoch,
               train_loss_first10=float(np.mean(tr[:10])), train_loss_last10=float(np.mean(tr[-10:])), last_val_loss=vloss)
    json.dump(run, open(os.path.join(run_dir, "run.json"), "w"), indent=1)
    print(f"done. best val IoU {best_iou:.4f}")


if __name__ == "__main__":
    main()
