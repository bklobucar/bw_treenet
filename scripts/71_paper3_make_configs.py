#!/usr/bin/env python3
"""71_paper3_make_configs.py -- write the five Paper 3 training configs (configs/paper3/v1..v5_*.json).

All five are the v19 recipe (scripts/07_train_v18.py, run as `--batch 8 --tag v19 --degrade`) on split v3, and
differ ONLY in `name`, `variant` and `n_channels`. Two deliberate departures from v19, the same for every variant:
  * init "scratch": each seed starts from a fresh 1-band BWTreeNet initialised with torch.manual_seed(seed) on the CPU
    (models/paper3/init/grey_init_seed<S>.pt), inflated for 3 / 4 bands (w/3 on R, G, B, 0 on NIR), so every variant
    starts from the same weights. v19 warm-started from v12, which was trained on the modern tiles incl. today's test
    tiles; strata_definitions.md says "train from scratch". `"init": "v12"` is supported but not used.
  * film degradation (v19's --degrade) is part of variant 5's definition, so it is not applied to variants 1-4.
  * validation is split v3 `val` (v19 validated on Malmo 1970).
Plain Python 3:   python3 scripts/71_paper3_make_configs.py
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "configs", "paper3")
VARIANTS = {1: ("grey_mean", 1), 2: ("grey_bt601", 1), 3: ("rgb", 3), 4: ("rgbi", 4), 5: ("grey_film", 1)}

BASE = {
    "recipe": "v19 (scripts/07_train_v18.py); see scripts/71_paper3_make_configs.py for the departures",
    "split_csv": "data/splits/paper3_split_v3.csv",
    "rgbi_root": "data/processed/paper3_rgbi",
    "label_root": "data/processed",
    "train_split": "train", "val_split": "val", "test_split": "test",
    "seeds": [42, 43, 44],
    "init": "scratch",
    "init_dir": "models/paper3/init",
    "luminance_enhancer": True,
    "input_hw": 1000,
    "n_class": 2,
    "epochs": 80,
    "batch_size": 8,
    "num_workers": 4,
    "optimizer": {"type": "SGD", "lr": 0.001, "momentum": 0.9, "weight_decay": 1e-4},
    "scheduler": {"type": "ReduceLROnPlateau", "mode": "max", "monitor": "val_iou", "factor": 0.5, "patience": 3,
                  "min_lr": 1e-6},
    "early_stopping": {"monitor": "val_iou", "patience": 10},
    "loss": "IoULoss: 0.5 NLL + 0.5 (1 - soft IoU of class 1), label 255 ignored",
    "val_metric": "val_iou = mean over val batches of the IoU of class 1 (label 255 ignored), as in 07",
    "augmentations": [
        {"name": "RandomFlip", "prob": 0.5},
        {"name": "RandomBrightness", "bright_range": 0.15, "prob": 0.5},
        {"name": "RandomNoise", "noise_range": 10, "prob": 0.3},
        {"name": "RandomBlur", "prob": 0.3},
        {"name": "RandomDistortion", "prob": 0.3},
        {"name": "RandomScratch", "prob": 0.3},
        {"name": "RandomRoll", "prob": 0.3},
    ],
    "degrade_seed": 0,
    "tf32": True,
    "out_dir": "models/paper3",
}


def main():
    os.makedirs(OUT, exist_ok=True)
    for v, (tag, ch) in VARIANTS.items():
        cfg = {"name": f"p3_v{v}_{tag}", "variant": v, "n_channels": ch, **BASE}
        with open(os.path.join(OUT, f"v{v}_{tag}.json"), "w") as h:
            json.dump(cfg, h, indent=2); h.write("\n")
        print(f"configs/paper3/v{v}_{tag}.json")


if __name__ == "__main__":
    main()
