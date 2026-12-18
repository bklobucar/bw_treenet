# coding:utf-8
"""Paper 3 data loader: the five input variants, computed on the fly from one RGBI tile per location.

Tiles: data/processed/paper3_rgbi/<city>/<tile>.tif (4 x uint8: R, G, B, NIR; scripts/68_paper3_cut_rgbi.py).
Labels: data/processed/<city>/tiles/labels/<tile>.tif (the existing labels; 255 = ignore, kept for the loss).
Split: data/splits/paper3_split_v3.csv (= v2 plus 6 Stockholm 2011 NIR-seam tiles excluded; scripts/70). Rows marked
`excluded` are never loaded, in any variant, so all variants use the same tiles: train 3,020, val 353, test 766.

Variants (results/paper3/strata_definitions.md):
    1  greyscale, band mean   floor((R + G + B) / 3)                      1 band; = the stored grey tiles (production)
    2  greyscale, BT.601      floor(0.299 R + 0.587 G + 0.114 B)          1 band; integer arithmetic, exact
    3  RGB                                                               3 bands
    4  RGBI                   R, G, B, NIR                               4 bands
    5  film-degraded grey     variant 1 + HistoricalDegradation          1 band
Variant 5: in `train` it is random, applied after the augmentations (as DegradeModern in 07_train_v18.py, v19).
In `val` / `test` it uses a generator seeded from (degrade_seed, tile id), so every run and every training seed
scores the same images. Output is 8-bit (truncated), returned like Forest_dataset: (int32 image (C, H, W), int64
label (H, W), file name).
"""
import csv, os, sys, zlib

import numpy as np
import tifffile
import torch
from torch.utils.data.dataset import Dataset

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
SPLIT_V2 = os.path.join(ROOT, "data", "splits", "paper3_split_v2.csv")
SPLIT_V3 = os.path.join(ROOT, "data", "splits", "paper3_split_v3.csv")
RGBI_ROOT = os.path.join(ROOT, "data", "processed", "paper3_rgbi")
LABEL_ROOT = os.path.join(ROOT, "data", "processed")
SPLITS = ("train", "val", "test")
VARIANT_BANDS = {1: 1, 2: 1, 3: 3, 4: 4, 5: 1}
VARIANT_NAMES = {1: "grey_mean", 2: "grey_bt601", 3: "rgb", 4: "rgbi", 5: "grey_film"}


def _degrader(seed=None):
    scripts = os.path.join(ROOT, "scripts")                 # the tracked copy (07_train_v18.py imports it from there)
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from historical_degradation import HistoricalDegradation
    return HistoricalDegradation(seed=seed)


def make_variant(rgbi, variant, rng=None, degrader=None):
    """rgbi: (4, H, W) uint8 -> (C, H, W) uint8 for variant 1-5. Variant 5 needs `degrader` (or `rng`, an int or
    Generator seed for a new HistoricalDegradation)."""
    if rgbi.ndim != 3 or rgbi.shape[0] != 4 or rgbi.dtype != np.uint8:
        raise ValueError(f"need (4, H, W) uint8, got {rgbi.shape} {rgbi.dtype}")
    r, g, b = (x.astype(np.uint32) for x in rgbi[:3])
    if variant in (1, 5):
        out = ((r + g + b) // 3).astype(np.uint8)[None]
        if variant == 5:
            if degrader is None:
                degrader = _degrader(rng)
            out = degrade(out, degrader)
        return out
    if variant == 2:
        return ((299 * r + 587 * g + 114 * b) // 1000).astype(np.uint8)[None]
    if variant == 3:
        return rgbi[:3].copy()
    if variant == 4:
        return rgbi.copy()
    raise ValueError(f"variant must be 1-5, got {variant}")


def degrade(grey, degrader):
    """(1, H, W) -> (1, H, W) uint8 via HistoricalDegradation (raw 0-255 float32, truncated to 8 bit)."""
    x = degrader(grey[0].astype(np.float32), is_modern=True)
    return np.clip(x, 0, 255).astype(np.uint8)[None]


def tile_seed(base, tile_id):
    return [int(base), zlib.crc32(tile_id.encode())]


class Paper3Dataset(Dataset):
    def __init__(self, split_csv=SPLIT_V3, split="train", variant=1, rgbi_root=RGBI_ROOT, label_root=LABEL_ROOT,
                 transform=None, degrade_seed=0, cities=None):
        """split: 'train', 'val', 'test', a list of these, or None for all three. `excluded` rows are always
        dropped; asking for them raises ValueError. transform: list of f(image, label) -> (image, label) on
        (C, H, W) uint8 and (H, W) arrays (util.augmentation classes)."""
        super().__init__()
        want = set(SPLITS) if split is None else ({split} if isinstance(split, str) else set(split))
        if not want <= set(SPLITS):
            raise ValueError(f"split must be among {SPLITS}, got {sorted(want)}; `excluded` tiles are never loaded")
        if variant not in VARIANT_BANDS:
            raise ValueError(f"variant must be 1-5, got {variant}")
        rows = [r for r in csv.DictReader(open(split_csv)) if r["split"] != "excluded" and r["split"] in want
                and (cities is None or r["city"] in cities)]
        self.rows = rows
        self.tile_ids = [r["tile_id"] for r in rows]
        self.variant, self.transform = variant, transform or []
        self.rgbi_root, self.label_root = rgbi_root, label_root
        self.degrade_seed = degrade_seed
        self.channels = VARIANT_BANDS[variant]
        self._train_degrader, self._pid = None, None

    def __len__(self):
        return len(self.rows)

    def read_rgbi(self, row):
        a = tifffile.imread(os.path.join(self.rgbi_root, row["city"], row["tile_id"] + ".tif"))
        if a.ndim != 3:
            raise ValueError(f"{row['tile_id']}: RGBI tile has shape {a.shape}")
        a = a.transpose(2, 0, 1) if a.shape[-1] == 4 else a          # (H, W, 4) contig -> (4, H, W)
        return np.ascontiguousarray(a)

    def read_label(self, row):
        lbl = np.squeeze(tifffile.imread(os.path.join(self.label_root, row["city"], "tiles", "labels",
                                                      row["tile_id"] + ".tif"))).copy()
        lbl[(lbl > 1) & (lbl != 255)] = 1                           # 255 = ignore, kept for the loss (Forest_dataset)
        return lbl

    def _degrader_for_train(self):
        if self._pid != os.getpid():                                # fresh entropy in every DataLoader worker
            self._train_degrader, self._pid = _degrader(None), os.getpid()
        return self._train_degrader

    def __getitem__(self, i):
        row = self.rows[i]
        rgbi, label = self.read_rgbi(row), self.read_label(row)
        train = row["split"] == "train"
        if self.variant == 5:
            image = make_variant(rgbi, 1)
            if not train:                                           # fixed per tile: same images for every seed
                image = degrade(image, _degrader(tile_seed(self.degrade_seed, row["tile_id"])))
        else:
            image = make_variant(rgbi, self.variant)
        for f in self.transform:
            image, label = f(image, label)
        if self.variant == 5 and train:                             # after the augmentations, as in v19
            image = degrade(np.asarray(image, dtype=np.uint8), self._degrader_for_train())
        return (torch.tensor(np.array(image, dtype="int32")), torch.tensor(np.array(label, dtype="int64")),
                row["tile_id"] + ".tif")
