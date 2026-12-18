"""Augmentations on multi-band (C, H, W) arrays, and the Paper 3 loader variants (synthetic data only).

(a) RandomFlip, RandomBlur, RandomDistortion, RandomRoll, RandomBrightness and RandomScratch keep all C bands, and
    transform every band exactly as they transform that band alone with the same random state (so a 4-band tile gets
    one flip / blur / distortion / roll, not one per band, and no band is dropped); the label moves with them.
(b) Paper3Dataset: variant 1 = floor((R+G+B)/3), 2 = floor(BT.601), 3 = RGB, 4 = RGBI, 5 = degraded variant 1, fixed
    per tile outside train; rows marked `excluded` in the split are never loaded.

    python -m pytest tests/test_augment_multiband.py      or, without pytest:
    python tests/test_augment_multiband.py                (bwtreenet env: numpy, cv2, albumentations, tifffile, torch)
"""
import contextlib, csv, os, random, sys, tempfile

import numpy as np
import tifffile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "BWTreeNet", "GuiTest"))
from util.augmentation import (RandomFlip, RandomBlur, RandomDistortion, RandomRoll,   # noqa: E402
                               RandomBrightness, RandomScratch)
from util.paper3_dataset import Paper3Dataset, make_variant, VARIANT_BANDS            # noqa: E402

H = W = 200          # RandomScratch needs >= 100 px (its crop height can round to 0 below that)
AUGS = {"flip": lambda: RandomFlip(prob=1), "blur": lambda: RandomBlur(prob=1),
        "distortion": lambda: RandomDistortion(prob=1), "roll": lambda: RandomRoll(prob=1),
        "brightness": lambda: RandomBrightness(prob=1), "scratch": lambda: RandomScratch(prob=1)}


@contextlib.contextmanager
def seeded(seed):
    """Make one augmentation call reproducible: np.random / random global state, and the generators albumentations
    creates unseeded inside each call (np.random.default_rng(None), random.Random(None))."""
    rng0, Rand0 = np.random.default_rng, random.Random

    class _R(Rand0):
        def __init__(self, x=None):
            super().__init__(seed if x is None else x)

    np.random.default_rng = lambda s=None: rng0(seed if s is None else s)
    random.Random = _R
    np.random.seed(seed); random.seed(seed)
    try:
        yield
    finally:
        np.random.default_rng, random.Random = rng0, Rand0


def texture(seed, c):
    """c smooth, distinct uint8 bands in 1..255 (no zeros, so constant-0 borders are the only zeros)."""
    import cv2
    r = np.random.default_rng(seed)
    bands = [cv2.GaussianBlur(r.uniform(0, 1, (H, W)).astype(np.float32), (0, 0), 3) for _ in range(c)]
    return np.stack([(1 + 254 * (b - b.min()) / (np.ptp(b) + 1e-6)).astype(np.uint8) for b in bands])


def label_for(img):
    return (img[0] > 128).astype(np.uint8)


def run(aug, img, lbl, seed):
    with seeded(seed):
        return aug()(img.copy(), lbl.copy())


def test_all_bands_kept_and_transformed_identically():
    for name, aug in AUGS.items():
        for seed in range(6):
            img = texture(seed, 4); lbl = label_for(img)
            out, olbl = run(aug, img, lbl, 100 + seed)
            assert out.shape == (4, H, W) and out.dtype == np.uint8, (name, out.shape)
            assert olbl.shape == (H, W), name
            for c in range(4):
                one, one_lbl = run(aug, img[c:c + 1], lbl, 100 + seed)
                assert one.shape == (1, H, W), name
                assert np.array_equal(out[c], one[0]), f"{name}, seed {seed}: band {c} differs from band-alone run"
                assert np.array_equal(olbl, one_lbl), f"{name}, seed {seed}: label differs"


def test_identical_bands_stay_identical():
    for name, aug in AUGS.items():
        for seed in range(4):
            img = np.repeat(texture(seed, 1), 4, axis=0); lbl = label_for(img)
            out, _ = run(aug, img, lbl, seed)
            assert all(np.array_equal(out[0], out[c]) for c in range(1, 4)), name


def test_three_band_and_single_band_layouts():
    for name, aug in AUGS.items():
        img = texture(7, 3); lbl = label_for(img)
        assert run(aug, img, lbl, 3)[0].shape == (3, H, W), name
        assert run(aug, img[:1], lbl, 3)[0].shape == (1, H, W), name


def test_geometric_transforms_move_bands_and_label_together():
    """With band c = label * (40 + 50 c), flips and rolls (nearest, no blending) keep band c == label * (40 + 50 c)."""
    lbl = (texture(11, 1)[0] > 128).astype(np.uint8)
    img = np.stack([lbl * (40 + 50 * c) for c in range(4)]).astype(np.uint8)
    for seed in range(10):
        for name in ("roll",):
            out, olbl = run(AUGS[name], img, lbl, seed)
            for c in range(4):
                assert np.array_equal(out[c], olbl * (40 + 50 * c)), (name, seed, c)
        with seeded(seed):                                   # flips only (the rotate branch interpolates)
            import albumentations as A
            t = A.HorizontalFlip(p=1)(image=img.transpose(1, 2, 0), mask=lbl)
        for c in range(4):
            assert np.array_equal(t["image"][..., c], t["mask"] * (40 + 50 * c))


# ── Paper 3 loader ───────────────────────────────────────────────────────────

def _fake_project(tmp):
    rng = np.random.default_rng(0)
    rows = [("gtb_100000_6400000", "gtb", "train"), ("gtb_100500_6400000", "gtb", "val"),
            ("sth_600000_6500000", "sth", "test"), ("sth_600500_6500000", "sth", "excluded")]
    for tid, city, _ in rows:
        os.makedirs(f"{tmp}/rgbi/{city}", exist_ok=True); os.makedirs(f"{tmp}/proc/{city}/tiles/labels", exist_ok=True)
        os.makedirs(f"{tmp}/proc/{city}/tiles/images", exist_ok=True)
        rgbi = rng.integers(0, 256, (4, 64, 64), dtype=np.uint8)
        rgbi[:, 0, :4] = [[255, 255, 254, 9], [255, 254, 254, 9], [1, 1, 0, 9], [0, 0, 1, 9]]   # floor edge cases
        tifffile.imwrite(f"{tmp}/rgbi/{city}/{tid}.tif", rgbi.transpose(1, 2, 0), planarconfig="contig")
        tifffile.imwrite(f"{tmp}/proc/{city}/tiles/labels/{tid}.tif", (rgbi[3] > 128).astype(np.uint8))
        tifffile.imwrite(f"{tmp}/proc/{city}/tiles/images/{tid}.tif",
                         ((rgbi[0].astype(np.uint16) + rgbi[1] + rgbi[2]) // 3).astype(np.uint8))
    with open(f"{tmp}/split.csv", "w", newline="") as h:
        w = csv.writer(h); w.writerow(["tile_id", "city", "block_id", "split"])
        w.writerows([(t, c, "x", s) for t, c, s in rows])
    return rows


def _ds(tmp, split, variant, **kw):
    return Paper3Dataset(f"{tmp}/split.csv", split, variant, rgbi_root=f"{tmp}/rgbi",
                         label_root=f"{tmp}/proc", **kw)


def test_variants_definitions():
    rgbi = np.random.default_rng(1).integers(0, 256, (4, 50, 50), dtype=np.uint8)
    r, g, b = (x.astype(np.int64) for x in rgbi[:3])
    v1 = make_variant(rgbi, 1)
    assert v1.shape == (1, 50, 50) and v1.dtype == np.uint8
    assert np.array_equal(v1[0], np.floor((r + g + b) / 3).astype(np.uint8))
    v2 = make_variant(rgbi, 2)
    assert np.array_equal(v2[0], np.floor(0.299 * r + 0.587 * g + 0.114 * b + 1e-9).astype(np.uint8))
    assert np.array_equal(make_variant(rgbi, 3), rgbi[:3]) and np.array_equal(make_variant(rgbi, 4), rgbi)
    assert {k: make_variant(rgbi, k, rng=np.random.default_rng(0)).shape[0] for k in range(1, 6)} == VARIANT_BANDS
    # BT.601 exact on the weights' worst cases: integer arithmetic, no float rounding at .5 / .999
    edge = np.array([[255], [255], [255], [0]], np.uint8).reshape(4, 1, 1)
    assert make_variant(edge, 2)[0, 0, 0] == 255 and make_variant(edge, 1)[0, 0, 0] == 255


def test_loader_reproduces_stored_grey_and_filters_excluded():
    with tempfile.TemporaryDirectory() as tmp:
        rows = _fake_project(tmp)
        everything = _ds(tmp, None, 1)
        assert len(everything) == 3 and "sth_600500_6500000" not in everything.tile_ids      # excluded dropped
        assert [len(_ds(tmp, s, 1)) for s in ("train", "val", "test")] == [1, 1, 1]
        try:
            _ds(tmp, "excluded", 1); raise AssertionError("excluded split must be refused")
        except ValueError:
            pass
        for i, tid in enumerate(everything.tile_ids):
            img, lbl, name = everything[i]
            city = tid.split("_")[0]
            stored = tifffile.imread(f"{tmp}/proc/{city}/tiles/images/{tid}.tif")
            assert name == tid + ".tif" and img.shape == (1, 64, 64) and lbl.shape == (64, 64)
            assert np.array_equal(img.numpy()[0], stored), tid
        for v, c in VARIANT_BANDS.items():
            assert _ds(tmp, "val", v)[0][0].shape == (c, 64, 64)


def test_variant5_fixed_outside_train():
    with tempfile.TemporaryDirectory() as tmp:
        _fake_project(tmp)
        a, b = _ds(tmp, "val", 5), _ds(tmp, "val", 5)
        x1, x2 = a[0][0].numpy(), b[0][0].numpy()
        assert np.array_equal(x1, x2) and np.array_equal(x1, a[0][0].numpy())              # same per tile, any run
        assert not np.array_equal(x1, _ds(tmp, "val", 1)[0][0].numpy())                    # it is degraded
        assert x1.dtype == np.int32 and x1.min() >= 0 and x1.max() <= 255


def test_loader_augments_all_bands():
    with tempfile.TemporaryDirectory() as tmp:
        _fake_project(tmp)
        plain = _ds(tmp, "train", 4)[0][0].numpy()
        aug = _ds(tmp, "train", 4, transform=[lambda im, lb: (im[:, ::-1, :].copy(), lb[::-1, :].copy())])
        img, lbl, _ = aug[0]
        assert img.shape == (4, 64, 64) and np.array_equal(img.numpy(), plain[:, ::-1, :])


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t(); print("ok ", t.__name__)
    print(f"{len(tests)} passed")
