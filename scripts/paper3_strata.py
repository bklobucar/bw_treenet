#!/usr/bin/env python3
"""paper3_strata.py -- stratum masks for the Paper 3 evaluation (definitions: results/paper3/strata_definitions.md).

Functions only; nothing runs on the data yet. All masks are on the 0.5 m tile grid and are computed once per tile,
then used unchanged for every input variant. Needs numpy and scipy.
    python3 scripts/paper3_strata.py        # self-test on synthetic arrays, reads no data
"""
import numpy as np
from scipy.ndimage import convolve, distance_transform_edt, label, uniform_filter

RES = 0.5
SIZE_EDGES = (25.0, 100.0, 500.0)                 # m2
SIZE_NAMES = ("<25", "25-100", "100-500", ">500")
IGNORE = 255


def patch_size_classes(lab, res=RES, edges=SIZE_EDGES):
    """Size class of every canopy pixel from 8-connected label patches.

    Returns (cls, cut): cls is uint8, 0 = no canopy, 1..4 = SIZE_NAMES; cut is True on patches that touch the tile
    edge, whose true size is unknown unless already in the largest class (leave cls 1-3 & cut out of the size strata).
    """
    can = lab == 1
    lb, n = label(can, np.ones((3, 3), int))
    area = np.bincount(lb.ravel(), minlength=n + 1) * res**2
    k = (np.digitize(area, edges) + 1).astype(np.uint8)
    k[0] = 0
    cut = np.zeros(n + 1, bool)
    cut[np.unique(np.concatenate([lb[0], lb[-1], lb[:, 0], lb[:, -1]]))] = True
    cut[0] = False
    return k[lb], cut[lb]


def stand_class(lab, res=RES, radius=50.0, closed=0.60, open_=0.30, cell=5.0):
    """1 = open / street-tree setting, 2 = intermediate, 3 = closed stand, from the canopy share within `radius` m.
    255 in the label is left out of the share. Defined for all pixels, so false positives can be stratified too."""
    f = int(round(cell / res)); h, w = lab.shape
    assert h % f == 0 and w % f == 0
    cells = lambda a: a.reshape(h // f, f, w // f, f).mean((1, 3), dtype=np.float32)
    k = int(radius // cell)
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    disc = ((yy**2 + xx**2) * cell**2 <= radius**2).astype(np.float32)
    share = convolve(cells(lab == 1), disc, mode="constant") / np.maximum(
        convolve(cells(lab != IGNORE), disc, mode="constant"), 1e-6)
    out = np.where(share >= closed, 3, np.where(share < open_, 1, 2)).astype(np.uint8)
    return np.kron(out, np.ones((f, f), np.uint8))


def otsu(values):
    """Otsu threshold of uint8 values; use the pooled training tiles of one flight."""
    p = np.bincount(np.asarray(values, np.uint8).ravel(), minlength=256).astype(float)
    p /= p.sum()
    w, m = np.cumsum(p), np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        return int(np.nanargmax((m[-1] * w - m)**2 / (w * (1 - w))))


def shadow_mask(rgb, threshold, water=None, min_m2=4.0, res=RES):
    """Shadow = dark (V = max(R, G, B), 3 x 3 mean, <= threshold of the flight) and not greenish or reddish
    (B >= G - 5 and B >= R: shade is lit by blue sky, dark conifers are not), without water, patches >= min_m2.
    rgb: (3, H, W) uint8."""
    r, g, b = (uniform_filter(x.astype(np.float32), 3) for x in rgb)
    m = (np.maximum(np.maximum(r, g), b) <= threshold) & (b >= g - 5) & (b >= r)
    if water is not None:
        m &= ~water
    lb, n = label(m)
    keep = np.bincount(lb.ravel(), minlength=n + 1) * res**2 >= min_m2
    keep[0] = False
    return keep[lb]


def near(mask, metres, res=RES):
    """pixels within `metres` of mask (mask included), e.g. canopy next to lawn: (lab == 1) & near(lawn, 5)"""
    return distance_transform_edt(~mask) * res <= metres if mask.any() else np.zeros(mask.shape, bool)


if __name__ == "__main__":
    a = np.zeros((1000, 1000), np.uint8)
    a[10:16, 10:16] = 1; a[100:120, 100:110] = 1; a[200:230, 200:230] = 1; a[400:900, 400:900] = 1; a[0:4, 500:504] = 1
    c, cut = patch_size_classes(a)
    assert [c[12, 12], c[110, 105], c[210, 210], c[500, 500], c[0, 0]] == [1, 2, 3, 4, 0]
    assert cut[1, 501] and not cut[12, 12] and not cut[300, 300]
    s = stand_class(a)
    assert s[650, 650] == 3 and s[12, 12] == 1 and s.shape == a.shape
    rgb = np.full((3, 100, 100), 150, np.uint8); rgb[:, 20:40, 20:40] = np.array([20, 24, 30])[:, None, None]
    rgb[:, 60:80, 60:80] = np.array([25, 45, 20])[:, None, None]
    t = otsu(rgb.max(0)); m = shadow_mask(rgb, t)
    assert m[30, 30] and not m[70, 70] and not m[5, 5], t
    assert near(a == 1, 5)[12, 20] and not near(a == 1, 5)[12, 40]
    print("self-test ok")
