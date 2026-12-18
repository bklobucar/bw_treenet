"""BWTreeNet with n_channels = 1, 3 or 4 (Paper 3 variants), started from 1-band weights.

At initialisation (first conv inflated by inflate_input_weights: w/3 on R, G, B, 0 on NIR), RGB input with R = G = B,
and RGBI input with R = G = B and any NIR, give the same output as the 1-band model on that grey band. Checked for a
fresh v19-recipe initialisation (torch.manual_seed) and, where present, the v19 production weights.
"Same" is up to float32 rounding: w/3 summed over three bands is not bit-identical to w. The model outputs softmax
probabilities; the tolerance is 1e-5 with TF32 off (measured: ~1e-6; with TF32 on, the default for convs on Ampere+
GPUs, ~2.5e-4). The class map must agree wherever the two probabilities are not tied (|p1 - p0| > 1e-4).

    python -m pytest tests/test_model_channels.py     or     python tests/test_model_channels.py
    (bwtreenet env; uses the GPU if there is one, else CPU; input must be 1000 x 1000, fixed by SharpConnect)
"""
import os, sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "BWTreeNet", "GuiTest"))
from model.BWTreeNet import BWTreeNet, inflate_input_weights, FIRST_CONV   # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
V19 = os.path.join(ROOT, "models", "bwtreenet_v19_best.pt")
TOL = 1e-5
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


def grey_tile(seed=0):
    """(1, 1, 1000, 1000) float tile of integer grey values with some structure."""
    import cv2
    r = np.random.default_rng(seed)
    a = cv2.GaussianBlur(r.uniform(0, 1, (1000, 1000)).astype(np.float32), (0, 0), 4)
    a = np.floor(20 + 200 * (a - a.min()) / np.ptp(a))
    return torch.from_numpy(a)[None, None].to(DEV)


def models(state):
    out = {}
    for c in (1, 3, 4):
        m = BWTreeNet(2, n_channels=c)
        m.load_state_dict(inflate_input_weights(state, c), strict=True)
        out[c] = m.to(DEV).eval()
    return out


def check_equivalent(state, seed=0):
    ms = models(state)
    g = grey_tile(seed)
    nir = torch.from_numpy(np.random.default_rng(seed + 1).integers(0, 256, (1, 1, 1000, 1000)).astype(np.float32)).to(DEV)
    with torch.no_grad():
        y1 = ms[1](g)
        y3 = ms[3](g.repeat(1, 3, 1, 1))
        y4 = ms[4](torch.cat([g.repeat(1, 3, 1, 1), nir], dim=1))
    d3, d4 = (y3 - y1).abs().max().item(), (y4 - y1).abs().max().item()
    assert y1.shape == y3.shape == y4.shape == (1, 2, 1000, 1000)
    assert d3 < TOL and d4 < TOL, (d3, d4)
    clear = (y1[:, 1] - y1[:, 0]).abs() > 1e-4
    for y in (y3, y4):
        assert torch.equal(y1.argmax(1)[clear], y.argmax(1)[clear])
    return d3, d4


def test_inflate_first_conv_only():
    torch.manual_seed(0)
    sd = BWTreeNet(2).state_dict()
    for c in (3, 4):
        new = inflate_input_weights(sd, c)
        w, w2 = sd[FIRST_CONV], new[FIRST_CONV]
        assert w2.shape == (w.shape[0], c, 3, 3)
        assert torch.allclose(w2[:, :3].sum(1, keepdim=True), w, atol=1e-7)
        assert all(torch.equal(w2[:, i], w[:, 0] / 3) for i in range(3))
        if c == 4:
            assert torch.count_nonzero(w2[:, 3]) == 0
        assert all(torch.equal(new[k], v) for k, v in sd.items() if k != FIRST_CONV)
    assert inflate_input_weights(sd, 1)[FIRST_CONV] is sd[FIRST_CONV]


def test_bad_channel_counts_refused():
    for bad in (0, 2, 5):
        try:
            BWTreeNet(2, n_channels=bad); raise AssertionError(bad)
        except ValueError:
            pass
    m = BWTreeNet(2, n_channels=3).to(DEV).eval()
    try:
        m(torch.zeros(1, 1, 1000, 1000, device=DEV)); raise AssertionError("1-band input to a 3-band model")
    except ValueError:
        pass


def test_rgb_and_rgbi_equal_grey_model_at_init():
    torch.manual_seed(0)                                   # fresh v19-recipe initialisation (from scratch)
    print("fresh init: max |prob diff| RGB %.2e, RGBI %.2e" % check_equivalent(BWTreeNet(2).state_dict()))


def test_rgb_and_rgbi_equal_grey_model_from_v19_weights():
    if not os.path.exists(V19):
        print("skip: no", V19); return
    sd = torch.load(V19, map_location="cpu")
    print("v19 weights: max |prob diff| RGB %.2e, RGBI %.2e" % check_equivalent(sd, seed=3))


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t(); print("ok ", t.__name__)
    print(f"{len(tests)} passed")
