"""Paper 3 configs: the five differ only in name, variant and n_channels, and n_channels matches the variant.

    python -m pytest tests/test_paper3_configs.py     or     python tests/test_paper3_configs.py
"""
import glob, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "BWTreeNet", "GuiTest"))
from util.paper3_dataset import VARIANT_BANDS          # noqa: E402

VARIANT_KEYS = {"name", "variant", "n_channels"}


def load():
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(ROOT, "configs", "paper3", "v*.json")))]


def test_five_configs_identical_but_variant():
    cfgs = load()
    assert sorted(c["variant"] for c in cfgs) == [1, 2, 3, 4, 5]
    strip = lambda c: {k: v for k, v in c.items() if k not in VARIANT_KEYS}
    assert all(strip(c) == strip(cfgs[0]) for c in cfgs)
    assert all(VARIANT_BANDS[c["variant"]] == c["n_channels"] for c in cfgs)


def test_recipe_values():
    c = load()[0]
    assert c["split_csv"].endswith("paper3_split_v3.csv") and c["seeds"] == [42, 43, 44]
    assert (c["epochs"], c["batch_size"], c["optimizer"]["lr"], c["early_stopping"]["patience"]) == (80, 8, 0.001, 10)
    assert [a["name"] for a in c["augmentations"]] == ["RandomFlip", "RandomBrightness", "RandomNoise", "RandomBlur",
                                                       "RandomDistortion", "RandomScratch", "RandomRoll"]


if __name__ == "__main__":
    for t in (test_five_configs_identical_but_variant, test_recipe_values):
        t(); print("ok ", t.__name__)
