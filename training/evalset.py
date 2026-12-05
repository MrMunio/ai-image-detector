"""Build the test crops once: every image x every condition in the fixed suite.

Transformations are applied to a share-size copy (long side capped at 1536, the native
size of a ChatGPT image) for both classes. Otherwise a 24 MP photo would shrug off a blur
that visibly changes a 1.5 MP fake, and the test would flatter the detector.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ai_detector.preprocessing import canonicalise, grid_crops, load_rgb
from ai_detector.transforms import SUITE, cap
from training.build_augmented_dataset import ROOT, list_pairs

CACHE = ROOT / "dev_space" / "scratch"
NATIVE = "00 native file, untouched"
CONDITIONS = [NATIVE] + list(SUITE)
FIVE = [4, 0, 2, 6, 8]  # centre + corners inside the 3 x 3 grid
EXTERNAL = ROOT / "dataset" / "test_only" / "external"


def variants(path):
    native = load_rgb(path)
    share = cap(native, 1536)
    yield native
    for fn, _ in SUITE.values():
        yield fn(share)


def _crops(job):
    """uint8 array [conditions, 9, 3, 256, 256] at one working size (None = native)."""
    path, side = job
    return np.stack([grid_crops(canonicalise(v, side), 3) for v in variants(path)])


def _cached(name, paths, side):
    f = CACHE / f"{name}_{side or 'native'}.npy"
    if not f.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(8) as ex:
            np.save(f, np.stack(list(ex.map(_crops, [(p, side) for p in paths]))))
    return np.load(f, mmap_mode="r")


def pairs_set(side):
    """Returns crops, labels, pair ids. Order: real then fake for each pair."""
    items = [(i, lab, p) for i, r, f in list_pairs() for lab, p in ((0, r), (1, f))]
    c = _cached("pairs", [p for _, _, p in items], side)
    return c, np.array([l for _, l, _ in items]), np.array([i for i, _, _ in items])


def external_set(side):
    """Bhargav's 26 downloaded images. Never used for training or for choosing anything."""
    items = [(0, p) for p in sorted((EXTERNAL / "real").iterdir())]
    items += [(1, p) for p in sorted((EXTERNAL / "ai_chatgpt").iterdir())]
    c = _cached("external", [p for _, p in items], side)
    return c, np.array([l for l, _ in items]), [Path(p).name for _, p in items]


if __name__ == "__main__":
    print(pairs_set(1024)[0].shape, external_set(1024)[0].shape)
