"""Multiply the 20 mirror pairs: dataset/train/{real images,Ai images} -> dataset/train/augmented.

Each pair gets FACTOR variants. The real and the fake of a pair always receive the same
transformation with the same random parameters, so no transformation can act as a clue.

    python -m training.build_augmented_dataset --factor 20
"""
import argparse
import csv
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ai_detector.preprocessing import canonicalise, load_rgb
from ai_detector.transforms import AUGMENTATIONS, augment

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "train"
OUT = DATA / "augmented"
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def list_pairs():
    """[(pair_id, real_path, fake_path)] matched on the number in the file name."""
    real = {int(p.stem): p for p in (DATA / "real images").iterdir() if p.suffix.lower() in EXTS}
    fake = {int(p.stem.split("_")[0]): p for p in (DATA / "Ai images").iterdir() if p.suffix.lower() in EXTS}
    assert real.keys() == fake.keys(), f"unpaired images: {real.keys() ^ fake.keys()}"
    return [(i, real[i], fake[i]) for i in sorted(real)]


def recipe(pair_id, factor):
    """One clean copy first, then every family in turn with fresh random parameters."""
    kinds = list(AUGMENTATIONS)
    return [(kinds[k % len(kinds)], pair_id * 1000 + k) for k in range(factor)]


def make_one(job):
    pair_id, label, path, factor = job
    im = load_rgb(path)
    rows = []
    for k, (kind, seed) in enumerate(recipe(pair_id, factor)):
        out = canonicalise(augment(im, kind, seed))
        name = f"{label}/{pair_id:02d}_{k:02d}_{kind}.png"  # PNG: no second, hidden compression
        out.save(OUT / name, compress_level=1)
        rows.append([name, pair_id, label, kind, seed])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--factor", type=int, default=20)
    args = ap.parse_args()
    if OUT.exists():
        shutil.rmtree(OUT)
    for d in ("real", "fake"):
        (OUT / d).mkdir(parents=True)
    jobs = [(i, lab, p, args.factor) for i, r, f in list_pairs() for lab, p in (("real", r), ("fake", f))]
    with ProcessPoolExecutor(8) as ex:
        rows = [row for part in ex.map(make_one, jobs) for row in part]
    with open(OUT / "manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "pair", "label", "kind", "seed"])
        w.writerows(rows)
    print(f"{len(jobs)} source images x {args.factor} = {len(rows)} training images in {OUT}")


if __name__ == "__main__":
    main()
