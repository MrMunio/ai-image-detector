"""Pair-grouped cross-validation of a frozen-backbone + linear-probe version (made by training.export_fm).
The backbone ONNX is fixed; for each fold the probe is retrained on the augmented copies of the training pairs only and
tested on the 19-condition suite of the held-out pairs' original files. This is the success check for a new generator:
collect mirror pairs -> training.build_augmented_dataset -> training.export_fm -> training.cv_fm.

  python -m training.cv_fm --version v5_dinov2b_probe [--fold-seeds 7,8,9,10,11]
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from ai_detector.preprocessing import canonicalise, five_crops, load_rgb
from training.build_augmented_dataset import OUT as AUG, ROOT, list_pairs
from training.evalset import CONDITIONS, variants
from training.train import folds

GROUPS = {
    "clean": [0, 1, 5, 6, 7, 10, 15, 16, 17],
    "compressed": [2, 3, 4, 11, 12, 13, 14, 18],
    "noisy": [8, 9],
}
CS = (0.01, 0.1, 1.0)
CACHE = ROOT / "dev_space" / "scratch" / "cv_fm"
RESULTS = ROOT / "dev_space" / "results" / "cv_fm"


def load_version(name: str) -> tuple[ort.InferenceSession, dict[str, Any]]:
    """Load the ONNX backbone session and config.json for a versioned model."""
    vdir = ROOT / "models" / "versions" / name
    with open(vdir / "config.json") as fh:
        cfg = json.load(fh)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 16
    sess = ort.InferenceSession(str(vdir / "model.onnx"), opts, providers=["CPUExecutionProvider"])
    return sess, cfg


def embed(sess: ort.InferenceSession, cfg: dict[str, Any], im: Any) -> np.ndarray:
    """Compute the mean crop embedding [D] float32 for one RGB image."""
    x = five_crops(canonicalise(im, cfg["long_side"]), cfg["crop_size"])[: cfg["crops"]].astype(np.float32)
    return sess.run(None, {sess.get_inputs()[0].name: x})[0].mean(0)


def features(name: str, sess: ort.InferenceSession, cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Extract or load cached train and 19-condition suite embeddings."""
    cache_path = CACHE / f"{name}.npz"
    if cache_path.exists():
        with np.load(cache_path) as z:
            return dict(z)

    with open(AUG / "manifest.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))

    X_train, y_train, pair_train = [], [], []
    for i, row in enumerate(rows, 1):
        X_train.append(embed(sess, cfg, load_rgb(AUG / row["file"])))
        y_train.append(1 if row["label"] == "fake" else 0)
        pair_train.append(int(row["pair"]))
        if i % 100 == 0 or i == len(rows):
            print(f"train {i}/{len(rows)}", flush=True)

    pairs = list_pairs()
    X_suite, y_suite, pair_suite = [], [], []
    for idx, (pid, real, fake) in enumerate(pairs, 1):
        for lab, path in ((0, real), (1, fake)):
            X_suite.append(np.stack([embed(sess, cfg, v) for v in variants(path)]))
            y_suite.append(lab)
            pair_suite.append(pid)
        print(f"suite pair {pid} ({idx}/{len(pairs)})", flush=True)

    data = {
        "X_train": np.stack(X_train).astype(np.float32),
        "y_train": np.asarray(y_train, dtype=np.int64),
        "pair_train": np.asarray(pair_train, dtype=np.int64),
        "X_suite": np.stack(X_suite).astype(np.float32),
        "y_suite": np.asarray(y_suite, dtype=np.int64),
        "pair_suite": np.asarray(pair_suite, dtype=np.int64),
    }
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **data)
    return data


def fit_probe(
    X: np.ndarray, y: np.ndarray, pairs: np.ndarray
) -> tuple[StandardScaler, LogisticRegression, float]:
    """Pick C via inner pair-grouped 5-fold CV and fit the scaler + probe on all rows."""
    inner_folds = folds(np.unique(pairs), n=5, seed=7)
    best_c, best_auc = CS[0], -1.0
    for c in CS:
        oof = np.zeros(len(X), dtype=np.float64)
        for fold in inner_folds:
            te = np.isin(pairs, fold)
            sc = StandardScaler()
            X_tr = sc.fit_transform(X[~te])
            clf = LogisticRegression(C=c, max_iter=3000)
            clf.fit(X_tr, y[~te])
            oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
        score = float(roc_auc_score(y, oof))
        if score > best_auc:
            best_c, best_auc = c, score

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    clf = LogisticRegression(C=best_c, max_iter=3000)
    clf.fit(X_scaled, y)
    return scaler, clf, best_c


def summarise(prob: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Compute per-condition and summary metrics from [n_img, 19] probabilities."""
    per_condition: dict[str, dict[str, float]] = {}
    accs, aucs, fas = [], [], []
    for j, name in enumerate(CONDITIONS):
        p = prob[:, j]
        pred = p >= 0.5
        auc = float(roc_auc_score(y, p))
        acc = float(np.mean(pred == y))
        fa = float(np.mean(p[y == 0] >= 0.5))
        recall = float(np.mean(p[y == 1] >= 0.5))
        per_condition[name] = {
            "acc": round(acc, 4),
            "auc": round(auc, 4),
            "fa": round(fa, 4),
            "recall": round(recall, 4),
        }
        accs.append(acc)
        aucs.append(auc)
        fas.append(fa)

    summary: dict[str, float] = {
        "acc": round(float(np.mean(accs)), 4),
        "auc": round(float(np.mean(aucs)), 4),
        "fa": round(float(np.mean(fas)), 4),
    }
    for g, idxs in GROUPS.items():
        summary[f"{g}_acc"] = round(float(np.mean([accs[i] for i in idxs])), 4)
    return {"summary": summary, "per_condition": per_condition}


def main() -> None:
    """Run pair-grouped CV across fold seeds and save JSON metrics."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--fold-seeds", default="7,8,9,10,11")
    args = ap.parse_args()
    fold_seeds = [int(s) for s in args.fold_seeds.split(",") if s.strip()]

    t0 = time.perf_counter()
    sess, cfg = load_version(args.version)
    d = features(args.version, sess, cfg)
    X_train, y_train, pair_train = d["X_train"], d["y_train"], d["pair_train"]
    X_suite, y_suite, pair_suite = d["X_suite"], d["y_suite"], d["pair_suite"]
    D = X_suite.shape[-1]
    n_img = len(y_suite)

    runs = []
    for s in fold_seeds:
        prob = np.zeros((n_img, len(CONDITIONS)), dtype=np.float64)
        for test in folds(np.unique(pair_train), n=5, seed=s):
            tr = ~np.isin(pair_train, test)
            te = np.isin(pair_suite, test)
            scaler, clf, _ = fit_probe(X_train[tr], y_train[tr], pair_train[tr])
            prob[te] = clf.predict_proba(scaler.transform(X_suite[te].reshape(-1, D)))[:, 1].reshape(
                -1, len(CONDITIONS)
            )
        res = summarise(prob, y_suite)
        runs.append(res)
        sm = res["summary"]
        print(
            f"seed {s}: acc {sm['acc']:.3f} auc {sm['auc']:.3f} fa {sm['fa']:.3f} "
            f"clean {sm['clean_acc']:.3f} compressed {sm['compressed_acc']:.3f} noisy {sm['noisy_acc']:.3f}",
            flush=True,
        )

    mean_summary = {
        k: round(float(np.mean([r["summary"][k] for r in runs])), 4) for k in runs[0]["summary"]
    }
    mean_per_condition = {
        name: {
            m: round(float(np.mean([r["per_condition"][name][m] for r in runs])), 4)
            for m in ("acc", "auc", "fa", "recall")
        }
        for name in CONDITIONS
    }

    print(
        f"mean  : acc {mean_summary['acc']:.3f} auc {mean_summary['auc']:.3f} fa {mean_summary['fa']:.3f} "
        f"clean {mean_summary['clean_acc']:.3f} compressed {mean_summary['compressed_acc']:.3f} "
        f"noisy {mean_summary['noisy_acc']:.3f}"
    )
    for name in CONDITIONS:
        c = mean_per_condition[name]
        print(f"{name:<40} acc {c['acc']:.3f} auc {c['auc']:.3f} fa {c['fa']:.3f}")

    elapsed = time.perf_counter() - t0
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS / f"{args.version}.json"
    out_path.write_text(
        json.dumps(
            {
                "version": args.version,
                "fold_seeds": fold_seeds,
                "n_pairs": int(len(np.unique(pair_train))),
                "mean": mean_summary,
                "per_condition": mean_per_condition,
                "per_seed": [r["summary"] for r in runs],
                "seconds": round(elapsed, 2),
            },
            indent=2,
        )
    )
    print(f"{out_path} ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
