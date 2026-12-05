"""Build a deployable model-version folder for the frozen-ViT + linear-probe detector.

  python -m training.export_fm --name v5_dinov2b_probe --k 6
  python -m training.export_fm --name v5_dinov2b_distill --k 6 --student dev_space/scratch/fm/student_dist_k6.pt
  python -m training.export_fm --name v6_dinov2b_sq --k 6 --crops 4 --smooth-alpha 0.7
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import timm
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from ai_detector.preprocessing import canonicalise, five_crops, load_rgb
from training.build_augmented_dataset import OUT as AUG, ROOT
from training.smoothquant import act_absmax, smooth


class Backbone(torch.nn.Module):
    """Truncated ViT backbone with built-in RGB [0..255] normalization."""

    def __init__(self, m: torch.nn.Module, mean, std) -> None:
        super().__init__()
        self.m = m
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = (image / 255.0 - self.mean) / self.std
        m = self.m
        x = m.patch_embed(x)
        x = m._pos_embed(x)
        x = m.patch_drop(x)
        x = m.norm_pre(x)
        for blk in m.blocks:
            x = blk(x)
        return x[:, m.num_prefix_tokens :].mean(1)


def main() -> None:
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--backbone", default="vit_base_patch14_reg4_dinov2.lvd142m")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--student", default=None)
    ap.add_argument("--crop", type=int, default=224)
    ap.add_argument("--crops", type=int, default=4)
    ap.add_argument("--long-side", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--fold-seed", type=int, default=7)
    ap.add_argument("--smooth-alpha", type=float, default=None)
    ap.add_argument("--calib-images", type=int, default=64)
    args = ap.parse_args()

    timm.layers.set_fused_attn(False)
    m = timm.create_model(args.backbone, pretrained=True, num_classes=0, img_size=args.crop)
    m.blocks = m.blocks[: args.k]
    if args.student:
        m.load_state_dict(torch.load(args.student, map_location="cpu")["student"])
    m.eval()

    cfg = m.pretrained_cfg
    net = Backbone(m, cfg["mean"], cfg["std"]).eval()

    with open(AUG / "manifest.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))

    if args.smooth_alpha is not None:
        calib_rows = random.Random(0).sample(rows, args.calib_images)
        cal = np.concatenate(
            [
                five_crops(canonicalise(load_rgb(AUG / r["file"]), args.long_side), args.crop)[: args.crops]
                for r in calib_rows
            ]
        ).astype(np.float32)
        stats = act_absmax(net, cal)
        smooth(net, stats, args.smooth_alpha)
        print(f"SmoothQuant alpha {args.smooth_alpha}: calibrated on {len(cal)} crops", flush=True)

    out_dir = ROOT / "models" / "versions" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = ROOT / "dev_space" / "scratch" / "fm" / "onnx" / f"{args.name}_fp32.onnx"
    tmp.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        net,
        torch.rand(1, 3, args.crop, args.crop) * 255,
        str(tmp),
        input_names=["image"],
        output_names=["features"],
        dynamic_axes={"image": {0: "n"}, "features": {0: "n"}},
        opset_version=17,
        do_constant_folding=True,
    )

    fp32_sess = ort.InferenceSession(str(tmp), providers=["CPUExecutionProvider"])
    max_diff = 0.0
    with torch.no_grad():
        for _ in range(2):
            inp = torch.rand(2, 3, args.crop, args.crop) * 255
            t_out = net(inp).numpy()
            o_out = fp32_sess.run(None, {"image": inp.numpy()})[0]
            max_diff = max(max_diff, float(np.max(np.abs(t_out - o_out))))
    print(f"fp32 torch vs ORT max abs diff: {max_diff:.2e}")

    model_proto = onnx.load(str(tmp))
    inits = {init.name for init in model_proto.graph.initializer}
    names = [
        n.name
        for n in model_proto.graph.node
        if n.op_type in ("MatMul", "Gemm")
        and any(i in inits for i in n.input)
        and (args.smooth_alpha is not None or "qkv" not in n.name)
    ]
    onnx_path = out_dir / "model.onnx"
    quantize_dynamic(
        str(tmp),
        str(onnx_path),
        weight_type=QuantType.QInt8,
        per_channel=True,
        nodes_to_quantize=names,
    )

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])

    feats, labels, pairs = [], [], []
    for i, row in enumerate(rows, 1):
        im = load_rgb(AUG / row["file"])
        crops = five_crops(canonicalise(im, args.long_side), args.crop)[: args.crops].astype(np.float32)
        feats.append(sess.run(None, {"image": crops})[0].mean(0))
        labels.append(1 if row["label"] == "fake" else 0)
        pairs.append(int(row["pair"]))
        if i % 100 == 0 or i == len(rows):
            print(f"extracted {i}/{len(rows)}", flush=True)

    X = np.stack(feats)
    y = np.asarray(labels, dtype=np.int64)
    pair_ids = np.asarray(pairs, dtype=np.int64)

    p = sorted(set(pairs))
    random.Random(args.fold_seed).shuffle(p)
    folds = [p[i::5] for i in range(5)]

    best_c, best_auc = None, -1.0
    for c in (0.01, 0.1, 1.0):
        oof = np.zeros(len(X), dtype=np.float64)
        for fold in folds:
            te = np.isin(pair_ids, fold)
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

    role = "distilled student" if args.student else "Frozen"
    quant = f"SmoothQuant alpha {args.smooth_alpha}, int8 all MatMuls" if args.smooth_alpha is not None else "int8 except qkv"
    cfg_out = {
        "architecture": f"{role} {args.backbone} first {args.k} blocks ({quant}) -> mean patch tokens -> linear probe",
        "config": args.name,
        "backbone": args.backbone,
        "blocks": args.k,
        "student": str(args.student) if args.student else None,
        "smooth_alpha": args.smooth_alpha,
        "long_side": args.long_side,
        "jpeg_draft": True,
        "crops": args.crops,
        "crop_size": args.crop,
        "threads": args.threads,
        "threshold": 0.5,
        "uncertain_margin": 0.1,
        "probe": {
            "mean": [round(float(v), 6) for v in scaler.mean_],
            "scale": [round(float(v), 6) for v in scaler.scale_],
            "coef": [round(float(v), 6) for v in clf.coef_[0]],
            "intercept": round(float(clf.intercept_[0]), 6),
            "C": best_c,
            "cv_auc": round(best_auc, 6),
        },
    }
    with open(out_dir / "config.json", "w") as fh:
        json.dump(cfg_out, fh, indent=1)

    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    elapsed = time.perf_counter() - t0
    print(f"exported {out_dir} | model.onnx {size_mb:.2f} MB | C={best_c} | cv_auc={best_auc:.4f} | {elapsed:.1f}s")


if __name__ == "__main__":
    main()
