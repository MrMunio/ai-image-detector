"""Export a trained checkpoint to models/model.onnx and check it matches PyTorch.

    python -m training.export --config robust
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from ai_detector.model import BACKBONES, Detector
from training.train import ROOT

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="robust")
    ap.add_argument("--out", default=str(ROOT / "models"))
    a = ap.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ck = torch.load(ROOT / "dev_space" / "scratch" / f"final_{a.config}.pt", weights_only=True)
    cfg = ck["cfg"]
    backbone = cfg.get("backbone", "mobilenet_v3_small")
    stem = cfg.get("stem", "1x1")
    head = cfg.get("head", "linear")
    npr = cfg.get("npr", False)
    srm_dir = cfg.get("srm_dir", False)
    net = Detector(pretrained=False, rgb=cfg["rgb"], scales=cfg["scales"],
                   backbone=backbone, stem=stem, head=head, npr=npr, srm_dir=srm_dir)
    net.load_state_dict(ck["state"])
    net.eval()
    x = torch.rand(5, 3, 256, 256) * 255
    path = str(out_dir / "model.onnx")
    torch.onnx.export(net, x, path, input_names=["image"], output_names=["logit"], opset_version=17,
                      dynamic_axes={"image": {0: "n"}, "logit": {0: "n"}})
    got = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})[0]
    diff = float(np.abs(got - net(x).detach().numpy()).max())
    assert diff < 1e-3, diff
    srm_tag = "SRM6" if srm_dir else "SRM"
    arch = f"{srm_tag}({','.join(map(str, cfg['scales']))}){'+NPR' if npr else ''} + {stem} + {BACKBONES[backbone][3]} + {head}"
    with open(out_dir / "config.json", "w") as fh:
        json.dump({"architecture": arch, "config": a.config, "backbone": backbone, "stem": stem, "head": head,
                   "npr": npr, "srm_dir": srm_dir, "long_side": cfg["side"], "crops": 5, "threshold": 0.5,
                   "uncertain_margin": 0.1}, fh, indent=1)
    print("exported", path, "max difference from PyTorch", diff)
