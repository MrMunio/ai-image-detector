"""ONNX inference. Needs only onnxruntime, pillow and numpy.

    python -m ai_detector.inference photo1.jpg photo2.png
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ai_detector.preprocessing import canonicalise, five_crops, grid_crops, load_rgb
from ai_detector.transforms import SUITE, cap

MODELS = Path(__file__).resolve().parents[1] / "models"


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


class AIImageDetector:
    def __init__(self, models_dir=MODELS):
        models_dir = Path(models_dir)
        self.cfg = json.loads((models_dir / "config.json").read_text(encoding="utf8"))
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(self.cfg.get("threads", min(4, os.cpu_count() or 1)))
        self.session = ort.InferenceSession(str(models_dir / "model.onnx"), so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.crop_size = int(self.cfg.get("crop_size", 256))
        self.threshold = self.cfg["threshold"]
        self.margin = self.cfg["uncertain_margin"]
        self.size_mb = round(sum(p.stat().st_size for p in models_dir.glob("*.onnx")) / 1e6, 2)

        probe = self.cfg.get("probe")
        if probe is not None:
            self._p_mean = np.asarray(probe["mean"], dtype=np.float32)
            self._p_scale = np.asarray(probe["scale"], dtype=np.float32)
            self._p_coef = np.asarray(probe["coef"], dtype=np.float32).reshape(-1)
            self._p_intercept = float(np.asarray(probe["intercept"]).reshape(-1)[0])
        else:
            self._p_coef = None

        router = self.cfg.get("router")
        if router is not None:
            self.deg_session = ort.InferenceSession(str(models_dir / "deg_feats.onnx"), so, providers=["CPUExecutionProvider"])
            self.degraded_session = ort.InferenceSession(str(models_dir / "degraded.onnx"), so, providers=["CPUExecutionProvider"])
            self._r_mean = np.asarray(router["scaler_mean"], dtype=np.float32)
            self._r_scale = np.asarray(router["scaler_scale"], dtype=np.float32)
            self._r_coef = np.asarray(router["coef"], dtype=np.float32)
            self._r_intercept = np.asarray(router["intercept"], dtype=np.float32)
            self._r_clean_th = float(router["clean_threshold"])
        else:
            self.deg_session = None
            self.degraded_session = None

    def crops(self, im):
        im = canonicalise(im, self.cfg["long_side"])
        if self.cfg["crops"] in (4, 5):
            return five_crops(im, self.crop_size)[: self.cfg["crops"]]
        return grid_crops(im, 3)

    def _select_session(self, crops_f32: np.ndarray) -> tuple[ort.InferenceSession, str | None]:
        if self.deg_session is None:
            return self.session, None
        feats = self.deg_session.run(None, {"x": crops_f32})[0].mean(axis=0)
        z = (feats - self._r_mean) / self._r_scale
        logits = z @ self._r_coef.T + self._r_intercept
        logits = logits - logits.max()
        p_clean = float(np.exp(logits[0]) / np.exp(logits).sum())
        if p_clean >= self._r_clean_th:
            return self.session, f"Clean -> v4_gated_hyb ({p_clean * 100:.0f}%)"
        return self.degraded_session, f"Degraded -> v3_resnet18_lin ({p_clean * 100:.0f}% clean)"

    def _score_crops(self, im) -> tuple[np.ndarray, float, str | None]:
        crops_f32 = self.crops(im).astype(np.float32)
        sess, route_info = self._select_session(crops_f32)
        name = self.input_name if sess is self.session else "image"
        out = sess.run(None, {name: crops_f32})[0]
        if self._p_coef is None:
            logits = out.reshape(-1)
            scores = _sigmoid(logits)
            p = float(scores.mean())
        else:
            feats = out
            crop_logits = ((feats - self._p_mean) / self._p_scale) @ self._p_coef + self._p_intercept
            scores = _sigmoid(crop_logits)
            p = float(_sigmoid(crop_logits.mean()))
        return scores, p, route_info

    def crop_scores(self, im):
        return self._score_crops(im)[0]

    def score_image(self, im):
        return self._score_crops(im)[1]

    def verdict(self, p):
        if abs(p - self.threshold) < self.margin:
            return "Uncertain"
        return "AI-generated" if p >= self.threshold else "Real"

    def predict(self, source):
        t0 = time.perf_counter()
        im = load_rgb(source, self.cfg["long_side"] if self.cfg.get("jpeg_draft") else None)
        t1 = time.perf_counter()
        scores, p, route_info = self._score_crops(im)
        t2 = time.perf_counter()
        out = {"verdict": self.verdict(p), "probability_ai": round(p, 4), "label": int(p >= self.threshold),
               "crop_scores": [round(float(s), 4) for s in scores], "width": im.width, "height": im.height,
               "decode_ms": round((t1 - t0) * 1000, 1), "inference_ms": round((t2 - t1) * 1000, 1)}
        if route_info is not None:
            out["routed_to"] = route_info
        return out

    def robustness(self, source):
        """Score the image again after every transformation in the test suite."""
        im = cap(load_rgb(source), 1536)
        out = []
        for name, (fn, group) in SUITE.items():
            p = self._score_crops(fn(im))[1]
            out.append({"name": name, "group": group, "probability_ai": round(p, 4), "verdict": self.verdict(p)})
        return out


if __name__ == "__main__":
    det = AIImageDetector()
    for path in sys.argv[1:]:
        r = det.predict(path)
        print(f"{r['verdict']:13s} P(AI)={r['probability_ai']:.3f}  {r['inference_ms']} ms  {path}")
