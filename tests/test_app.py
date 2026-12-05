import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


def _png_bytes(w=320, h=320) -> bytes:
    arr = np.random.default_rng(42).integers(0, 255, (h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


def test_list_and_switch_models():
    client = TestClient(app)
    res = client.get("/api/models")
    assert res.status_code == 200
    body = res.json()
    ids = [m["id"] for m in body["models"]]
    assert {"v1_robust", "v2_mnv3l", "v3_resnet18_lin", "v4_gated_hyb", "v4_hybrid_router"}.issubset(ids)
    original = body["active"]

    try:
        sel = client.post("/api/models/select", json={"model_id": "v1_robust"})
        assert sel.status_code == 200
        assert sel.json()["active"] == "v1_robust"
        assert client.get("/api/health").json()["model_id"] == "v1_robust"

        img = _png_bytes()
        pred_v1 = client.post("/api/predict", files={"file": ("t.png", img, "image/png")})
        assert pred_v1.status_code == 200
        assert pred_v1.json()["model_id"] == "v1_robust"

        pred_v2 = client.post("/api/predict?model=v2_mnv3l", files={"file": ("t.png", img, "image/png")})
        assert pred_v2.status_code == 200
        assert pred_v2.json()["model_id"] == "v2_mnv3l"

        pred_v4 = client.post("/api/predict?model=v4_hybrid_router", files={"file": ("t.png", img, "image/png")})
        assert pred_v4.status_code == 200
        assert pred_v4.json()["model_id"] == "v4_hybrid_router"
        assert "routed_to" in pred_v4.json()

        missing = client.post("/api/models/select", json={"model_id": "does_not_exist"})
        assert missing.status_code == 404
    finally:
        client.post("/api/models/select", json={"model_id": original})


@pytest.mark.parametrize("mid", ["v5_dinov2b_probe", "v6_dinov2b_sq"])
def test_probe_model_predicts(mid):
    """Frozen-ViT + linear-probe version: 224 px crops, probability from the mean crop logit."""
    client = TestClient(app)
    ids = [m["id"] for m in client.get("/api/models").json()["models"]]
    assert mid in ids
    res = client.post(f"/api/predict?model={mid}", files={"file": ("t.png", _png_bytes(600, 400), "image/png")})
    assert res.status_code == 200
    body = res.json()
    assert body["model_id"] == mid
    cfg = next(m["config"] for m in client.get("/api/models").json()["models"] if m["id"] == mid)
    assert len(body["crop_scores"]) == cfg["crops"]
    assert 0.0 <= body["probability_ai"] <= 1.0
    assert min(body["crop_scores"]) - 1e-3 <= body["probability_ai"] <= max(body["crop_scores"]) + 1e-3
