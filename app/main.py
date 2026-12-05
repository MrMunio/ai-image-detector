"""FastAPI test bench:  python -m uvicorn app.main:app --port 8010  ->  http://localhost:8010"""
import json
import threading
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from ai_detector.inference import AIImageDetector

MAX_BYTES = 30 * 1024 * 1024
PAGE = Path(__file__).parent / "static" / "index.html"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def discover_models() -> tuple[dict[str, Path], str]:
    """Return ({model_id: dir}, default_active_id) from models/versions/ and models/."""
    catalog: dict[str, Path] = {}
    versions_dir = MODELS_DIR / "versions"
    if versions_dir.is_dir():
        for d in sorted(versions_dir.iterdir()):
            if d.is_dir() and (d / "model.onnx").is_file() and (d / "config.json").is_file():
                catalog[d.name] = d

    active_id = next(iter(catalog), "active")
    if (MODELS_DIR / "model.onnx").is_file() and (MODELS_DIR / "config.json").is_file():
        active_cfg = (MODELS_DIR / "config.json").read_text(encoding="utf8")
        active_sz = (MODELS_DIR / "model.onnx").stat().st_size
        matched = next(
            (
                mid
                for mid, d in catalog.items()
                if (d / "config.json").read_text(encoding="utf8") == active_cfg
                and (d / "model.onnx").stat().st_size == active_sz
            ),
            None,
        )
        if matched is not None:
            active_id = matched
        else:
            catalog = {"active": MODELS_DIR, **catalog}
            active_id = "active"
    return catalog, active_id


app = FastAPI(title="AI image detector")
_lock = threading.Lock()
_catalog, _active_id = discover_models()
_detectors: dict[str, AIImageDetector] = {}


def _model_entry(mid: str, path: Path) -> dict:
    return {
        "id": mid,
        "model_mb": round(sum(p.stat().st_size for p in path.glob("*.onnx")) / 1e6, 2),
        "config": json.loads((path / "config.json").read_text(encoding="utf8")),
    }


def get_detector(model_id: str | None = None) -> tuple[str, AIImageDetector]:
    with _lock:
        target = model_id or _active_id
        if target not in _catalog:
            raise HTTPException(404, f"Unknown model configuration: {target}")
        if target not in _detectors:
            _detectors[target] = AIImageDetector(_catalog[target])
        return target, _detectors[target]


# Preload active model at startup so first prediction has zero cold-start lag.
get_detector(_active_id)


class SelectModelRequest(BaseModel):
    model_id: str


def read(file: UploadFile) -> bytes:
    data = file.file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 30 MB.")
    return data


def run(fn, file: UploadFile):
    data = read(file)
    try:
        return fn(data)
    except Image.DecompressionBombError:
        raise HTTPException(413, "The image has too many pixels.")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        raise HTTPException(415, "This file could not be read as an image. Use JPEG, PNG or WebP.")


@app.get("/")
def index():
    return FileResponse(PAGE)


@app.get("/api/health")
def health():
    mid, det = get_detector()
    return {"status": "ok", "model_id": mid, "model_mb": det.size_mb, "config": det.cfg}


@app.get("/api/models")
def list_models():
    with _lock:
        catalog_items = list(_catalog.items())
        active = _active_id
    return {"active": active, "models": [_model_entry(mid, p) for mid, p in catalog_items]}


@app.post("/api/models/select")
def select_model(req: SelectModelRequest):
    global _active_id
    mid, det = get_detector(req.model_id)
    with _lock:
        _active_id = mid
    return {"active": mid, "model_mb": det.size_mb, "config": det.cfg}


# Plain `def`: FastAPI runs these in a worker thread, so the server stays responsive.
@app.post("/api/predict")
def predict(file: UploadFile = File(...), model: str | None = Query(None)):
    mid, det = get_detector(model)
    return {"filename": file.filename, "model_id": mid, **run(det.predict, file)}


@app.post("/api/robustness")
def robustness(file: UploadFile = File(...), model: str | None = Query(None)):
    mid, det = get_detector(model)
    return {"filename": file.filename, "model_id": mid, "results": run(det.robustness, file)}
