"""ColoVision FastAPI backend (Stage 6 - Model Integration).

Endpoints:
  GET  /models              - List registered models with metrics
  POST /analyze             - Upload image, choose model, run classification + anomaly + report
  GET  /runs                - List saved runs
  GET  /runs/{run_id}       - Get a saved run
  DELETE /runs/{run_id}     - Delete a saved run
  POST  /compare            - Run same image on multiple models
  GET  /knowledge/{code}    - Tissue knowledge entry for a class code
"""

import hashlib
import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
from torch.utils.data import DataLoader

from src.data.dataset import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    ColorectalHistologyDataset,
    build_eval_transform,
    load_stats,
)
from src.eval.metrics import classification_metrics, expected_calibration_error
from src.explain.gradcam import GradCAM, save_heatmap
from src.knowledge.loader import get_knowledge, get_all_knowledge
from src.registry.model_registry import load_model, list_models
from backend.model_loader import ColoVisionModel, list_registered_models as _list_models
from backend.anomaly_service import AnomalyService
from src.report.generator import generate_report, generate_json_report, DISCLAIMER

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_ROOT = PROJECT_ROOT / "experiments" / "models"
RUNS_DIR = PROJECT_ROOT / "experiments" / "runs"
EMBEDDINGS_DIR = PROJECT_ROOT / "embeddings"
DATA_ROOT = PROJECT_ROOT / "dataset"  # NCT-CRC-HE-100K local data

RUNS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(title="ColoVision API", version="1.0.0")

# In-memory cache of loaded models (name/version -> ColoVisionModel)
_model_cache: dict[str, ColoVisionModel] = {}
_anomaly_cache: dict[str, AnomalyService] = {}


def _cache_key(name: str, version: str) -> str:
    return f"{name}/{version}"


def _get_model(name: str, version: str) -> ColoVisionModel:
    key = _cache_key(name, version)
    if key not in _model_cache:
        _model_cache[key] = ColoVisionModel(name, version, REGISTRY_ROOT)
    return _model_cache[key]


def _get_anomaly(name: str, version: str) -> AnomalyService:
    key = _cache_key(name, version)
    if key not in _anomaly_cache:
        _anomaly_cache[key] = AnomalyService(name, version, REGISTRY_ROOT)
    return _anomaly_cache[key]


def _load_embedding_archive(embeddings_dir: Path, split_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Load embeddings and labels from a .npz archive."""
    archive_path = embeddings_dir / f"{split_name}.npz"
    if not archive_path.is_file():
        raise FileNotFoundError(f"Embedding archive not found: {archive_path}")
    with np.load(archive_path, allow_pickle=False) as archive:
        emb = np.asarray(archive["emb"], dtype=np.float32)
        labels = np.asarray(archive["labels"], dtype=np.int64)
    return emb, labels


def _image_hash(image_bytes: bytes) -> str:
    return hashlib.sha256(image_bytes).hexdigest()


def _preprocess_image(image: Image.Image, mean: tuple[float, ...], std: tuple[float, ...]) -> torch.Tensor:
    """Convert PIL image to normalized tensor (1, 3, 224, 224)."""
    transform = build_eval_transform(mean=mean, std=std)
    tensor = transform(image).unsqueeze(0)  # (1, 3, 224, 224)
    return tensor


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
def root():
    return {
        "name": "ColoVision API",
        "version": "1.0.0",
        "description": "Research prototype for colorectal tissue classification",
        "disclaimer": DISCLAIMER,
    }


@app.get("/models")
def list_models_endpoint():
    """List all registered model versions with validation/test metrics."""
    models = _list_models(REGISTRY_ROOT)
    # Simplify for frontend
    result = []
    for m in models:
        result.append({
            "name": m.get("model"),
            "version": m.get("version"),
            "model_type": m.get("model_type"),
            "date": m.get("date"),
            "metrics_val": m.get("metrics_val", {}),
            "metrics_test": m.get("metrics_test", {}),
            "registry_path": m.get("registry_path"),
            "weights_file": m.get("weights_file"),
        })
    return {"models": result, "count": len(result)}


@app.post("/analyze")
async def analyze(
    image: UploadFile = File(...),
    model_name: str = Form(...),
    model_version: str = Form("v001"),
):
    """Analyze an uploaded image with the selected model.

    Returns: prediction, probabilities, anomaly score, Grad-CAM availability,
    knowledge card, and a text report.
    """
    # Validate model exists
    try:
        model = _get_model(model_name, model_version)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_name}/{model_version}: {exc}")

    anomaly = _get_anomaly(model_name, model_version)

    # Read and validate image
    image_bytes = await image.read()
    image_hash = _image_hash(image_bytes)
    try:
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")

    # Preprocess
    mean = tuple(model.preprocess.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(model.preprocess.get("std", (0.229, 0.224, 0.225)))
    input_tensor = _preprocess_image(pil_image, mean, std)

    # Run inference
    try:
        pred_index, probabilities, logits = model.predict(input_tensor)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}")

    predicted_class = CLASS_NAMES[pred_index]
    confidence = float(probabilities[pred_index])
    prob_dict = {CLASS_NAMES[i]: float(probabilities[i]) for i in range(len(CLASS_NAMES))}

    # Anomaly detection
    anomaly_result = None
    if anomaly.is_available() and model.model_type == "embedding_classifier":
        # For Path Foundation, we need the embedding
        # Re-run the embedding path to get the 384-dim vector
        import tensorflow as tf
        img = input_tensor[0].cpu().numpy()
        img = np.transpose(img, (1, 2, 0))
        mean_arr = np.array(mean)
        std_arr = np.array(std)
        img = (img * std_arr + mean_arr) * 255.0
        img = np.clip(img, 0, 255).astype(np.uint8)
        img_batch = img[None, ...].astype(np.float32) / 255.0
        embedding = model.embed_model(img_batch, training=False)
        if hasattr(embedding, "numpy"):
            embedding = embedding.numpy()
        embedding = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        anomaly_result = anomaly.score(embedding, pred_index)

    # Grad-CAM for CNN models
    gradcam_available = False
    gradcam_path = None
    if model.model_type == "cnn" and hasattr(model.model, "features"):
        try:
            target_layer = model.model.features[-1]
            gradcam = GradCAM(model.model, target_layer)
            heatmap = gradcam.generate(input_tensor, pred_index)
            gradcam_dir = RUNS_DIR / "gradcam"
            gradcam_dir.mkdir(parents=True, exist_ok=True)
            gradcam_path = gradcam_dir / f"{image_hash}_{model_name}_{model_version}.png"
            save_heatmap(pil_image, heatmap, gradcam_path)
            gradcam_available = True
        except Exception:
            gradcam_available = False

    # Knowledge card
    knowledge = get_knowledge(predicted_class)

    # Generate report
    run_id = str(uuid.uuid4())
    report_text = generate_report(
        image_name=image.filename or "uploaded_image",
        predicted_class=predicted_class,
        confidence=confidence,
        probabilities=prob_dict,
        model_name=model_name,
        model_version=model_version,
        anomaly_result=anomaly_result,
        gradcam_available=gradcam_available,
    )

    # Save run as JSON
    json_report = generate_json_report(
        run_id=run_id,
        image_name=image.filename or "uploaded_image",
        image_hash=image_hash,
        model_name=model_name,
        model_version=model_version,
        predicted_class=predicted_class,
        confidence=confidence,
        probabilities=prob_dict,
        anomaly_result=anomaly_result,
        gradcam_available=gradcam_available,
        report_text=report_text,
    )
    run_path = RUNS_DIR / f"{run_id}.json"
    run_path.write_text(json.dumps(json_report, indent=2), encoding="utf-8")

    return {
        "run_id": run_id,
        "image_name": image.filename,
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": prob_dict,
        "model_name": model_name,
        "model_version": model_version,
        "anomaly": anomaly_result,
        "gradcam_available": gradcam_available,
        "gradcam_url": f"/runs/{run_id}/gradcam" if gradcam_available else None,
        "knowledge": knowledge,
        "report": report_text,
        "disclaimer": DISCLAIMER,
    }


@app.get("/runs")
def list_runs():
    """List all saved analysis runs."""
    runs = []
    for run_file in sorted(RUNS_DIR.glob("*.json")):
        try:
            data = json.loads(run_file.read_text(encoding="utf-8"))
            runs.append({
                "run_id": data.get("run_id"),
                "timestamp": data.get("timestamp"),
                "image_name": data.get("image_name"),
                "model_name": data.get("model_name"),
                "model_version": data.get("model_version"),
                "predicted_class": data.get("predicted_class"),
                "confidence": data.get("confidence"),
            })
        except Exception:
            continue
    return {"runs": runs, "count": len(runs)}


@app.get("/runs/{run_id}")
def get_run(run_id: str):
    """Get a saved analysis run by ID."""
    run_path = RUNS_DIR / f"{run_id}.json"
    if not run_path.is_file():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return json.loads(run_path.read_text(encoding="utf-8"))


@app.delete("/runs/{run_id}")
def delete_run(run_id: str):
    """Delete a saved analysis run."""
    run_path = RUNS_DIR / f"{run_id}.json"
    if not run_path.is_file():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    run_path.unlink()
    # Also delete gradcam if present
    for gc in RUNS_DIR.glob("gradcam/*.png"):
        if run_id in gc.name:
            gc.unlink()
    return {"status": "deleted", "run_id": run_id}


@app.post("/compare")
async def compare(
    image: UploadFile = File(...),
    model_ids: str = Form(...),  # JSON array of ["name/version", ...]
):
    """Run the same image on multiple models and compare results."""
    try:
        model_list = json.loads(model_ids)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="model_ids must be a JSON array")

    image_bytes = await image.read()
    try:
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")

    results = []
    for model_id in model_list:
        if "/" not in model_id:
            results.append({"model_id": model_id, "error": "Invalid model_id format (use name/version)"})
            continue
        name, version = model_id.split("/", 1)
        try:
            model = _get_model(name, version)
            mean = tuple(model.preprocess.get("mean", (0.485, 0.456, 0.406)))
            std = tuple(model.preprocess.get("std", (0.229, 0.224, 0.225)))
            input_tensor = _preprocess_image(pil_image, mean, std)
            pred_index, probabilities, _ = model.predict(input_tensor)
            predicted_class = CLASS_NAMES[pred_index]
            confidence = float(probabilities[pred_index])
            anomaly = _get_anomaly(name, version)
            anomaly_result = None
            if anomaly.is_available() and model.model_type == "embedding_classifier":
                import tensorflow as tf
                img = input_tensor[0].cpu().numpy()
                img = np.transpose(img, (1, 2, 0))
                mean_arr = np.array(mean)
                std_arr = np.array(std)
                img = (img * std_arr + mean_arr) * 255.0
                img = np.clip(img, 0, 255).astype(np.uint8)
                img_batch = img[None, ...].astype(np.float32) / 255.0
                embedding = model.embed_model(img_batch, training=False)
                if hasattr(embedding, "numpy"):
                    embedding = embedding.numpy()
                embedding = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
                anomaly_result = anomaly.score(embedding, pred_index)

            results.append({
                "model_id": model_id,
                "model_name": name,
                "model_version": version,
                "predicted_class": predicted_class,
                "confidence": confidence,
                "probabilities": {CLASS_NAMES[i]: float(probabilities[i]) for i in range(len(CLASS_NAMES))},
                "anomaly": anomaly_result,
            })
        except Exception as exc:
            results.append({"model_id": model_id, "error": str(exc)})

    # Check agreement
    predictions = [r.get("predicted_class") for r in results if "predicted_class" in r]
    agreement = len(set(predictions)) == 1 if predictions else False

    return {
        "image_name": image.filename,
        "results": results,
        "agreement": agreement,
        "disclaimer": DISCLAIMER,
    }


@app.get("/knowledge/{class_code}")
def get_knowledge_endpoint(class_code: str):
    """Get tissue knowledge entry for a class code."""
    knowledge = get_knowledge(class_code.upper())
    if knowledge is None:
        raise HTTPException(status_code=404, detail=f"Knowledge not found for class: {class_code}")
    return knowledge


@app.get("/knowledge")
def get_all_knowledge_endpoint():
    """Get all tissue knowledge entries."""
    return get_all_knowledge()


@app.get("/health")
def health():
    return {"status": "ok", "models_cached": len(_model_cache)}


# ---------------------------------------------------------------------------
# Run with: uvicorn backend.main:app --reload --app-dir .
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)