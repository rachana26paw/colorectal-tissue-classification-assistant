"""Stage 5 tests: FastAPI endpoints, validation, error handling, redaction & frontend HTTP bridge."""

from __future__ import annotations

import csv
import json
from io import BytesIO
from pathlib import Path

import httpx
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import BackendSettings
from backend.main import create_app
from frontend.services.api_client import ColoVisionApiClient
from frontend.services.frontend_bridge import (
    delete_saved_run,
    fetch_knowledge_entry,
    fetch_models_payload,
    fetch_run_markdown,
    fetch_run_pdf_bytes,
    fetch_runs,
    submit_analyze,
    submit_compare,
)
from src.data.dataset import CLASS_NAMES
from src.models.custom_cnn import CustomCNN
from src.registry.model_registry import save_model_version


def _textured_png(size: tuple[int, int] = (224, 224)) -> bytes:
    arr = np.random.default_rng(11).integers(35, 215, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_biased_cnn(target_idx: int) -> CustomCNN:
    model = CustomCNN(num_classes=9)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.classifier[2].bias[target_idx] = 12.0
    return model


def _write_splits(tmp_path: Path) -> dict[str, Path]:
    split_dir = tmp_path / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    for name in ("train", "val"):
        p = split_dir / f"{name}.csv"
        with p.open("w", newline="", encoding="utf-8") as handle:
            w = csv.writer(handle)
            w.writerow(["file_path", "label"])
            w.writerow(["images/ADI/a.png", 0])
        result[name] = p
    return result


def _make_settings(tmp_path: Path, max_upload_mb: int = 20) -> BackendSettings:
    return BackendSettings(
        registry_root=tmp_path / "experiments" / "models",
        experiments_root=tmp_path / "experiments",
        embeddings_dir=tmp_path / "embeddings",
        history_db=tmp_path / "experiments" / "runs" / "history.db",
        max_upload_mb=max_upload_mb,
    )


def test_health_models_and_knowledge_endpoints_with_empty_registry(tmp_path: Path):
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    client = TestClient(app)

    # GET /health
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["registered_models_count"] == 0
    assert body["inference_ready_count"] == 0
    assert body["threshold_calibrated"] is False
    assert body["provisional_confidence_threshold"] == pytest.approx(0.60)

    # GET /models -> honest unavailable states and zero local filesystem path leaks
    m_res = client.get("/models")
    assert m_res.status_code == 200
    m_text = m_res.text
    assert str(tmp_path) not in m_text
    assert "registry_path" not in m_text
    m_body = m_res.json()
    assert len(m_body["canonical"]) == 3
    assert all(not fam["lifecycle"]["trained"] for fam in m_body["canonical"])

    # GET /knowledge/{code} & GET /knowledge
    k_all = client.get("/knowledge")
    assert k_all.status_code == 200
    assert k_all.json()["total_count"] == 9
    for code in CLASS_NAMES:
        k_res = client.get(f"/knowledge/{code}")
        assert k_res.status_code == 200
        assert k_res.json()["code"] == code
        assert k_res.json()["is_verified"] is False

    assert client.get("/knowledge/NOT_A_CLASS").status_code == 404


def test_analyze_validation_errors_and_unavailable_model_response(tmp_path: Path):
    settings = _make_settings(tmp_path, max_upload_mb=1)
    app = create_app(settings)
    client = TestClient(app)

    # Empty upload -> 400
    r = client.post("/analyze", files={"file": ("empty.png", b"", "image/png")})
    assert r.status_code == 400

    # Unsupported format -> 415
    r = client.post("/analyze", files={"file": ("bad.bmp", _textured_png(), "image/bmp")})
    assert r.status_code == 415

    # Corrupt image -> 400
    r = client.post("/analyze", files={"file": ("corrupt.png", b"not-a-png", "image/png")})
    assert r.status_code == 400

    # Oversized upload -> 413
    r = client.post("/analyze", files={"file": ("huge.png", b"x" * (2 * 1024 * 1024), "image/png")})
    assert r.status_code == 413

    # Invalid confidence_threshold -> 422
    r = client.post(
        "/analyze",
        files={"file": ("ok.png", _textured_png(), "image/png")},
        data={"confidence_threshold": "1.5"},
    )
    assert r.status_code == 422

    # Missing explicitly requested model -> 404
    r = client.post(
        "/analyze",
        files={"file": ("ok.png", _textured_png(), "image/png")},
        data={"model_name": "custom-cnn", "model_version": "v999"},
    )
    assert r.status_code == 404

    # Valid large image with no registered models -> 200 honest model_unavailable + patch grid
    r = client.post(
        "/analyze",
        files={"file": ("large.png", _textured_png((448, 448)), "image/png")},
        data={"save_run": "true"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["assessment_status"] == "model_unavailable"
    assert data["report"]["prediction"]["probabilities"] is None
    assert data["viewer_modes_available"]["Original"] is True
    assert data["viewer_modes_available"]["Patch Grid"] is True
    assert data["viewer_modes_available"]["Grad-CAM"] is False
    assert data["visuals"]["original_png_b64"] is not None
    assert data["visuals"]["patch_grid_png_b64"] is not None
    assert data["saved_run_id"] == data["analysis_id"]
    assert str(tmp_path) not in r.text


def test_runs_crud_pdf_and_database_error_handling(tmp_path: Path):
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    client = TestClient(app)

    # Empty runs list & 404s
    assert client.get("/runs").json()["total"] == 0
    assert client.get("/runs/MISSING_ID").status_code == 404
    assert client.get("/runs/MISSING_ID/pdf").status_code == 404
    assert client.delete("/runs/MISSING_ID").status_code == 404
    assert client.get("/runs/bad$id").status_code == 400

    # Save a run via POST /analyze
    a_res = client.post(
        "/analyze",
        files={"file": ("sample.png", _textured_png(), "image/png")},
        data={"save_run": "true", "store_image_consent": "false"},
    )
    assert a_res.status_code == 200
    run_id = a_res.json()["saved_run_id"]

    # GET /runs
    list_res = client.get("/runs", params={"search": "sample.png"})
    assert list_res.status_code == 200
    assert list_res.json()["count"] == 1
    row = list_res.json()["runs"][0]
    assert row["run_id"] == run_id
    assert row["has_stored_image"] is False
    assert "stored_image_path" not in row

    # GET /runs/{id}
    detail_res = client.get(f"/runs/{run_id}")
    assert detail_res.status_code == 200
    assert "ColoVision Tissue Analysis Report" in detail_res.json()["report_markdown"]

    # GET /runs/{id}/pdf
    pdf_res = client.get(f"/runs/{run_id}/pdf")
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert pdf_res.content.startswith(b"%PDF-")

    # DELETE /runs/{id}
    del_res = client.delete(f"/runs/{run_id}")
    assert del_res.status_code == 200
    assert del_res.json() == {"deleted": True, "run_id": run_id}
    assert client.get(f"/runs/{run_id}").status_code == 404

    # Corrupt database -> clean 503 without leaking local paths
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"not sqlite")
    bad_app = create_app(
        BackendSettings(
            registry_root=settings.registry_root,
            experiments_root=settings.experiments_root,
            history_db=corrupt_db,
        )
    )
    bad_client = TestClient(bad_app)
    err_res = bad_client.get("/runs")
    assert err_res.status_code == 503
    assert str(tmp_path) not in err_res.text


def test_compare_and_frontend_http_bridge_with_registered_models(tmp_path: Path):
    splits = _write_splits(tmp_path)
    settings = _make_settings(tmp_path)
    for ver, target_idx in (("v001", 6), ("v002", 8)):
        save_model_version(
            name="custom-cnn",
            version=ver,
            model=_make_biased_cnn(target_idx),
            model_type="cnn",
            metadata={
                "model_module": "src.models.custom_cnn",
                "model_class": "CustomCNN",
                "model_config": {"num_classes": 9},
            },
            metrics_val={"accuracy": 0.90, "macro_f1": 0.89},
            class_names=CLASS_NAMES,
            preprocess={"resize": 224, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
            split_csvs=splits,
            registry_root=settings.registry_root,
        )

    app = create_app(settings)
    # Test malformed compare model_ids via TestClient
    tc = TestClient(app)
    bad_cmp = tc.post(
        "/compare",
        files={"file": ("patch.png", _textured_png(), "image/png")},
        data={"model_ids": "[not-valid-json"},
    )
    assert bad_cmp.status_code == 422

    # Exercise real frontend ColoVisionApiClient + frontend_bridge over FastAPI TestClient
    api_client = ColoVisionApiClient(http_client=tc)

    health = api_client.health()
    assert health["registered_models_count"] == 2
    assert health["inference_ready_count"] == 2

    models_payload, via_api = fetch_models_payload(api_online=True, client=api_client)
    assert via_api is True
    assert len(models_payload["canonical"]) == 3

    kb = fetch_knowledge_entry("NORM", api_online=True, client=api_client)
    assert kb.code == "NORM" and not kb.is_fallback

    png_bytes = _textured_png((224, 224))
    ui_res, err = submit_analyze(
        "patch.png",
        png_bytes,
        model_name="custom-cnn",
        model_version="v001",
        confidence_threshold=0.60,
        save_to_history=True,
        store_image_consent=False,
        demo_mode=False,
        api_online=True,
        client=api_client,
    )
    assert err is None and ui_res is not None
    assert ui_res.via_api is True
    assert ui_res.assessment_status == "assessed"
    assert ui_res.report["prediction"]["predicted_class_code"] == "NORM"
    assert ui_res.gradcam_image is not None
    assert ui_res.saved_run_id is not None

    # Compare both models over HTTP bridge -> disagreement (NORM vs TUM)
    cmp_res, cmp_err = submit_compare(
        "patch.png",
        png_bytes,
        model_ids=["custom-cnn/v001", "custom-cnn/v002"],
        confidence_threshold=0.60,
        demo_mode=False,
        api_online=True,
        client=api_client,
    )
    assert cmp_err is None and cmp_res is not None
    assert cmp_res["agreement_status"] == "disagree"
    assert set(cmp_res["distinct_predictions"]) == {"NORM", "TUM"}

    # History bridge over HTTP: list, read report, download PDF, delete
    total, runs, h_err = fetch_runs(
        search="",
        model_filter="All models",
        class_filter="All classes",
        status_filter="All statuses",
        api_online=True,
        client=api_client,
    )
    assert h_err is None and total == 1 and len(runs) == 1
    saved_id = runs[0]["run_id"]

    md, md_err = fetch_run_markdown(saved_id, api_online=True, client=api_client)
    assert md_err is None and md and "ColoVision Tissue Analysis Report" in md

    pdf_bytes, pdf_err = fetch_run_pdf_bytes(saved_id, api_online=True, client=api_client)
    assert pdf_err is None and pdf_bytes is not None and pdf_bytes.startswith(b"%PDF-")

    deleted, del_err = delete_saved_run(saved_id, api_online=True, client=api_client)
    assert del_err is None and deleted is True
