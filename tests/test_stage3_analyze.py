"""Stage 3 tests: tissue knowledge base, Analyze engine, confidence gating, Grad-CAM, and PDF reports."""

from __future__ import annotations

import csv
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from frontend.services.analyze_engine import (
    build_patch_grid,
    evaluate_confidence_gate,
    inspect_registered_models,
    run_analyze_pipeline,
    validate_uploaded_image,
)
from src.data.dataset import CLASS_NAMES
from src.knowledge.loader import (
    get_tissue_knowledge,
    list_tissue_knowledge,
    load_knowledge_base,
)
from src.models.custom_cnn import CustomCNN
from src.registry.model_registry import save_model_version
from src.report.generator import render_markdown_report
from src.report.pdf_export import generate_pdf_bytes
from src.report.templates import MANDATORY_DISCLAIMER


def _textured_image_bytes(size: tuple[int, int] = (224, 224), fmt: str = "PNG", mode: str = "RGB") -> bytes:
    rng = np.random.default_rng(42)
    if mode == "L":
        arr = rng.integers(40, 210, size=(size[1], size[0]), dtype=np.uint8)
        img = Image.fromarray(arr, mode="L")
    else:
        arr = rng.integers(40, 210, size=(size[1], size[0], 3), dtype=np.uint8)
        img = Image.fromarray(arr, mode="RGB")
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_knowledge_base_covers_all_nine_classes_and_handles_missing(tmp_path: Path):
    entries = load_knowledge_base()
    assert set(entries.keys()) == set(CLASS_NAMES)

    ordered = list_tissue_knowledge()
    assert tuple(item.code for item in ordered) == CLASS_NAMES
    for item in ordered:
        assert not item.is_fallback
        assert item.definition and item.microscopic_appearance and item.relevance_to_colon
        assert len(item.sources) >= 1
        assert item.is_verified is False
        assert "Pending human verification" in item.verification_label

    # Unknown class code returns graceful fallback
    unknown = get_tissue_knowledge("UNKNOWN_CODE")
    assert unknown.is_fallback is True
    assert "not in the fixed nine-class" in unknown.definition

    # Corrupt JSON file returns graceful fallback without crashing
    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{invalid json", encoding="utf-8")
    fallback = get_tissue_knowledge("TUM", path=bad_json)
    assert fallback.is_fallback is True


def test_image_validation_handles_edge_cases():
    # Empty upload
    spec, err = validate_uploaded_image("empty.png", b"")
    assert spec is None and err and "empty" in err.lower()

    # Unsupported format
    spec, err = validate_uploaded_image("slide.bmp", _textured_image_bytes())
    assert spec is None and err and "Unsupported" in err

    # Corrupt bytes
    spec, err = validate_uploaded_image("corrupt.png", b"not-a-valid-png")
    assert spec is None and err and "could not be decoded" in err.lower()

    # Oversized limit check (using 1 MB cap for test speed)
    raw = _textured_image_bytes((224, 224))
    spec, err = validate_uploaded_image("big.png", b"0" * (2 * 1024 * 1024), max_upload_mb=1)
    assert spec is None and err and "exceeds" in err.lower()

    # Very small image -> decodes, flags blocking quality issue
    small_raw = _textured_image_bytes((32, 32))
    spec, err = validate_uploaded_image("tiny.png", small_raw)
    assert err is None and spec is not None
    assert len(spec.blocking_quality_issues) >= 1

    # Flat uniform non-tissue image -> blocking quality issue
    flat = Image.new("RGB", (224, 224), color=(255, 255, 255))
    buf = BytesIO()
    flat.save(buf, format="PNG")
    spec, err = validate_uploaded_image("blank.png", buf.getvalue())
    assert err is None and spec is not None
    assert len(spec.blocking_quality_issues) >= 1

    # Grayscale image -> converted cleanly to RGB
    gray_raw = _textured_image_bytes((224, 224), mode="L")
    spec, err = validate_uploaded_image("gray.png", gray_raw)
    assert err is None and spec is not None
    assert spec.original_mode == "L"
    assert spec.converted_to_rgb is True
    assert spec.image_rgb.mode == "RGB"
    assert not spec.blocking_quality_issues

    # Valid 224x224 RGB image
    spec, err = validate_uploaded_image("patch.png", raw)
    assert err is None and spec is not None
    assert (spec.width, spec.height) == (224, 224)
    assert len(spec.sha256) == 64
    assert not spec.blocking_quality_issues


def test_patch_grid_generation_for_native_and_large_images():
    native_spec, _ = validate_uploaded_image("p.png", _textured_image_bytes((224, 224)))
    assert native_spec is not None
    grid = build_patch_grid(native_spec.image_rgb)
    assert grid.analysis_mode == "single_patch_224"
    assert len(grid.tiles) == 1
    assert grid.overlay_image is None

    large_spec, _ = validate_uploaded_image("tile.png", _textured_image_bytes((512, 448)))
    assert large_spec is not None
    grid_large = build_patch_grid(large_spec.image_rgb)
    assert grid_large.analysis_mode == "whole_image_and_patch_grid"
    assert grid_large.rows == 2 and grid_large.cols == 3
    assert len(grid_large.tiles) == 6
    assert grid_large.overlay_image is not None
    assert grid_large.overlay_image.size == (512, 448)
    assert all(tile.image.size == (224, 224) for tile in grid_large.tiles)


def test_confidence_gating_rules():
    status, reasons = evaluate_confidence_gate("NORM", 0.85, 0.60, ())
    assert status == "assessed" and reasons == ()

    status, reasons = evaluate_confidence_gate("NORM", 0.45, 0.60, ())
    assert status == "unable_to_assess" and any("below" in r for r in reasons)

    status, reasons = evaluate_confidence_gate("BACK", 0.99, 0.60, ())
    assert status == "unable_to_assess" and any("BACK" in r for r in reasons)

    status, reasons = evaluate_confidence_gate("TUM", 0.92, 0.60, ("Low variance",))
    assert status == "unable_to_assess" and "Low variance" in reasons


def test_unavailable_model_pipeline_never_fabricates_and_exports_valid_pdf():
    spec, err = validate_uploaded_image("large_specimen.png", _textured_image_bytes((448, 448)))
    assert err is None and spec is not None

    outcome = run_analyze_pipeline(spec, selected_model=None, confidence_threshold=0.60)
    rep = outcome.report
    assert rep.assessment_status == "model_unavailable"
    assert rep.predicted_class_code is None
    assert rep.confidence is None
    assert rep.probabilities is None
    assert outcome.gradcam_image is None
    assert outcome.anomaly_heatmap_image is None
    assert outcome.viewer_modes_available["Original"] is True
    assert outcome.viewer_modes_available["Patch Grid"] is True
    assert outcome.viewer_modes_available["Grad-CAM"] is False
    assert outcome.viewer_modes_available["Anomaly Heatmap"] is False
    assert outcome.viewer_modes_available["Similar Patches"] is False

    md = render_markdown_report(rep)
    assert "Part 1 — Model Observations" in md
    assert "Part 2 — Established Tissue Facts" in md
    assert "Unavailable" in md
    assert MANDATORY_DISCLAIMER in md

    pdf_bytes, pdf_err = generate_pdf_bytes(
        rep,
        visual_images={
            "Original Specimen": spec.image_rgb,
            "Patch Grid": outcome.patch_grid.overlay_image,
        },
    )
    assert pdf_err is None
    assert pdf_bytes is not None and pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1500


def test_registered_cnn_inference_gradcam_and_pdf_with_hook_cleanup(tmp_path: Path):
    # Create temporary split CSVs and register an untrained fixture CustomCNN in tmp_path only
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    for name in ("train.csv", "val.csv"):
        with (split_dir / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["file_path", "label"])
            writer.writerow(["images/ADI/a.png", 0])

    registry_root = tmp_path / "models"
    fixture_model = CustomCNN(num_classes=9)
    save_model_version(
        name="custom-cnn",
        version="v001",
        model=fixture_model,
        model_type="cnn",
        metadata={
            "model_module": "src.models.custom_cnn",
            "model_class": "CustomCNN",
            "model_config": {"num_classes": 9},
        },
        metrics_val={"macro_f1": 0.5},
        class_names=CLASS_NAMES,
        preprocess={"resize": 224, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        split_csvs={"train": split_dir / "train.csv", "val": split_dir / "val.csv"},
        registry_root=registry_root,
    )

    caps = inspect_registered_models(registry_root=registry_root)
    assert len(caps) == 1
    assert caps[0].available is True
    assert caps[0].supports_gradcam is True

    spec, err = validate_uploaded_image("sample_patch.png", _textured_image_bytes((224, 224)))
    assert err is None and spec is not None

    # Use threshold 0.0 to exercise full assessed path + knowledge match + Grad-CAM + PDF
    outcome = run_analyze_pipeline(
        spec,
        selected_model=caps[0],
        confidence_threshold=0.0,
        registry_root=registry_root,
    )
    rep = outcome.report
    assert rep.model.available is True
    assert rep.predicted_class_code in CLASS_NAMES
    assert rep.probabilities is not None
    assert sum(rep.probabilities.values()) == pytest.approx(1.0, abs=1e-4)
    assert outcome.gradcam_image is not None
    assert outcome.gradcam_image.size == (224, 224)
    assert outcome.viewer_modes_available["Grad-CAM"] is True
    assert outcome.viewer_modes_available["Anomaly Heatmap"] is False

    pdf_bytes, pdf_err = generate_pdf_bytes(
        rep,
        visual_images={"Original": spec.image_rgb, "Grad-CAM": outcome.gradcam_image},
    )
    assert pdf_err is None
    assert pdf_bytes is not None and pdf_bytes.startswith(b"%PDF-")


def test_stage3_analyze_view_renders_cleanly_in_apptest():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "frontend" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception
    assert at.session_state["active_page"] == "analyze"
    # Knowledge reference selector works cleanly on Analyze
    kb_select = next(sb for sb in at.selectbox if sb.key == "analyze_kb_browser")
    kb_select.select("TUM").run()
    assert not at.exception
