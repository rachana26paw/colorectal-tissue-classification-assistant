"""Stage 4 tests: Compare, History (SQLite), Models catalog, disagreement, and error handling."""

from __future__ import annotations

import csv
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from frontend.services.analyze_engine import (
    inspect_registered_models,
    run_analyze_pipeline,
    validate_uploaded_image,
)
from frontend.services.compare_service import run_multi_model_comparison
from frontend.services.model_catalog import (
    build_model_catalog,
    extract_confusion_matrix,
    extract_per_class,
    extract_scalar,
)
from src.data.dataset import CLASS_NAMES
from src.models.custom_cnn import CustomCNN
from src.registry.model_registry import save_model_version
from src.registry.run_history import (
    RunHistoryError,
    count_runs,
    delete_run,
    export_runs_csv,
    get_run,
    list_runs,
    reconstruct_report_data,
    save_run,
)
from src.report.pdf_export import generate_pdf_bytes


def _textured_bytes(size: tuple[int, int] = (224, 224)) -> bytes:
    arr = np.random.default_rng(7).integers(35, 215, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_biased_cnn(target_class_index: int) -> CustomCNN:
    """Create a deterministic fixture CustomCNN that strongly predicts target_class_index."""
    model = CustomCNN(num_classes=9)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        linear = model.classifier[2]
        linear.bias[target_class_index] = 12.0
    return model


def _write_dummy_splits(tmp_path: Path) -> dict[str, Path]:
    split_dir = tmp_path / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name in ("train", "val"):
        csv_path = split_dir / f"{name}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["file_path", "label"])
            writer.writerow(["images/ADI/a.png", 0])
        paths[name] = csv_path
    return paths


def test_model_catalog_handles_empty_missing_weights_and_corrupt_metadata(tmp_path: Path):
    # Empty registry -> all 3 canonical architectures shown as implemented but not trained/registered
    canonical, extra, p4_map, notes = build_model_catalog(
        registry_root=tmp_path / "empty_models",
        experiments_root=tmp_path / "empty_exp",
    )
    assert len(canonical) == 3
    assert extra == []
    assert p4_map == {}
    assert notes == []
    for item in canonical:
        assert item.lifecycle.implemented is True
        assert item.lifecycle.registered is False
        assert item.lifecycle.trained is False
        assert item.lifecycle.val_evaluated is False
        assert item.lifecycle.test_evaluated is False
        assert item.lifecycle.available_for_inference is False

    # Corrupt metadata.json + missing weights in a registry folder must not crash
    bad_dir = tmp_path / "models" / "custom-cnn" / "v001"
    bad_dir.mkdir(parents=True)
    (bad_dir / "metadata.json").write_text("{corrupt", encoding="utf-8")
    canonical, _, _, _ = build_model_catalog(
        registry_root=tmp_path / "models",
        experiments_root=tmp_path / "empty_exp",
    )
    cnn_item = next(c for c in canonical if c.spec.registry_name == "custom-cnn")
    assert cnn_item.latest is not None
    assert cnn_item.lifecycle.registered is False
    assert len(cnn_item.latest.warnings) >= 1


def test_model_catalog_reads_saved_val_and_phase4_test_metrics(tmp_path: Path):
    splits = _write_dummy_splits(tmp_path)
    reg_root = tmp_path / "experiments" / "models"
    save_model_version(
        name="custom-cnn",
        version="v001",
        model=_make_biased_cnn(6),
        model_type="cnn",
        metadata={
            "model_module": "src.models.custom_cnn",
            "model_class": "CustomCNN",
            "model_config": {"num_classes": 9},
        },
        metrics_val={"accuracy": 0.91, "macro_f1": 0.90},
        class_names=CLASS_NAMES,
        preprocess={"resize": 224, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        split_csvs=splits,
        registry_root=reg_root,
    )

    p4_dir = tmp_path / "experiments" / "phase4"
    p4_dir.mkdir(parents=True)
    cm = [[10 if i == j else 0 for j in range(9)] for i in range(9)]
    per_class = {c: {"precision": 0.9, "recall": 0.9, "f1": 0.9, "support": 10} for c in CLASS_NAMES}
    (p4_dir / "metrics_test.json").write_text(
        json.dumps(
            {
                "models": {
                    "custom-cnn/v001": {
                        "metrics": {
                            "accuracy": 0.88,
                            "macro_f1": 0.87,
                            "ece": 0.03,
                            "per_class": per_class,
                            "confusion_matrix": cm,
                        },
                        "latency": {"milliseconds": 4.2},
                        "weight_size_bytes": 123456,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    canonical, _, p4_map, notes = build_model_catalog(
        registry_root=reg_root,
        experiments_root=tmp_path / "experiments",
    )
    assert notes == []
    assert "custom-cnn/v001" in p4_map
    cnn = next(c for c in canonical if c.spec.registry_name == "custom-cnn")
    assert cnn.lifecycle.implemented is True
    assert cnn.lifecycle.registered is True
    assert cnn.lifecycle.trained is True
    assert cnn.lifecycle.val_evaluated is True
    assert cnn.lifecycle.test_evaluated is True
    assert cnn.lifecycle.available_for_inference is True
    assert extract_scalar(cnn.latest.metrics_val, "macro_f1") == pytest.approx(0.90)
    assert extract_scalar(cnn.latest.metrics_test, "macro_f1") == pytest.approx(0.87)
    assert extract_confusion_matrix(cnn.latest.metrics_test) == cm
    assert extract_per_class(cnn.latest.metrics_test) is not None


def test_multi_model_comparison_agreement_and_disagreement(tmp_path: Path):
    splits = _write_dummy_splits(tmp_path)
    reg_root = tmp_path / "models"

    # v001 predicts NORM (index 6), v002 predicts TUM (index 8), v003 predicts NORM (index 6)
    for ver, target_idx in (("v001", 6), ("v002", 8), ("v003", 6)):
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
            metrics_val={"macro_f1": 0.8},
            class_names=CLASS_NAMES,
            preprocess={"resize": 224, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
            split_csvs=splits,
            registry_root=reg_root,
        )

    caps = inspect_registered_models(registry_root=reg_root)
    assert len(caps) == 3
    spec, err = validate_uploaded_image("specimen.png", _textured_bytes())
    assert err is None and spec is not None

    # Disagreement: v001 (NORM) vs v002 (TUM)
    disagree = run_multi_model_comparison(spec, [caps[0], caps[1]], confidence_threshold=0.60, registry_root=reg_root)
    assert disagree.agreement_status == "disagree"
    assert set(disagree.distinct_predictions) == {"NORM", "TUM"}
    assert disagree.assessed_count == 2
    assert all(e.outcome is not None and e.outcome.report.inference_time_ms is not None for e in disagree.entries)

    # Agreement: v001 (NORM) vs v003 (NORM)
    agree = run_multi_model_comparison(spec, [caps[0], caps[2]], confidence_threshold=0.60, registry_root=reg_root)
    assert agree.agreement_status == "agree"
    assert agree.distinct_predictions == ("NORM",)


def test_sqlite_run_history_crud_privacy_search_duplicates_and_db_errors(tmp_path: Path):
    db_path = tmp_path / "runs" / "history.db"

    # Empty history
    assert count_runs(db_path=db_path) == 0
    assert list_runs(db_path=db_path) == []
    assert get_run("NONEXISTENT", db_path=db_path) is None
    assert delete_run("NONEXISTENT", db_path=db_path) is False

    # Create two real AnalyzeOutcomes (unavailable model + different filenames)
    spec1, _ = validate_uploaded_image("colon_patch_a.png", _textured_bytes())
    assert spec1 is not None
    out1 = run_analyze_pipeline(spec1, selected_model=None)

    # Save without image consent -> stored_image_path MUST be None (hash-only privacy default)
    run_id_1, created_1 = save_run(out1.report, out1.markdown_report, db_path=db_path, store_image_consent=False)
    assert created_1 is True
    assert count_runs(db_path=db_path) == 1

    # Idempotent duplicate save of same run_id does not duplicate rows
    _, created_dup = save_run(out1.report, out1.markdown_report, db_path=db_path, store_image_consent=False)
    assert created_dup is False
    assert count_runs(db_path=db_path) == 1

    rec1 = get_run(run_id_1, db_path=db_path)
    assert rec1 is not None
    assert rec1.stored_image_path is None
    assert rec1.image_sha256 == spec1.sha256
    assert "ColoVision Tissue Analysis Report" in rec1.report_markdown

    # Reconstruct report & re-export valid PDF from saved record
    rebuilt = reconstruct_report_data(rec1)
    pdf_bytes, pdf_err = generate_pdf_bytes(rebuilt)
    assert pdf_err is None and pdf_bytes is not None and pdf_bytes.startswith(b"%PDF-")

    # Save a second run WITH explicit image consent
    spec2, _ = validate_uploaded_image("colon_patch_b.png", _textured_bytes((256, 256)))
    assert spec2 is not None
    out2 = run_analyze_pipeline(spec2, selected_model=None)
    run_id_2, created_2 = save_run(
        out2.report,
        out2.markdown_report,
        db_path=db_path,
        store_image_consent=True,
        image_rgb=spec2.image_rgb,
    )
    assert created_2 is True
    rec2 = get_run(run_id_2, db_path=db_path)
    assert rec2 is not None and rec2.stored_image_path is not None
    consented_img = Path(rec2.stored_image_path)
    assert consented_img.is_file()

    # Search, filter, and CSV export
    hits = list_runs(db_path=db_path, search="colon_patch_b")
    assert [r.run_id for r in hits] == [run_id_2]
    assert list_runs(db_path=db_path, status_filter="model_unavailable")
    csv_text = export_runs_csv(list_runs(db_path=db_path))
    assert run_id_1 in csv_text and run_id_2 in csv_text

    # Delete run with consented image removes both DB row and stored image file
    assert delete_run(run_id_2, db_path=db_path) is True
    assert not consented_img.exists()
    assert count_runs(db_path=db_path) == 1

    # Corrupt database file raises RunHistoryError cleanly
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"not a valid sqlite database header")
    with pytest.raises(RunHistoryError):
        list_runs(db_path=corrupt_db)


def test_all_stage4_pages_render_cleanly_in_apptest():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "frontend" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception
    for key in ("compare", "history", "models", "about", "analyze"):
        btn = next(b for b in at.sidebar.button if b.key == f"nav_{key}")
        btn.click().run()
        assert not at.exception
        assert at.session_state["active_page"] == key
