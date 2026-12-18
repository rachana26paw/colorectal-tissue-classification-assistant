"""Backend service layer wrapping existing ColoVision ML, catalog, knowledge, report & history modules."""

from __future__ import annotations

import base64
import importlib.util
import platform
from io import BytesIO
from pathlib import Path
from typing import Any
import urllib.request

from PIL import Image

from backend.config import BackendSettings
from backend.schemas import (
    AnalyzeResponse,
    CanonicalModelFamilySchema,
    CompareModelResultSchema,
    CompareResponse,
    HealthResponse,
    KnowledgeListResponse,
    LifecycleSchema,
    ModelsResponse,
    ModelVersionSchema,
    PatchPredictionSchema,
    RunDetailSchema,
    RunListResponse,
    RunSummarySchema,
    TissueKnowledgeSchema,
    VisualImagesBase64,
)
from frontend.config import CONFIDENCE_THRESHOLD_CALIBRATED, SUPPORTED_IMAGE_FORMATS
from frontend.services.analyze_engine import (
    AnalyzeOutcome,
    ModelCapability,
    inspect_registered_models,
    run_analyze_pipeline,
    validate_uploaded_image,
)
from frontend.services.compare_service import run_multi_model_comparison
from frontend.services.model_catalog import (
    ModelFamilyCatalogItem,
    ModelVersionDetails,
    build_model_catalog,
)
from src.knowledge.loader import (
    CLASS_NAMES,
    TissueKnowledgeEntry,
    get_tissue_knowledge,
    list_tissue_knowledge,
)
from src.registry.run_history import (
    RunHistoryError,
    SavedRunRecord,
    count_runs,
    delete_run,
    get_run,
    list_runs,
    reconstruct_report_data,
    save_run,
)
from src.report.pdf_export import generate_pdf_bytes


class ApiValidationError(Exception):
    """Domain validation error carrying an exact HTTP status code."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def _encode_png_b64(image: Image.Image | None, max_dim: int = 1024) -> str | None:
    if image is None:
        return None
    copy = image.convert("RGB").copy()
    copy.thumbnail((max_dim, max_dim))
    buf = BytesIO()
    copy.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _sanitize_metrics_payload(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Strip local filesystem path keys (e.g. reliability_plot) before returning over HTTP."""
    if not payload or not isinstance(payload, dict):
        return None
    cleaned: dict[str, Any] = {}
    for key, val in payload.items():
        if key in {"registry_path", "reliability_plot", "stored_image_path", "weights_path"}:
            continue
        if isinstance(val, dict):
            cleaned[key] = _sanitize_metrics_payload(val)
        else:
            cleaned[key] = val
    return cleaned


def _sanitize_report_dict(report_dict: dict[str, Any]) -> dict[str, Any]:
    """Ensure report JSON sent over HTTP never leaks absolute local filesystem paths."""
    cleaned = dict(report_dict)
    explanations = cleaned.get("explanations")
    if isinstance(explanations, dict):
        exp_copy = dict(explanations)
        paths = exp_copy.get("similar_patch_paths")
        if isinstance(paths, list):
            exp_copy["similar_patch_paths"] = [Path(str(p)).name for p in paths]
        cleaned["explanations"] = exp_copy
    return cleaned


def _check_tf_worker_available(settings: BackendSettings) -> bool:
    if settings.tf_worker_url:
        try:
            url = f"{settings.tf_worker_url.rstrip('/')}/health"
            with urllib.request.urlopen(url, timeout=0.35) as resp:
                return 200 <= int(resp.status) < 300
        except Exception:
            return False
    return importlib.util.find_spec("tensorflow") is not None


def _version_to_schema(ver: ModelVersionDetails) -> ModelVersionSchema:
    lc = ver.lifecycle
    return ModelVersionSchema(
        model_name=ver.model_name,
        version=ver.version,
        model_type=ver.model_type,
        lifecycle=LifecycleSchema(
            implemented=lc.implemented,
            registered=lc.registered,
            trained=lc.trained,
            val_evaluated=lc.val_evaluated,
            test_evaluated=lc.test_evaluated,
            available_for_inference=lc.available_for_inference,
            unavailable_reason=lc.unavailable_reason,
        ),
        weight_size_bytes=ver.weight_size_bytes,
        preprocess=ver.preprocess,
        metrics_val=_sanitize_metrics_payload(ver.metrics_val),
        metrics_test=_sanitize_metrics_payload(ver.metrics_test),
        anomaly_available=ver.anomaly_available,
        warnings=list(ver.warnings),
    )


def _family_to_schema(item: ModelFamilyCatalogItem) -> CanonicalModelFamilySchema:
    lc = item.lifecycle
    return CanonicalModelFamilySchema(
        registry_name=item.spec.registry_name,
        display_name=item.spec.display_name,
        short_name=item.spec.short_name,
        model_type=item.spec.model_type,
        architecture=item.spec.architecture,
        explainability=item.spec.explainability,
        lifecycle=LifecycleSchema(
            implemented=lc.implemented,
            registered=lc.registered,
            trained=lc.trained,
            val_evaluated=lc.val_evaluated,
            test_evaluated=lc.test_evaluated,
            available_for_inference=lc.available_for_inference,
            unavailable_reason=lc.unavailable_reason,
        ),
        latest=_version_to_schema(item.latest) if item.latest else None,
        versions=[_version_to_schema(v) for v in item.versions],
    )


def _knowledge_to_schema(entry: TissueKnowledgeEntry) -> TissueKnowledgeSchema:
    return TissueKnowledgeSchema(
        code=entry.code,
        name=entry.name,
        definition=entry.definition,
        main_cells=entry.main_cells,
        microscopic_appearance=entry.microscopic_appearance,
        function=entry.function,
        relevance_to_colon=entry.relevance_to_colon,
        disease_associations=entry.disease_associations,
        sources=list(entry.sources),
        verified_by=entry.verified_by,
        is_verified=entry.is_verified,
        verification_label=entry.verification_label,
        is_fallback=entry.is_fallback,
    )


def _record_to_summary(rec: SavedRunRecord) -> RunSummarySchema:
    return RunSummarySchema(
        run_id=rec.run_id,
        timestamp_utc=rec.timestamp_utc,
        image_sha256=rec.image_sha256,
        image_filename=rec.image_filename,
        image_width=rec.image_width,
        image_height=rec.image_height,
        has_stored_image=bool(rec.stored_image_path),
        model_name=rec.model_name,
        model_version=rec.model_version,
        assessment_status=rec.assessment_status,
        predicted_class=rec.predicted_class,
        confidence=rec.confidence,
        anomaly_status=rec.anomaly_status,
        anomaly_flagged=rec.anomaly_flagged,
        flagged_patch_count=rec.flagged_patch_count,
        inference_time_ms=rec.inference_time_ms,
        is_demo_preview=rec.is_demo_preview,
    )


def _record_to_detail(rec: SavedRunRecord) -> RunDetailSchema:
    return RunDetailSchema(
        **_record_to_summary(rec).model_dump(),
        probabilities=rec.probabilities,
        report_markdown=rec.report_markdown,
        report_json=_sanitize_report_dict(rec.report_json),
    )


def _validate_upload_or_raise(filename: str, raw_bytes: bytes, max_upload_mb: int):
    if not raw_bytes:
        raise ApiValidationError(400, "Uploaded file is empty.")
    ext = Path(filename or "specimen").suffix.lower().lstrip(".")
    if ext not in SUPPORTED_IMAGE_FORMATS:
        raise ApiValidationError(
            415,
            f"Unsupported image format '.{ext or 'unknown'}'. Upload PNG, JPG, or TIF.",
        )
    if len(raw_bytes) > max_upload_mb * 1024 * 1024:
        raise ApiValidationError(413, f"File exceeds the {max_upload_mb} MB upload limit.")

    specimen, err = validate_uploaded_image(filename, raw_bytes, max_upload_mb=max_upload_mb)
    if err or specimen is None:
        raise ApiValidationError(400, err or "Image could not be validated.")
    return specimen


def get_health(settings: BackendSettings) -> HealthResponse:
    caps = inspect_registered_models(
        registry_root=settings.registry_root,
        embeddings_dir=settings.embeddings_dir,
    )
    db_ok = True
    try:
        count_runs(db_path=settings.history_db)
    except RunHistoryError:
        db_ok = False

    return HealthResponse(
        status="ok",
        registered_models_count=len(caps),
        inference_ready_count=sum(1 for c in caps if c.available),
        tf_worker_available=_check_tf_worker_available(settings),
        history_db_ready=db_ok,
        provisional_confidence_threshold=settings.default_confidence_threshold,
        threshold_calibrated=CONFIDENCE_THRESHOLD_CALIBRATED,
    )


def get_models_catalog(settings: BackendSettings) -> ModelsResponse:
    canonical, extra, phase4_map, notes = build_model_catalog(
        registry_root=settings.registry_root,
        experiments_root=settings.experiments_root,
        embeddings_dir=settings.embeddings_dir,
    )
    sanitized_p4 = {k: _sanitize_metrics_payload(v) for k, v in phase4_map.items()}
    return ModelsResponse(
        canonical=[_family_to_schema(item) for item in canonical],
        extra_versions=[_version_to_schema(v) for v in extra],
        phase4_benchmark=sanitized_p4,
        notes=notes,
    )


def _select_capability(
    caps: list[ModelCapability],
    model_name: str | None,
    model_version: str | None,
) -> ModelCapability | None:
    if not model_name:
        ready = [c for c in caps if c.available]
        return ready[-1] if ready else None

    matched = [c for c in caps if c.model_name == model_name]
    if model_version:
        exact = [c for c in matched if c.version == model_version]
        if exact:
            return exact[-1]
        raise ApiValidationError(404, f"Model version '{model_name}/{model_version}' is not registered.")
    if matched:
        return matched[-1]
    raise ApiValidationError(404, f"Model '{model_name}' is not registered.")


def execute_analyze(
    *,
    filename: str,
    raw_bytes: bytes,
    model_name: str | None,
    model_version: str | None,
    confidence_threshold: float,
    save_to_history: bool,
    store_image_consent: bool,
    demo_mode: bool,
    settings: BackendSettings,
) -> AnalyzeResponse:
    if not (0.0 <= confidence_threshold <= 1.0):
        raise ApiValidationError(422, "confidence_threshold must be between 0.0 and 1.0.")

    specimen = _validate_upload_or_raise(filename, raw_bytes, settings.max_upload_mb)
    caps = inspect_registered_models(
        registry_root=settings.registry_root,
        embeddings_dir=settings.embeddings_dir,
    )
    selected = _select_capability(caps, model_name, model_version)

    outcome: AnalyzeOutcome = run_analyze_pipeline(
        specimen,
        selected,
        confidence_threshold=confidence_threshold,
        registry_root=settings.registry_root,
        is_demo_preview=demo_mode,
        knowledge_path=settings.knowledge_path,
    )

    saved_run_id: str | None = None
    saved_created: bool | None = None
    if save_to_history:
        saved_run_id, saved_created = save_run(
            outcome.report,
            outcome.markdown_report,
            db_path=settings.history_db,
            store_image_consent=store_image_consent,
            image_rgb=specimen.image_rgb if store_image_consent else None,
        )

    return AnalyzeResponse(
        analysis_id=outcome.report.analysis_id,
        timestamp_utc=outcome.report.timestamp_utc,
        assessment_status=outcome.report.assessment_status,
        report=_sanitize_report_dict(outcome.report.to_dict()),
        markdown_report=outcome.markdown_report,
        viewer_modes_available=dict(outcome.viewer_modes_available),
        viewer_mode_notes=dict(outcome.viewer_mode_notes),
        patch_predictions=[
            PatchPredictionSchema(
                index=p.index,
                row=p.row,
                col=p.col,
                box=list(p.box),
                predicted_code=p.predicted_code,
                confidence=p.confidence,
            )
            for p in outcome.patch_predictions
        ],
        visuals=VisualImagesBase64(
            original_png_b64=_encode_png_b64(outcome.specimen.image_rgb),
            patch_grid_png_b64=_encode_png_b64(outcome.patch_grid.overlay_image),
            gradcam_png_b64=_encode_png_b64(outcome.gradcam_image),
            anomaly_heatmap_png_b64=_encode_png_b64(outcome.anomaly_heatmap_image),
        ),
        patch_anomalies=[
            {"index": idx, "score": score, "flagged": flagged}
            for idx, score, flagged in outcome.patch_anomalies
        ],
        saved_run_id=saved_run_id,
        saved_created=saved_created,
    )


def _parse_model_ids(raw_ids: list[str] | None, caps: list[ModelCapability]) -> list[ModelCapability]:
    if not raw_ids:
        return [c for c in caps if c.available]

    selected: list[ModelCapability] = []
    for token in raw_ids:
        cleaned = token.strip()
        if not cleaned:
            continue
        if "/" in cleaned:
            name, ver = cleaned.split("/", 1)
            selected.append(_select_capability(caps, name.strip(), ver.strip()))
        elif ":" in cleaned:
            name, ver = cleaned.split(":", 1)
            selected.append(_select_capability(caps, name.strip(), ver.strip()))
        else:
            selected.append(_select_capability(caps, cleaned, None))
    return [c for c in selected if c is not None]


def execute_compare(
    *,
    filename: str,
    raw_bytes: bytes,
    model_ids: list[str] | None,
    confidence_threshold: float,
    demo_mode: bool,
    settings: BackendSettings,
) -> CompareResponse:
    if not (0.0 <= confidence_threshold <= 1.0):
        raise ApiValidationError(422, "confidence_threshold must be between 0.0 and 1.0.")

    specimen = _validate_upload_or_raise(filename, raw_bytes, settings.max_upload_mb)
    caps = inspect_registered_models(
        registry_root=settings.registry_root,
        embeddings_dir=settings.embeddings_dir,
    )
    selected = _parse_model_ids(model_ids, caps)
    summary = run_multi_model_comparison(
        specimen,
        selected,
        confidence_threshold=confidence_threshold,
        registry_root=settings.registry_root,
        is_demo_preview=demo_mode,
    )

    entries: list[CompareModelResultSchema] = []
    for item in summary.entries:
        rep = item.outcome.report if item.outcome else None
        entries.append(
            CompareModelResultSchema(
                model_name=item.model_name,
                version=item.version,
                model_type=item.model_type,
                available=item.available,
                assessment_status=rep.assessment_status if rep else None,
                predicted_class_code=rep.predicted_class_code if rep else None,
                predicted_class_name=rep.predicted_class_name if rep else None,
                confidence=rep.confidence if rep else None,
                probabilities=rep.probabilities if rep else None,
                anomaly_status=rep.unusual_patterns.status if rep else None,
                anomaly_flagged=rep.unusual_patterns.is_flagged if rep else None,
                inference_time_ms=rep.inference_time_ms if rep else None,
                error=item.error,
            )
        )

    return CompareResponse(
        specimen_filename=summary.specimen.filename,
        specimen_width=summary.specimen.width,
        specimen_height=summary.specimen.height,
        specimen_sha256=summary.specimen.sha256,
        agreement_status=summary.agreement_status,
        agreement_label=summary.agreement_label,
        distinct_predictions=list(summary.distinct_predictions),
        assessed_count=summary.assessed_count,
        unable_count=summary.unable_count,
        entries=entries,
    )


def get_runs_list(
    *,
    search: str,
    model: str,
    tissue_class: str,
    status: str,
    limit: int,
    settings: BackendSettings,
) -> RunListResponse:
    total = count_runs(db_path=settings.history_db)
    records = list_runs(
        db_path=settings.history_db,
        search=search,
        model_filter=model,
        class_filter=tissue_class,
        status_filter=status,
        limit=limit,
    )
    return RunListResponse(
        total=total,
        count=len(records),
        runs=[_record_to_summary(r) for r in records],
    )


def get_run_detail(run_id: str, settings: BackendSettings) -> RunDetailSchema:
    rec = get_run(run_id, db_path=settings.history_db)
    if rec is None:
        raise ApiValidationError(404, f"Run '{run_id}' not found.")
    return _record_to_detail(rec)


def remove_run(run_id: str, settings: BackendSettings) -> bool:
    deleted = delete_run(run_id, db_path=settings.history_db)
    if not deleted:
        raise ApiValidationError(404, f"Run '{run_id}' not found.")
    return True


def build_run_pdf(run_id: str, settings: BackendSettings) -> bytes:
    rec = get_run(run_id, db_path=settings.history_db)
    if rec is None:
        raise ApiValidationError(404, f"Run '{run_id}' not found.")
    report_data = reconstruct_report_data(rec)
    visuals: dict[str, Image.Image] | None = None
    if rec.stored_image_path and Path(rec.stored_image_path).is_file():
        try:
            with Image.open(rec.stored_image_path) as img:
                visuals = {"Stored Specimen": img.convert("RGB").copy()}
        except Exception:
            visuals = None
    pdf_bytes, pdf_err = generate_pdf_bytes(report_data, visual_images=visuals)
    if pdf_bytes is None:
        raise ApiValidationError(500, pdf_err or "Failed to generate PDF report.")
    return pdf_bytes


def get_knowledge_entry(code: str, settings: BackendSettings) -> TissueKnowledgeSchema:
    normalized = code.strip().upper()
    if normalized not in CLASS_NAMES:
        raise ApiValidationError(
            404,
            f"Unknown tissue class code '{normalized}'. Valid codes: {', '.join(CLASS_NAMES)}.",
        )
    entry = get_tissue_knowledge(normalized, path=settings.knowledge_path)
    if entry.is_fallback:
        raise ApiValidationError(503, f"Knowledge entry for '{normalized}' is currently unavailable.")
    return _knowledge_to_schema(entry)


def get_all_knowledge(settings: BackendSettings) -> KnowledgeListResponse:
    entries = list_tissue_knowledge(path=settings.knowledge_path)
    schemas = [_knowledge_to_schema(e) for e in entries]
    return KnowledgeListResponse(
        entries=schemas,
        verified_count=sum(1 for e in entries if e.is_verified),
        total_count=len(schemas),
    )
