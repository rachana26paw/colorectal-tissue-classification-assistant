"""Thin UI bridge routing Streamlit pages through FastAPI over HTTP with graceful offline fallback."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from frontend.config import MAX_UPLOAD_MB
from frontend.services.analyze_engine import (
    inspect_registered_models,
    run_analyze_pipeline,
    validate_uploaded_image,
)
from src.registry.model_registry import DEFAULT_REGISTRY_ROOT
from frontend.services.api_client import (
    ApiClientError,
    ColoVisionApiClient,
    decode_png_b64,
    get_api_client,
)
from frontend.services.compare_service import run_multi_model_comparison
from frontend.services.model_catalog import build_model_catalog
from src.knowledge.loader import (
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


@dataclass(frozen=True)
class UiAnalyzeResult:
    analysis_id: str
    timestamp_utc: str
    assessment_status: str
    report: dict[str, Any]
    markdown_report: str
    viewer_modes_available: dict[str, bool]
    viewer_mode_notes: dict[str, str]
    original_image: Image.Image | None
    patch_grid_image: Image.Image | None
    gradcam_image: Image.Image | None
    anomaly_heatmap_image: Image.Image | None
    patch_anomalies: tuple[tuple[int, float, bool], ...] = ()
    saved_run_id: str | None = None
    saved_created: bool | None = None
    via_api: bool = False


def _dict_to_knowledge_entry(data: dict[str, Any]) -> TissueKnowledgeEntry:
    return TissueKnowledgeEntry(
        code=str(data.get("code", "UNKNOWN")),
        name=str(data.get("name", "Unavailable")),
        definition=str(data.get("definition", "Unavailable")),
        main_cells=str(data.get("main_cells", "Unavailable")),
        microscopic_appearance=str(data.get("microscopic_appearance", "Unavailable")),
        function=str(data.get("function", "Unavailable")),
        relevance_to_colon=str(data.get("relevance_to_colon", "Unavailable")),
        disease_associations=str(data.get("disease_associations", "Unavailable")),
        sources=tuple(str(s) for s in data.get("sources", []) if s),
        verified_by=str(data.get("verified_by", "")),
        is_fallback=bool(data.get("is_fallback", False)),
    )


def fetch_models_payload(
    *,
    api_online: bool,
    client: ColoVisionApiClient | None = None,
) -> tuple[dict[str, Any], bool]:
    """Fetch model catalog from GET /models when online, else local fallback."""
    if api_online:
        try:
            api = client or get_api_client()
            return api.get_models(), True
        except ApiClientError:
            pass

    canonical, extra, p4_map, notes = build_model_catalog()
    from backend.services import _family_to_schema, _sanitize_metrics_payload, _version_to_schema

    payload = {
        "canonical": [_family_to_schema(item).model_dump() for item in canonical],
        "extra_versions": [_version_to_schema(v).model_dump() for v in extra],
        "phase4_benchmark": {k: _sanitize_metrics_payload(v) for k, v in p4_map.items()},
        "notes": notes,
    }
    return payload, False


def fetch_knowledge_entry(
    code: str,
    *,
    api_online: bool,
    client: ColoVisionApiClient | None = None,
) -> TissueKnowledgeEntry:
    """Fetch a single tissue knowledge card via GET /knowledge/{code} with fallback."""
    if api_online:
        try:
            api = client or get_api_client()
            return _dict_to_knowledge_entry(api.get_knowledge(code))
        except ApiClientError:
            pass
    return get_tissue_knowledge(code)


def fetch_knowledge_verification_counts(
    *,
    api_online: bool,
    client: ColoVisionApiClient | None = None,
) -> tuple[int, int]:
    if api_online:
        try:
            api = client or get_api_client()
            payload = api.list_knowledge()
            return int(payload.get("verified_count", 0)), int(payload.get("total_count", 9))
        except ApiClientError:
            pass
    entries = list_tissue_knowledge()
    return sum(1 for e in entries if e.is_verified), len(entries)


def submit_analyze(
    filename: str,
    raw_bytes: bytes,
    *,
    model_name: str | None,
    model_version: str | None,
    confidence_threshold: float,
    save_to_history: bool,
    store_image_consent: bool,
    demo_mode: bool,
    api_online: bool,
    client: ColoVisionApiClient | None = None,
) -> tuple[UiAnalyzeResult | None, str | None]:
    """Run analysis through FastAPI POST /analyze when online, else local Stage 3 engine."""
    registry_root = Path(
        os.environ.get("COLOVISION_REGISTRY_ROOT", str(DEFAULT_REGISTRY_ROOT))
    )
    if api_online:
        try:
            api = client or get_api_client()
            res = api.analyze(
                filename,
                raw_bytes,
                model_name=model_name,
                model_version=model_version,
                confidence_threshold=confidence_threshold,
                save_run=save_to_history,
                store_image_consent=store_image_consent,
                demo_mode=demo_mode,
            )
            visuals = res.get("visuals", {})
            return (
                UiAnalyzeResult(
                    analysis_id=str(res["analysis_id"]),
                    timestamp_utc=str(res["timestamp_utc"]),
                    assessment_status=str(res["assessment_status"]),
                    report=dict(res["report"]),
                    markdown_report=str(res["markdown_report"]),
                    viewer_modes_available=dict(res["viewer_modes_available"]),
                    viewer_mode_notes=dict(res["viewer_mode_notes"]),
                    original_image=decode_png_b64(visuals.get("original_png_b64")),
                    patch_grid_image=decode_png_b64(visuals.get("patch_grid_png_b64")),
                    gradcam_image=decode_png_b64(visuals.get("gradcam_png_b64")),
                    anomaly_heatmap_image=decode_png_b64(visuals.get("anomaly_heatmap_png_b64")),
                    patch_anomalies=tuple(
                        (a["index"], a["score"], a["flagged"])
                        for a in res.get("patch_anomalies", [])
                    ),
                    saved_run_id=res.get("saved_run_id"),
                    saved_created=res.get("saved_created"),
                    via_api=True,
                ),
                None,
            )
        except ApiClientError as exc:
            if not exc.is_connection_error:
                return None, exc.detail
            # Connection lost mid-request -> fall through cleanly to local fallback

    specimen, err = validate_uploaded_image(filename, raw_bytes, max_upload_mb=MAX_UPLOAD_MB)
    if err or specimen is None:
        return None, err or "Image validation failed."

    caps = inspect_registered_models(registry_root=registry_root)
    selected = None
    if model_name:
        for cap in caps:
            if cap.model_name == model_name and (not model_version or cap.version == model_version):
                selected = cap
                break
    elif caps:
        ready = [c for c in caps if c.available]
        selected = ready[-1] if ready else None

    outcome = run_analyze_pipeline(
        specimen,
        selected,
        confidence_threshold=confidence_threshold,
        registry_root=registry_root,
        is_demo_preview=demo_mode,
    )
    saved_id: str | None = None
    saved_created: bool | None = None
    if save_to_history:
        try:
            saved_id, saved_created = save_run(
                outcome.report,
                outcome.markdown_report,
                store_image_consent=store_image_consent,
                image_rgb=specimen.image_rgb if store_image_consent else None,
            )
        except RunHistoryError as exc:
            return None, str(exc)

    return (
        UiAnalyzeResult(
            analysis_id=outcome.report.analysis_id,
            timestamp_utc=outcome.report.timestamp_utc,
            assessment_status=outcome.report.assessment_status,
            report=outcome.report.to_dict(),
            markdown_report=outcome.markdown_report,
            viewer_modes_available=dict(outcome.viewer_modes_available),
            viewer_mode_notes=dict(outcome.viewer_mode_notes),
            original_image=outcome.specimen.image_rgb,
            patch_grid_image=outcome.patch_grid.overlay_image,
            gradcam_image=outcome.gradcam_image,
            anomaly_heatmap_image=outcome.anomaly_heatmap_image,
            patch_anomalies=outcome.patch_anomalies,
            saved_run_id=saved_id,
            saved_created=saved_created,
            via_api=False,
        ),
        None,
    )


def submit_compare(
    filename: str,
    raw_bytes: bytes,
    *,
    model_ids: list[str],
    confidence_threshold: float,
    demo_mode: bool,
    api_online: bool,
    client: ColoVisionApiClient | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Run multi-model comparison through FastAPI POST /compare when online, else local fallback."""
    if api_online:
        try:
            api = client or get_api_client()
            return (
                api.compare(
                    filename,
                    raw_bytes,
                    model_ids=model_ids or None,
                    confidence_threshold=confidence_threshold,
                    demo_mode=demo_mode,
                ),
                None,
            )
        except ApiClientError as exc:
            if not exc.is_connection_error:
                return None, exc.detail

    specimen, err = validate_uploaded_image(filename, raw_bytes, max_upload_mb=MAX_UPLOAD_MB)
    if err or specimen is None:
        return None, err or "Image validation failed."

    caps = inspect_registered_models(registry_root=registry_root)
    chosen = []
    for token in model_ids:
        name, _, ver = token.partition("/")
        for cap in caps:
            if cap.model_name == name and (not ver or cap.version == ver):
                chosen.append(cap)
                break
    summary = run_multi_model_comparison(
        specimen,
        chosen,
        confidence_threshold=confidence_threshold,
        is_demo_preview=demo_mode,
    )
    return (
        {
            "specimen_filename": summary.specimen.filename,
            "specimen_width": summary.specimen.width,
            "specimen_height": summary.specimen.height,
            "specimen_sha256": summary.specimen.sha256,
            "agreement_status": summary.agreement_status,
            "agreement_label": summary.agreement_label,
            "distinct_predictions": list(summary.distinct_predictions),
            "assessed_count": summary.assessed_count,
            "unable_count": summary.unable_count,
            "entries": [
                {
                    "model_name": e.model_name,
                    "version": e.version,
                    "model_type": e.model_type,
                    "available": e.available,
                    "assessment_status": e.outcome.report.assessment_status if e.outcome else None,
                    "predicted_class_code": e.outcome.report.predicted_class_code if e.outcome else None,
                    "predicted_class_name": e.outcome.report.predicted_class_name if e.outcome else None,
                    "confidence": e.outcome.report.confidence if e.outcome else None,
                    "probabilities": e.outcome.report.probabilities if e.outcome else None,
                    "anomaly_status": e.outcome.report.unusual_patterns.status if e.outcome else None,
                    "anomaly_flagged": e.outcome.report.unusual_patterns.is_flagged if e.outcome else None,
                    "inference_time_ms": e.outcome.report.inference_time_ms if e.outcome else None,
                    "error": e.error,
                }
                for e in summary.entries
            ],
        },
        None,
    )


def fetch_runs(
    *,
    search: str,
    model_filter: str,
    class_filter: str,
    status_filter: str,
    api_online: bool,
    client: ColoVisionApiClient | None = None,
) -> tuple[int, list[dict[str, Any]], str | None]:
    """List saved runs via GET /runs when online, else local SQLite fallback."""
    if api_online:
        try:
            api = client or get_api_client()
            payload = api.list_runs(
                search=search,
                model=model_filter,
                tissue_class=class_filter,
                status=status_filter,
            )
            return int(payload.get("total", 0)), list(payload.get("runs", [])), None
        except ApiClientError as exc:
            if not exc.is_connection_error:
                return 0, [], exc.detail

    try:
        total = count_runs()
        recs = list_runs(
            search=search,
            model_filter=model_filter,
            class_filter=class_filter,
            status_filter=status_filter,
        )
        return (
            total,
            [
                {
                    "run_id": r.run_id,
                    "timestamp_utc": r.timestamp_utc,
                    "image_sha256": r.image_sha256,
                    "image_filename": r.image_filename,
                    "image_width": r.image_width,
                    "image_height": r.image_height,
                    "has_stored_image": bool(r.stored_image_path),
                    "model_name": r.model_name,
                    "model_version": r.model_version,
                    "assessment_status": r.assessment_status,
                    "predicted_class": r.predicted_class,
                    "confidence": r.confidence,
                    "anomaly_status": r.anomaly_status,
                    "anomaly_flagged": r.anomaly_flagged,
                    "flagged_patch_count": r.flagged_patch_count,
                    "inference_time_ms": r.inference_time_ms,
                    "is_demo_preview": r.is_demo_preview,
                    "_local_record": r,
                }
                for r in recs
            ],
            None,
        )
    except RunHistoryError as exc:
        return 0, [], str(exc)


def fetch_run_markdown(
    run_id: str,
    *,
    local_record: SavedRunRecord | None = None,
    api_online: bool,
    client: ColoVisionApiClient | None = None,
) -> tuple[str | None, str | None]:
    if api_online:
        try:
            api = client or get_api_client()
            detail = api.get_run(run_id)
            return str(detail.get("report_markdown", "")), None
        except ApiClientError as exc:
            if not exc.is_connection_error:
                return None, exc.detail

    if local_record is not None:
        return local_record.report_markdown, None
    try:
        rec = get_run(run_id)
        return (rec.report_markdown, None) if rec else (None, f"Run '{run_id}' not found.")
    except RunHistoryError as exc:
        return None, str(exc)


def fetch_run_pdf_bytes(
    run_id: str,
    *,
    local_record: SavedRunRecord | None = None,
    api_online: bool,
    client: ColoVisionApiClient | None = None,
) -> tuple[bytes | None, str | None]:
    if api_online:
        try:
            api = client or get_api_client()
            return api.download_run_pdf(run_id), None
        except ApiClientError as exc:
            if not exc.is_connection_error:
                return None, exc.detail

    try:
        rec = local_record or get_run(run_id)
        if rec is None:
            return None, f"Run '{run_id}' not found."
        return generate_pdf_bytes(reconstruct_report_data(rec))
    except RunHistoryError as exc:
        return None, str(exc)


def delete_saved_run(
    run_id: str,
    *,
    api_online: bool,
    client: ColoVisionApiClient | None = None,
) -> tuple[bool, str | None]:
    if api_online:
        try:
            api = client or get_api_client()
            res = api.delete_run(run_id)
            return bool(res.get("deleted", False)), None
        except ApiClientError as exc:
            if not exc.is_connection_error:
                return False, exc.detail
    try:
        return delete_run(run_id), None
    except RunHistoryError as exc:
        return False, str(exc)
