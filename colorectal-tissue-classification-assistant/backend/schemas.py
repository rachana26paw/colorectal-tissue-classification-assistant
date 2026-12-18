"""Pydantic v2 API response schemas with strict path & secret redaction."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "colovision-api"
    api_version: str = "0.5.0"
    registered_models_count: int
    inference_ready_count: int
    tf_worker_available: bool
    history_db_ready: bool
    provisional_confidence_threshold: float
    threshold_calibrated: bool


class LifecycleSchema(BaseModel):
    implemented: bool
    registered: bool
    trained: bool
    val_evaluated: bool
    test_evaluated: bool
    available_for_inference: bool
    unavailable_reason: str | None = None


class ModelVersionSchema(BaseModel):
    model_name: str
    version: str
    model_type: str
    lifecycle: LifecycleSchema
    weight_size_bytes: int | None = None
    preprocess: dict[str, Any] = Field(default_factory=dict)
    metrics_val: dict[str, Any] | None = None
    metrics_test: dict[str, Any] | None = None
    anomaly_available: bool = False
    warnings: list[str] = Field(default_factory=list)


class CanonicalModelFamilySchema(BaseModel):
    registry_name: str
    display_name: str
    short_name: str
    model_type: str
    architecture: str
    explainability: str
    lifecycle: LifecycleSchema
    latest: ModelVersionSchema | None = None
    versions: list[ModelVersionSchema] = Field(default_factory=list)


class ModelsResponse(BaseModel):
    canonical: list[CanonicalModelFamilySchema]
    extra_versions: list[ModelVersionSchema] = Field(default_factory=list)
    phase4_benchmark: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class TissueKnowledgeSchema(BaseModel):
    code: str
    name: str
    definition: str
    main_cells: str
    microscopic_appearance: str
    function: str
    relevance_to_colon: str
    disease_associations: str
    sources: list[str] = Field(default_factory=list)
    verified_by: str
    is_verified: bool
    verification_label: str
    is_fallback: bool = False


class KnowledgeListResponse(BaseModel):
    entries: list[TissueKnowledgeSchema]
    verified_count: int
    total_count: int


class PatchPredictionSchema(BaseModel):
    index: int
    row: int
    col: int
    box: list[int]
    predicted_code: str
    confidence: float


class VisualImagesBase64(BaseModel):
    original_png_b64: str | None = None
    patch_grid_png_b64: str | None = None
    gradcam_png_b64: str | None = None
    anomaly_heatmap_png_b64: str | None = None


class AnalyzeResponse(BaseModel):
    analysis_id: str
    timestamp_utc: str
    assessment_status: str
    report: dict[str, Any]
    markdown_report: str
    viewer_modes_available: dict[str, bool]
    viewer_mode_notes: dict[str, str]
    patch_predictions: list[PatchPredictionSchema] = Field(default_factory=list)
    patch_anomalies: list[dict[str, Any]] = Field(default_factory=list)
    visuals: VisualImagesBase64
    saved_run_id: str | None = None
    saved_created: bool | None = None


class CompareModelResultSchema(BaseModel):
    model_name: str
    version: str
    model_type: str
    available: bool
    assessment_status: str | None = None
    predicted_class_code: str | None = None
    predicted_class_name: str | None = None
    confidence: float | None = None
    probabilities: dict[str, float] | None = None
    anomaly_status: str | None = None
    anomaly_flagged: bool | None = None
    inference_time_ms: float | None = None
    error: str | None = None


class CompareResponse(BaseModel):
    specimen_filename: str
    specimen_width: int
    specimen_height: int
    specimen_sha256: str
    agreement_status: str
    agreement_label: str
    distinct_predictions: list[str] = Field(default_factory=list)
    assessed_count: int
    unable_count: int
    entries: list[CompareModelResultSchema] = Field(default_factory=list)


class RunSummarySchema(BaseModel):
    run_id: str
    timestamp_utc: str
    image_sha256: str
    image_filename: str
    image_width: int
    image_height: int
    has_stored_image: bool
    model_name: str | None = None
    model_version: str | None = None
    assessment_status: str
    predicted_class: str | None = None
    confidence: float | None = None
    anomaly_status: str
    anomaly_flagged: bool | None = None
    flagged_patch_count: int | None = None
    inference_time_ms: float | None = None
    is_demo_preview: bool = False


class RunDetailSchema(RunSummarySchema):
    probabilities: dict[str, float] | None = None
    report_markdown: str
    report_json: dict[str, Any] = Field(default_factory=dict)


class RunListResponse(BaseModel):
    total: int
    count: int
    runs: list[RunSummarySchema] = Field(default_factory=list)


class DeleteRunResponse(BaseModel):
    deleted: bool
    run_id: str
