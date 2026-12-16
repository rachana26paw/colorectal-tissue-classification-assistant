"""Structured report data models and mandatory scientific wording constants."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.knowledge.loader import TissueKnowledgeEntry

MANDATORY_DISCLAIMER = (
    "This is a research and education prototype. It is not a diagnosis. "
    "A pathologist must review any finding."
)

STANDARD_LIMITATIONS: tuple[str, ...] = (
    "NCT-CRC-HE-100K lacks patient identifiers; validation metrics may be optimistic and final benchmarks use CRC-VAL-HE-7K.",
    "Unusual-pattern scoring measures embedding distance to reference patches and never indicates disease, cancer, or malignancy.",
    "Normal-labeled NCT patches originate from cancer-patient resections and may contain unseen histological changes.",
    "Low-confidence predictions, non-tissue inputs, or predicted BACK regions trigger an 'Unable to assess' output.",
)


@dataclass(frozen=True)
class ImageSummary:
    filename: str
    width: int
    height: int
    original_mode: str
    converted_to_rgb: bool
    file_size_bytes: int
    sha256: str
    analysis_mode: str  # "single_patch_224" | "whole_image_and_patch_grid" | "resized_small_image"
    patch_count: int = 0
    grid_rows: int = 0
    grid_cols: int = 0
    quality_warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelSummary:
    model_name: str | None = None
    model_version: str | None = None
    model_type: str | None = None
    available: bool = False
    unavailable_reason: str | None = None


@dataclass(frozen=True)
class UnusualPatternSummary:
    status: str = "unavailable"  # "available" | "unavailable"
    score: float | None = None
    threshold: float | None = None
    is_flagged: bool | None = None
    flagged_patch_count: int | None = None
    total_patches: int | None = None
    unavailable_reason: str | None = "Path Foundation embeddings and calibrated anomaly detector are not available."


@dataclass(frozen=True)
class VisualExplanationsSummary:
    patch_grid_available: bool = False
    patch_grid_note: str = "Not applicable for native 224x224 patch."
    gradcam_available: bool = False
    gradcam_note: str = "Unavailable (requires a registered CNN model)."
    anomaly_heatmap_available: bool = False
    anomaly_heatmap_note: str = "Unavailable (requires Path Foundation embeddings and anomaly detector)."
    similar_patches_available: bool = False
    similar_patches_note: str = "Unavailable (requires Path Foundation embeddings and training reference archive)."
    similar_patch_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class AnalysisReportData:
    analysis_id: str
    timestamp_utc: str
    image: ImageSummary
    model: ModelSummary
    assessment_status: str  # "assessed" | "unable_to_assess" | "model_unavailable"
    unable_to_assess_reasons: tuple[str, ...] = ()
    predicted_class_code: str | None = None
    predicted_class_name: str | None = None
    confidence: float | None = None
    confidence_threshold: float = 0.60
    threshold_calibrated: bool = False
    probabilities: dict[str, float] | None = None
    inference_time_ms: float | None = None
    unusual_patterns: UnusualPatternSummary = field(default_factory=UnusualPatternSummary)
    explanations: VisualExplanationsSummary = field(default_factory=VisualExplanationsSummary)
    knowledge: TissueKnowledgeEntry | None = None
    is_demo_preview: bool = False
    limitations: tuple[str, ...] = STANDARD_LIMITATIONS
    disclaimer: str = MANDATORY_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return {
            "analysis_id": self.analysis_id,
            "timestamp_utc": self.timestamp_utc,
            "is_demo_preview": self.is_demo_preview,
            "assessment_status": self.assessment_status,
            "unable_to_assess_reasons": list(self.unable_to_assess_reasons),
            "image": {
                "filename": self.image.filename,
                "width": self.image.width,
                "height": self.image.height,
                "original_mode": self.image.original_mode,
                "converted_to_rgb": self.image.converted_to_rgb,
                "file_size_bytes": self.image.file_size_bytes,
                "sha256": self.image.sha256,
                "analysis_mode": self.image.analysis_mode,
                "patch_count": self.image.patch_count,
                "grid_rows": self.image.grid_rows,
                "grid_cols": self.image.grid_cols,
                "quality_warnings": list(self.image.quality_warnings),
            },
            "model": {
                "model_name": self.model.model_name,
                "model_version": self.model.model_version,
                "model_type": self.model.model_type,
                "available": self.model.available,
                "unavailable_reason": self.model.unavailable_reason,
            },
            "prediction": {
                "predicted_class_code": self.predicted_class_code,
                "predicted_class_name": self.predicted_class_name,
                "confidence": self.confidence,
                "confidence_threshold": self.confidence_threshold,
                "threshold_calibrated": self.threshold_calibrated,
                "probabilities": self.probabilities,
                "inference_time_ms": self.inference_time_ms,
            },
            "unusual_patterns": {
                "status": self.unusual_patterns.status,
                "score": self.unusual_patterns.score,
                "threshold": self.unusual_patterns.threshold,
                "is_flagged": self.unusual_patterns.is_flagged,
                "flagged_patch_count": self.unusual_patterns.flagged_patch_count,
                "total_patches": self.unusual_patterns.total_patches,
                "unavailable_reason": self.unusual_patterns.unavailable_reason,
            },
            "explanations": {
                "patch_grid_available": self.explanations.patch_grid_available,
                "patch_grid_note": self.explanations.patch_grid_note,
                "gradcam_available": self.explanations.gradcam_available,
                "gradcam_note": self.explanations.gradcam_note,
                "anomaly_heatmap_available": self.explanations.anomaly_heatmap_available,
                "anomaly_heatmap_note": self.explanations.anomaly_heatmap_note,
                "similar_patches_available": self.explanations.similar_patches_available,
                "similar_patches_note": self.explanations.similar_patches_note,
                "similar_patch_paths": list(self.explanations.similar_patch_paths),
            },
            "knowledge": self.knowledge.to_dict() if self.knowledge else None,
            "limitations": list(self.limitations),
            "disclaimer": self.disclaimer,
        }
