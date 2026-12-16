"""Multi-model single-image comparison service reusing the Stage 3 Analyze engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from frontend.config import PROVISIONAL_CONFIDENCE_THRESHOLD
from frontend.services.analyze_engine import (
    AnalyzeOutcome,
    ModelCapability,
    ValidatedSpecimen,
    run_analyze_pipeline,
)
from src.registry.model_registry import DEFAULT_REGISTRY_ROOT


@dataclass(frozen=True)
class ModelComparisonEntry:
    model_name: str
    version: str
    model_type: str
    available: bool
    outcome: AnalyzeOutcome | None
    error: str | None = None


@dataclass(frozen=True)
class ComparisonSummary:
    specimen: ValidatedSpecimen
    entries: tuple[ModelComparisonEntry, ...]
    agreement_status: str  # "agree" | "disagree" | "single_model" | "no_predictions"
    agreement_label: str
    distinct_predictions: tuple[str, ...]
    assessed_count: int
    unable_count: int


def run_multi_model_comparison(
    specimen: ValidatedSpecimen,
    models: list[ModelCapability],
    *,
    confidence_threshold: float = PROVISIONAL_CONFIDENCE_THRESHOLD,
    registry_root: str | Path = DEFAULT_REGISTRY_ROOT,
    is_demo_preview: bool = False,
) -> ComparisonSummary:
    """Run all selected models independently on the same specimen with per-model failure isolation."""
    results: list[ModelComparisonEntry] = []
    assessed_preds: list[str] = []
    unable_count = 0

    for cap in models:
        try:
            outcome = run_analyze_pipeline(
                specimen,
                cap,
                confidence_threshold=confidence_threshold,
                registry_root=registry_root,
                is_demo_preview=is_demo_preview,
            )
            rep = outcome.report
            if rep.assessment_status == "assessed" and rep.predicted_class_code:
                assessed_preds.append(rep.predicted_class_code)
            elif rep.assessment_status == "unable_to_assess":
                unable_count += 1
            results.append(
                ModelComparisonEntry(
                    model_name=cap.model_name,
                    version=cap.version,
                    model_type=cap.model_type,
                    available=rep.model.available,
                    outcome=outcome,
                )
            )
        except Exception as exc:
            results.append(
                ModelComparisonEntry(
                    model_name=cap.model_name,
                    version=cap.version,
                    model_type=cap.model_type,
                    available=False,
                    outcome=None,
                    error=f"Comparison failed for {cap.model_name}: {type(exc).__name__}: {exc}",
                )
            )

    distinct = tuple(dict.fromkeys(assessed_preds))
    if len(assessed_preds) == 0:
        status = "no_predictions"
        label = (
            f"Unable to assess across {unable_count} model(s)"
            if unable_count > 0
            else "No models available for inference"
        )
    elif len(assessed_preds) == 1:
        status = "single_model"
        label = f"Single model assessed: {assessed_preds[0]}"
    elif len(distinct) == 1:
        status = "agree"
        label = f"Models agree: {distinct[0]} ({len(assessed_preds)}/{len(assessed_preds)})"
    else:
        status = "disagree"
        label = f"Models disagree ({len(distinct)} distinct predictions: {', '.join(distinct)})"

    return ComparisonSummary(
        specimen=specimen,
        entries=tuple(results),
        agreement_status=status,
        agreement_label=label,
        distinct_predictions=distinct,
        assessed_count=len(assessed_preds),
        unable_count=unable_count,
    )
