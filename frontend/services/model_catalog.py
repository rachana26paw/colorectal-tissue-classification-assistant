"""Dynamic model registry & evaluation artefact inspector for Models and Compare pages."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from frontend.config import CANONICAL_MODELS, CanonicalModelSpec
from frontend.services.analyze_engine import ModelCapability, inspect_registered_models
from src.registry.model_registry import DEFAULT_REGISTRY_ROOT

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPERIMENTS_ROOT = PROJECT_ROOT / "experiments"


@dataclass(frozen=True)
class ModelLifecycleStatus:
    implemented: bool
    registered: bool
    trained: bool
    val_evaluated: bool
    test_evaluated: bool
    available_for_inference: bool
    unavailable_reason: str | None = None


@dataclass(frozen=True)
class ModelVersionDetails:
    model_name: str
    version: str
    model_type: str
    registry_path: Path
    lifecycle: ModelLifecycleStatus
    weight_size_bytes: int | None
    preprocess: dict[str, Any]
    metadata: dict[str, Any]
    metrics_val: dict[str, Any] | None
    metrics_test: dict[str, Any] | None
    anomaly_available: bool
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class ModelFamilyCatalogItem:
    spec: CanonicalModelSpec
    versions: tuple[ModelVersionDetails, ...]
    latest: ModelVersionDetails | None
    lifecycle: ModelLifecycleStatus


def _read_json_safe(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file():
        return None, None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            return None, f"{path.name} is not a JSON object."
        return parsed, None
    except Exception as exc:
        return None, f"Invalid JSON in {path.name}: {type(exc).__name__}"


def _extract_metric_block(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Normalize both flat metrics dicts and Phase 4 nested {'metrics': {...}} dicts."""
    if not payload or not isinstance(payload, dict):
        return None
    nested = payload.get("metrics")
    if isinstance(nested, dict):
        merged = dict(nested)
        for extra in ("ece", "latency", "weight_size_bytes", "error_analysis", "robustness"):
            if extra in payload and extra not in merged:
                merged[extra] = payload[extra]
        return merged
    return payload


def extract_scalar(metrics: dict[str, Any] | None, key: str) -> float | None:
    block = _extract_metric_block(metrics)
    if not block:
        return None
    val = block.get(key)
    return float(val) if isinstance(val, (int, float)) else None


def extract_latency_ms(metrics: dict[str, Any] | None) -> float | None:
    if not metrics or not isinstance(metrics, dict):
        return None
    latency = metrics.get("latency")
    if isinstance(latency, dict):
        for field in ("milliseconds", "cpu_milliseconds_per_sample"):
            val = latency.get(field)
            if isinstance(val, (int, float)):
                return float(val)
    return None


def extract_per_class(metrics: dict[str, Any] | None) -> dict[str, dict[str, Any]] | None:
    block = _extract_metric_block(metrics)
    if not block:
        return None
    per_class = block.get("per_class")
    return per_class if isinstance(per_class, dict) else None


def extract_confusion_matrix(metrics: dict[str, Any] | None) -> list[list[int]] | None:
    block = _extract_metric_block(metrics)
    if not block:
        return None
    matrix = block.get("confusion_matrix")
    if isinstance(matrix, list) and len(matrix) == 9 and all(isinstance(r, list) and len(r) == 9 for r in matrix):
        return matrix
    return None


def format_bytes(size_bytes: int | None) -> str:
    if size_bytes is None:
        return "Unavailable"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def _scan_registry_versions(
    registry_root: Path,
    capabilities_by_key: dict[tuple[str, str], ModelCapability],
    phase4_models_map: dict[str, dict[str, Any]],
) -> list[ModelVersionDetails]:
    if not registry_root.is_dir():
        return []

    versions: list[ModelVersionDetails] = []
    for meta_path in sorted(registry_root.glob("*/*/metadata.json")):
        version_dir = meta_path.parent
        warnings: list[str] = []
        meta, meta_err = _read_json_safe(meta_path)
        if meta_err or not meta:
            warnings.append(meta_err or "Empty metadata.json.")
            name = version_dir.parent.name
            version = version_dir.name
            lifecycle = ModelLifecycleStatus(
                implemented=any(s.registry_name == name for s in CANONICAL_MODELS),
                registered=False,
                trained=False,
                val_evaluated=False,
                test_evaluated=False,
                available_for_inference=False,
                unavailable_reason=warnings[0],
            )
            versions.append(
                ModelVersionDetails(
                    model_name=name,
                    version=version,
                    model_type="unknown",
                    registry_path=version_dir,
                    lifecycle=lifecycle,
                    weight_size_bytes=None,
                    preprocess={},
                    metadata={},
                    metrics_val=None,
                    metrics_test=None,
                    anomaly_available=False,
                    warnings=tuple(warnings),
                )
            )
            continue

        name = str(meta.get("model", version_dir.parent.name))
        version = str(meta.get("version", version_dir.name))
        model_type = str(meta.get("model_type", "unknown"))
        weights_file = str(meta.get("weights_file", ""))
        weight_path = version_dir / weights_file if weights_file else None
        weight_size = weight_path.stat().st_size if weight_path and weight_path.is_file() else None
        if weight_size is None:
            warnings.append(f"Weights file missing: {weights_file or 'unspecified'}.")

        preprocess, prep_err = _read_json_safe(version_dir / "preprocess.json")
        if prep_err:
            warnings.append(prep_err)

        val_metrics, val_err = _read_json_safe(version_dir / "metrics_val.json")
        if val_err:
            warnings.append(val_err)

        test_metrics, test_err = _read_json_safe(version_dir / "metrics_test.json")
        if test_err:
            warnings.append(test_err)
        if test_metrics is None:
            p4_entry = phase4_models_map.get(f"{name}/{version}")
            if isinstance(p4_entry, dict):
                test_metrics = p4_entry

        anomaly_ok = (version_dir / "anomaly" / "detector.npz").is_file() and (
            version_dir / "anomaly" / "thresholds.json"
        ).is_file()

        cap = capabilities_by_key.get((name, version))
        avail_inf = bool(cap.available) if cap else False
        unavail_reason = cap.unavailable_reason if cap and not cap.available else (
            warnings[0] if not avail_inf and warnings else None
        )

        lifecycle = ModelLifecycleStatus(
            implemented=any(s.registry_name == name for s in CANONICAL_MODELS),
            registered=True,
            trained=weight_size is not None,
            val_evaluated=extract_scalar(val_metrics, "macro_f1") is not None
            or extract_scalar(val_metrics, "accuracy") is not None,
            test_evaluated=extract_scalar(test_metrics, "macro_f1") is not None
            or extract_scalar(test_metrics, "accuracy") is not None,
            available_for_inference=avail_inf,
            unavailable_reason=unavail_reason,
        )

        versions.append(
            ModelVersionDetails(
                model_name=name,
                version=version,
                model_type=model_type,
                registry_path=version_dir,
                lifecycle=lifecycle,
                weight_size_bytes=weight_size,
                preprocess=preprocess or {},
                metadata=meta,
                metrics_val=val_metrics,
                metrics_test=test_metrics,
                anomaly_available=anomaly_ok,
                warnings=tuple(warnings),
            )
        )
    return versions


def load_phase4_benchmark(
    experiments_root: str | Path = DEFAULT_EXPERIMENTS_ROOT,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Read genuine saved Phase 4 test evaluation results if present."""
    root = Path(experiments_root)
    metrics_file = root / "phase4" / "metrics_test.json"
    data, err = _read_json_safe(metrics_file)
    if err:
        return {}, err
    if not data:
        return {}, None
    models_section = data.get("models")
    if not isinstance(models_section, dict):
        return {}, "experiments/phase4/metrics_test.json is missing a valid 'models' map."
    cleaned = {str(k): v for k, v in models_section.items() if isinstance(v, dict)}
    return cleaned, None


def build_model_catalog(
    registry_root: str | Path = DEFAULT_REGISTRY_ROOT,
    experiments_root: str | Path = DEFAULT_EXPERIMENTS_ROOT,
    embeddings_dir: str | Path | None = None,
) -> tuple[list[ModelFamilyCatalogItem], list[ModelVersionDetails], dict[str, dict[str, Any]], list[str]]:
    """Build complete dynamic catalog of canonical model families + any extra registered versions."""
    reg_root = Path(registry_root)
    exp_root = Path(experiments_root)
    notes: list[str] = []

    phase4_map, p4_err = load_phase4_benchmark(exp_root)
    if p4_err:
        notes.append(p4_err)

    caps = inspect_registered_models(registry_root=reg_root, embeddings_dir=embeddings_dir)
    caps_by_key = {(c.model_name, c.version): c for c in caps}

    all_versions = _scan_registry_versions(reg_root, caps_by_key, phase4_map)

    canonical_items: list[ModelFamilyCatalogItem] = []
    for spec in CANONICAL_MODELS:
        matched = tuple(v for v in all_versions if v.model_name == spec.registry_name)
        latest = matched[-1] if matched else None
        if latest is not None:
            lifecycle = latest.lifecycle
        else:
            lifecycle = ModelLifecycleStatus(
                implemented=True,
                registered=False,
                trained=False,
                val_evaluated=False,
                test_evaluated=False,
                available_for_inference=False,
                unavailable_reason="Not registered in experiments/models/.",
            )
        canonical_items.append(
            ModelFamilyCatalogItem(
                spec=spec,
                versions=matched,
                latest=latest,
                lifecycle=lifecycle,
            )
        )

    canonical_names = {s.registry_name for s in CANONICAL_MODELS}
    extra_versions = [v for v in all_versions if v.model_name not in canonical_names]
    return canonical_items, extra_versions, phase4_map, notes
