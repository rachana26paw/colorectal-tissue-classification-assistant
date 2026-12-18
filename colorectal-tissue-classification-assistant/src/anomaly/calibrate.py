import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.anomaly.detector import ClassConditionalKNN, calibrate_thresholds
from src.data.dataset import CLASS_NAMES
from src.eval.perturb import PERTURBATIONS
from src.models.pathfound_classifier import load_embedding_archive
from src.registry.model_registry import DEFAULT_REGISTRY_ROOT, load_model, model_version_dir


def _read_validation_archive(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    with np.load(path, allow_pickle=False) as archive:
        required = {"emb", "labels", "file_paths"}
        if not required.issubset(archive.files):
            raise ValueError(f"{path} is missing required arrays")
        emb = np.asarray(archive["emb"], dtype=np.float32)
        labels = np.asarray(archive["labels"], dtype=np.int64)
        paths = archive["file_paths"].astype(str).tolist()
    if emb.ndim != 2 or emb.shape[1] != 384 or labels.shape != (len(emb),) or len(paths) != len(emb):
        raise ValueError(f"Invalid validation embedding archive: {path}")
    if not np.isfinite(emb).all():
        raise ValueError(f"Non-finite embedding values in {path}")
    return emb, labels, paths


def _flag_rate(scores: np.ndarray, classes: np.ndarray, thresholds: dict[int, float]) -> float:
    cutoff = np.asarray([thresholds[int(index)] for index in classes], dtype=np.float32)
    return float(np.mean(scores > cutoff))


def _report_values(
    *,
    detector: ClassConditionalKNN,
    thresholds: dict[int, float],
    val_emb: np.ndarray,
    val_labels: np.ndarray,
    classifier: Any,
    embeddings_dir: Path,
) -> dict[str, Any]:
    val_predictions = np.asarray(classifier.predict(val_emb), dtype=np.int64)
    val_scores = detector.score(val_emb, val_predictions)
    clean_rate = _flag_rate(val_scores, val_predictions, thresholds)
    robust_rates = {}
    robust_file_paths = None
    robust_labels = None
    for perturbation in PERTURBATIONS:
        robust_path = embeddings_dir / f"val_robust_{perturbation}.npz"
        robust_emb, current_labels, current_paths = _read_validation_archive(robust_path)
        if robust_labels is None:
            robust_labels = current_labels
            robust_file_paths = current_paths
        elif not np.array_equal(current_labels, robust_labels) or current_paths != robust_file_paths:
            raise ValueError(f"{robust_path} rows do not match the other perturbed validation archives")
        robust_predictions = np.asarray(classifier.predict(robust_emb), dtype=np.int64)
        robust_scores = detector.score(robust_emb, robust_predictions)
        perturbed_flag_rate = _flag_rate(robust_scores, robust_predictions, thresholds)
        robust_rates[perturbation] = {
            "detection_rate": perturbed_flag_rate,
            "flag_rate": perturbed_flag_rate,
            "sample_count": int(len(robust_scores)),
        }

    tum_on_tum = detector.score_against_class(val_emb[val_labels == 8], 8)
    tum_on_norm = detector.score_against_class(val_emb[val_labels == 8], 6)
    return {
        "threshold_percentile": 95.0,
        "k": detector.k,
        "clean_validation_flag_rate": clean_rate,
        "clean_validation_count": int(len(val_labels)),
        "thresholds": {CLASS_NAMES[key]: value for key, value in thresholds.items()},
        "robust_validation": robust_rates,
        "cross_class_validation": {
            "query_true_class": "TUM",
            "reference_classes": ["TUM", "NORM"],
            "mean_score_tum_reference": float(tum_on_tum.mean()),
            "mean_score_norm_reference": float(tum_on_norm.mean()),
            "mean_score_separation_norm_minus_tum": float(tum_on_norm.mean() - tum_on_tum.mean()),
            "sample_count": int(len(tum_on_tum)),
        },
        "limits": [
            "No real abnormal labels are available for most classes; these rates are not anomaly accuracy.",
            "NCT images come from cancer patients, and a NORM patch may contain unseen changes.",
            "Describe the output only as an unusual pattern; do not make a diagnostic claim.",
        ],
    }


def calibrate(
    *,
    embeddings_dir: str | Path,
    model_name: str,
    model_version: str,
    registry_root: str | Path | None = None,
    output_root: str | Path | None = None,
    percentile: float = 95.0,
    k: int = 10,
) -> dict[str, Any]:
    embeddings_dir = Path(embeddings_dir).resolve()
    train_emb, train_labels, _ = load_embedding_archive(embeddings_dir, "train")
    val_emb, val_labels, _ = load_embedding_archive(embeddings_dir, "val")
    detector = ClassConditionalKNN(k=k).fit(train_emb, train_labels)
    thresholds, _ = calibrate_thresholds(detector, val_emb, val_labels, percentile)

    registry_root = Path(registry_root) if registry_root else DEFAULT_REGISTRY_ROOT
    classifier = load_model(model_name, model_version, registry_root=registry_root)
    report = _report_values(
        detector=detector,
        thresholds=thresholds,
        val_emb=val_emb,
        val_labels=val_labels,
        classifier=classifier,
        embeddings_dir=embeddings_dir,
    )
    report["threshold_percentile"] = float(percentile)
    report["k"] = int(k)

    version_dir = model_version_dir(model_name, model_version, registry_root)
    if not version_dir.is_dir():
        raise FileNotFoundError(f"Classifier registry version is missing: {version_dir}")
    artifact_dir = version_dir / "anomaly"
    artifact_dir.mkdir()
    detector.save(artifact_dir / "detector.npz")
    (artifact_dir / "thresholds.json").write_text(
        json.dumps({CLASS_NAMES[key]: value for key, value in thresholds.items()}, indent=2),
        encoding="utf-8",
    )
    output_root = Path(output_root) if output_root else Path(__file__).resolve().parents[2] / "experiments" / "phase2"
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "anomaly_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output_root / "anomaly_report.md").write_text(_markdown_report(report), encoding="utf-8")
    return report


def _markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 2 anomaly calibration",
        "",
        "Calibration and synthetic-perturbation checks use validation data only.",
        "",
        f"- k nearest references: {report['k']}",
        f"- Threshold percentile: {report['threshold_percentile']}",
        f"- Clean validation flag rate: {report['clean_validation_flag_rate']:.6f}",
        "",
        "## Per-class thresholds",
        "",
    ]
    lines.extend(f"- {name}: {value:.8f}" for name, value in report["thresholds"].items())
    lines.extend(["", "## Perturbed validation flag rates", ""])
    lines.extend(
        f"- {name}: {values['detection_rate']:.6f} (n={values['sample_count']})"
        for name, values in report["robust_validation"].items()
    )
    cross = report["cross_class_validation"]
    lines.extend(
        [
            "",
            "## Cross-class validation check",
            "",
            f"- TUM queries against TUM reference, mean cosine distance: {cross['mean_score_tum_reference']:.8f}",
            f"- TUM queries against NORM reference, mean cosine distance: {cross['mean_score_norm_reference']:.8f}",
            f"- Mean score separation (NORM minus TUM reference): {cross['mean_score_separation_norm_minus_tum']:.8f}",
            f"- Validation query count: {cross['sample_count']}",
            "",
            "## Limits",
            "",
        ]
    )
    lines.extend(f"- {limit}" for limit in report["limits"])
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate Phase 2 anomaly thresholds using validation data only.")
    parser.add_argument("--embeddings-dir", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--registry-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--percentile", type=float, default=95.0)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    result = calibrate(
        embeddings_dir=args.embeddings_dir,
        model_name=args.model_name,
        model_version=args.model_version,
        registry_root=args.registry_root,
        output_root=args.output_root,
        percentile=args.percentile,
        k=args.k,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
