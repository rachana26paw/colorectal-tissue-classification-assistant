from pathlib import Path

import numpy as np

from src.data.dataset import CLASS_NAMES


def _validate_labels(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    actual = np.asarray(y_true, dtype=np.int64)
    predicted = np.asarray(y_pred, dtype=np.int64)
    if actual.ndim != 1 or predicted.shape != actual.shape or actual.size == 0:
        raise ValueError("y_true and y_pred must be non-empty 1D arrays of equal length")
    if np.any((actual < 0) | (actual >= len(CLASS_NAMES))) or np.any(
        (predicted < 0) | (predicted >= len(CLASS_NAMES))
    ):
        raise ValueError("Labels must use the fixed class indices 0..8")
    return actual, predicted


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    actual, predicted = _validate_labels(y_true, y_pred)
    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    np.add.at(matrix, (actual, predicted), 1)
    return matrix


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    actual, predicted = _validate_labels(y_true, y_pred)
    matrix = confusion_matrix(actual, predicted)
    true_count = matrix.sum(axis=1)
    pred_count = matrix.sum(axis=0)
    true_positive = np.diag(matrix)
    precision = np.divide(true_positive, pred_count, out=np.zeros(len(CLASS_NAMES)), where=pred_count > 0)
    recall = np.divide(true_positive, true_count, out=np.zeros(len(CLASS_NAMES)), where=true_count > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(len(CLASS_NAMES)), where=(precision + recall) > 0)
    return {
        "accuracy": float(np.mean(actual == predicted)),
        "macro_f1": float(np.mean(f1)),
        "per_class": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(true_count[index]),
            }
            for index, name in enumerate(CLASS_NAMES)
        },
        "confusion_matrix": matrix.tolist(),
    }


def expected_calibration_error(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    bins: int = 15,
) -> tuple[float, list[dict[str, float | int]]]:
    actual = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or probs.shape != (actual.size, len(CLASS_NAMES)) or actual.ndim != 1 or not actual.size:
        raise ValueError("probabilities must have shape (n_samples, 9), matching y_true")
    if np.any((actual < 0) | (actual >= len(CLASS_NAMES))):
        raise ValueError("y_true must use the fixed class indices 0..8")
    if bins < 1 or not np.isfinite(probs).all() or np.any(probs < 0):
        raise ValueError("Invalid probability values or number of bins")
    row_sums = probs.sum(axis=1)
    if np.any(row_sums <= 0):
        raise ValueError("Each probability row must have a positive sum")
    probs = probs / row_sums[:, None]
    confidence = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == actual).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = []
    ece = 0.0
    for index in range(bins):
        selected = (confidence > edges[index]) & (confidence <= edges[index + 1])
        if index == 0:
            selected |= confidence == 0.0
        count = int(selected.sum())
        bin_confidence = float(confidence[selected].mean()) if count else 0.0
        bin_accuracy = float(correct[selected].mean()) if count else 0.0
        ece += count / actual.size * abs(bin_accuracy - bin_confidence)
        result.append(
            {
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "count": count,
                "confidence": bin_confidence,
                "accuracy": bin_accuracy,
            }
        )
    return float(ece), result


def save_reliability_plot(
    bins: list[dict[str, float | int]],
    output_path: str | Path,
) -> None:
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    confidence = [float(item["confidence"]) for item in bins if int(item["count"]) > 0]
    accuracy = [float(item["accuracy"]) for item in bins if int(item["count"]) > 0]
    fig, axis = plt.subplots(figsize=(6, 6))
    axis.plot([0, 1], [0, 1], "--", color="gray")
    axis.plot(confidence, accuracy, marker="o")
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Confidence", ylabel="Accuracy", title="Reliability diagram")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
