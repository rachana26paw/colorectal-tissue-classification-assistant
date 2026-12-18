from pathlib import Path
from typing import Any

import numpy as np


class ClassConditionalKNN:
    def __init__(self, k: int = 10, num_classes: int = 9) -> None:
        if k < 1 or num_classes != 9:
            raise ValueError("k must be positive and num_classes must be 9")
        self.k = int(k)
        self.num_classes = int(num_classes)
        self.references: dict[int, np.ndarray] = {}

    @staticmethod
    def _normalize(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        if values.ndim != 2 or not np.isfinite(values).all():
            raise ValueError("Embeddings must be a finite 2D array")
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        return np.divide(values, norms, out=np.zeros_like(values), where=norms > 0)

    def fit(self, embeddings: np.ndarray, labels: np.ndarray) -> "ClassConditionalKNN":
        embeddings = np.asarray(embeddings, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int64)
        if embeddings.ndim != 2 or labels.shape != (len(embeddings),) or not len(labels):
            raise ValueError("Training embeddings and labels have incompatible shapes")
        if np.any((labels < 0) | (labels >= self.num_classes)):
            raise ValueError("Labels must use the fixed class indices 0..8")
        normalized = self._normalize(embeddings)
        references = {}
        for class_index in range(self.num_classes):
            class_rows = normalized[labels == class_index]
            if not len(class_rows):
                raise ValueError(f"No training reference embeddings for class index {class_index}")
            references[class_index] = class_rows
        self.references = references
        return self

    def score_against_class(self, embeddings: np.ndarray, class_index: int) -> np.ndarray:
        if class_index not in self.references:
            raise ValueError(f"No reference embeddings for class index {class_index}")
        query = self._normalize(embeddings)
        reference = self.references[class_index]
        similarities = query @ reference.T
        distances = np.clip(1.0 - similarities, 0.0, 2.0)
        neighbor_count = min(self.k, len(reference))
        nearest = np.partition(distances, neighbor_count - 1, axis=1)[:, :neighbor_count]
        return nearest.mean(axis=1)

    def score(self, embeddings: np.ndarray, predicted_classes: np.ndarray) -> np.ndarray:
        predicted_classes = np.asarray(predicted_classes, dtype=np.int64)
        if predicted_classes.shape != (len(embeddings),):
            raise ValueError("predicted_classes must contain one index per embedding")
        if np.any((predicted_classes < 0) | (predicted_classes >= self.num_classes)):
            raise ValueError("predicted_classes must use the fixed class indices 0..8")
        output = np.empty(len(predicted_classes), dtype=np.float32)
        for class_index in np.unique(predicted_classes):
            mask = predicted_classes == class_index
            output[mask] = self.score_against_class(np.asarray(embeddings)[mask], int(class_index))
        return output

    def save(self, path: str | Path) -> None:
        if len(self.references) != self.num_classes:
            raise RuntimeError("Fit the detector before saving it")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {"k": np.asarray(self.k), "num_classes": np.asarray(self.num_classes)}
        payload.update({f"class_{index}": value for index, value in self.references.items()})
        with path.open("wb") as handle:
            np.savez_compressed(handle, **payload)

    @classmethod
    def load(cls, path: str | Path) -> "ClassConditionalKNN":
        with np.load(path, allow_pickle=False) as archive:
            detector = cls(k=int(archive["k"]), num_classes=int(archive["num_classes"]))
            detector.references = {
                index: np.asarray(archive[f"class_{index}"], dtype=np.float32)
                for index in range(detector.num_classes)
            }
        return detector


def calibrate_thresholds(
    detector: ClassConditionalKNN,
    validation_embeddings: np.ndarray,
    validation_labels: np.ndarray,
    percentile: float = 95.0,
) -> tuple[dict[int, float], dict[int, np.ndarray]]:
    if not 0 < percentile <= 100:
        raise ValueError("percentile must be in (0, 100]")
    labels = np.asarray(validation_labels, dtype=np.int64)
    if labels.shape != (len(validation_embeddings),):
        raise ValueError("Validation labels and embeddings have incompatible shapes")
    thresholds = {}
    per_class_scores = {}
    for class_index in range(detector.num_classes):
        class_embeddings = np.asarray(validation_embeddings)[labels == class_index]
        if not len(class_embeddings):
            raise ValueError(f"No validation examples for class index {class_index}")
        scores = detector.score_against_class(class_embeddings, class_index)
        thresholds[class_index] = float(np.percentile(scores, percentile))
        per_class_scores[class_index] = scores
    return thresholds, per_class_scores
