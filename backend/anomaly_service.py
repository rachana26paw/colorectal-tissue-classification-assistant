"""Anomaly detection service integrating ClassConditionalKNN detector.

Loads the trained detector from a model version's anomaly/ folder
(detector.npz + thresholds.json) created by Phase 2 calibration.
"""

import json
import numpy as np
from pathlib import Path
from typing import Any

from src.anomaly.detector import ClassConditionalKNN


class AnomalyService:
    """Anomaly detection for a specific model version.

    Uses the per-class KNN detector and thresholds saved during Phase 2
    calibration (anomaly/detector.npz + anomaly/thresholds.json).
    """

    def __init__(self, model_name: str, model_version: str, registry_root: Path | str = "experiments/models"):
        self.registry_root = Path(registry_root).resolve()
        self.version_dir = self.registry_root / model_name / model_version
        self.anomaly_dir = self.version_dir / "anomaly"
        self.detector: ClassConditionalKNN | None = None
        self.thresholds: dict[str, float] = {}
        self.k: int = 10
        self._load()

    def _load(self) -> None:
        detector_path = self.anomaly_dir / "detector.npz"
        thresholds_path = self.anomaly_dir / "thresholds.json"

        if detector_path.is_file() and thresholds_path.is_file():
            self.detector = ClassConditionalKNN.load(detector_path)
            self.thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
            # thresholds.json keys are class names (e.g. "ADI", "BACK")
            # Detector uses class indices (0-8)
            from src.data.dataset import CLASS_TO_INDEX
            self._index_thresholds = {
                CLASS_TO_INDEX[name]: val for name, val in self.thresholds.items()
                if name in CLASS_TO_INDEX
            }
        else:
            self.detector = None
            self._index_thresholds = {}

    def is_available(self) -> bool:
        return self.detector is not None and len(self._index_thresholds) > 0

    def score(
        self,
        embedding: np.ndarray,
        predicted_class_index: int,
    ) -> dict[str, Any]:
        """Score a single embedding against its class reference.

        Returns dict with score, threshold, flagged flag.
        """
        if not self.is_available():
            return {
                "available": False,
                "flagged": False,
                "score": 0.0,
                "threshold": 0.0,
                "message": "Anomaly detector not available for this model version.",
            }

        embedding = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        scores = self.detector.score(embedding, np.array([predicted_class_index]))
        score = float(scores[0])
        threshold = float(self._index_thresholds.get(predicted_class_index, 0.0))
        flagged = bool(score > threshold)

        return {
            "available": True,
            "flagged": flagged,
            "score": score,
            "threshold": threshold,
        }

    def score_batch(
        self,
        embeddings: np.ndarray,
        predicted_class_indices: np.ndarray,
    ) -> dict[str, Any]:
        """Score a batch of embeddings.

        Returns per-sample scores and aggregate stats.
        """
        if not self.is_available():
            return {"available": False}

        scores = self.detector.score(embeddings, predicted_class_indices)
        thresholds = np.array([
            float(self._index_thresholds.get(int(idx), 0.0))
            for idx in predicted_class_indices
        ])
        flagged = scores > thresholds

        return {
            "available": True,
            "scores": scores.tolist(),
            "thresholds": thresholds.tolist(),
            "flagged": flagged.tolist(),
            "flag_rate": float(flagged.mean()),
            "sample_count": int(len(scores)),
        }