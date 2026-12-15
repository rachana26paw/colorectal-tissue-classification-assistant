from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.data.dataset import CLASS_NAMES
from src.eval.metrics import classification_metrics
from src.models.pathfound_embed import read_split


DEFAULT_C_VALUES = (0.01, 0.1, 1.0, 10.0, 100.0)


def load_embedding_archive(
    embeddings_dir: str | Path,
    split_name: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if split_name not in {"train", "val"}:
        raise ValueError("Probe training and tuning can load only train.npz and val.npz")
    archive_path = Path(embeddings_dir) / f"{split_name}.npz"
    with np.load(archive_path, allow_pickle=False) as archive:
        required = {"emb", "labels", "file_paths"}
        if not required.issubset(archive.files):
            raise ValueError(f"{archive_path} is missing required arrays")
        emb = np.asarray(archive["emb"], dtype=np.float32)
        labels = np.asarray(archive["labels"], dtype=np.int64)
        file_paths = archive["file_paths"].astype(str).tolist()
    if emb.ndim != 2 or emb.shape[1] != 384 or labels.shape != (len(emb),):
        raise ValueError(f"Invalid embedding or label shape in {archive_path}")
    if len(file_paths) != len(emb) or not np.isfinite(emb).all():
        raise ValueError(f"Invalid paths or non-finite embeddings in {archive_path}")
    if np.any((labels < 0) | (labels >= len(CLASS_NAMES))):
        raise ValueError(f"Invalid class indices in {archive_path}")
    return emb, labels, file_paths


def fit_logistic_regression(
    emb_train: np.ndarray,
    labels_train: np.ndarray,
    c_value: float,
    seed: int = 42,
) -> LogisticRegression:
    if c_value <= 0:
        raise ValueError("C must be positive")
    model = LogisticRegression(
        C=float(c_value),
        max_iter=1000,
        solver="lbfgs",
        random_state=seed,
    )
    model.fit(emb_train, labels_train)
    if set(model.classes_.tolist()) != set(range(len(CLASS_NAMES))):
        raise ValueError("Training embeddings must contain all nine fixed classes")
    return model


def tune_linear_probe(
    emb_train: np.ndarray,
    labels_train: np.ndarray,
    emb_val: np.ndarray,
    labels_val: np.ndarray,
    c_values: tuple[float, ...] = DEFAULT_C_VALUES,
    seed: int = 42,
) -> tuple[LogisticRegression, float, dict[str, Any], list[dict[str, Any]]]:
    if not c_values or any(value <= 0 for value in c_values):
        raise ValueError("c_values must contain positive values")
    results = []
    best_model = None
    best_c = None
    best_metrics = None
    for c_value in c_values:
        model = fit_logistic_regression(emb_train, labels_train, c_value, seed)
        predictions = model.predict(emb_val)
        metrics = classification_metrics(labels_val, predictions)
        results.append({"C": float(c_value), "macro_f1": metrics["macro_f1"]})
        if best_metrics is None or metrics["macro_f1"] > best_metrics["macro_f1"]:
            best_model, best_c, best_metrics = model, float(c_value), metrics
    assert best_model is not None and best_c is not None and best_metrics is not None
    best_metrics["per_class_recall"] = {
        name: values["recall"] for name, values in best_metrics["per_class"].items()
    }
    return best_model, best_c, best_metrics, results


def verify_split_alignment(
    dataset_root: str | Path,
    split_name: str,
    labels: np.ndarray,
    file_paths: list[str],
) -> None:
    if split_name not in {"train", "val"}:
        raise ValueError("Only train and validation CSVs may be used for probe alignment")
    expected_paths, expected_labels = read_split(Path(dataset_root) / "splits" / f"{split_name}.csv")
    if expected_paths != file_paths or not np.array_equal(expected_labels, labels):
        raise ValueError(f"{split_name} embeddings do not match the canonical CSV order")
