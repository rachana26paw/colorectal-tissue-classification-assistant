import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.anomaly.detector import ClassConditionalKNN, calibrate_thresholds
from src.anomaly.calibrate import calibrate
from src.data.dataset import CLASS_NAMES
from src.data.subsets import create_subsets, stratified_sample
from src.eval.metrics import classification_metrics, expected_calibration_error
from src.eval.perturb import PERTURBATIONS, apply_perturbation, gaussian_noise
from src.models.pathfound_classifier import load_embedding_archive, tune_linear_probe, verify_split_alignment
from src.registry.model_registry import save_model_version
from sklearn.dummy import DummyClassifier


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _embedding_rows(count_per_class: int = 2):
    labels = np.repeat(np.arange(9), count_per_class)
    emb = np.zeros((len(labels), 384), dtype=np.float32)
    for index, label in enumerate(labels):
        emb[index, label] = 1.0
    return emb, labels


def test_subsets_are_fixed_stratified_and_have_requested_sizes(tmp_path: Path):
    fields = ["file_path", "label"]
    train_rows = [
        {"file_path": f"images/train/{label}/{index}.png", "label": str(label)}
        for label in CLASS_NAMES
        for index in range(20)
    ]
    val_rows = [
        {"file_path": f"images/val/{label}/{index}.png", "label": str(label)}
        for label in CLASS_NAMES
        for index in range(700)
    ]
    train_csv = tmp_path / "splits" / "train.csv"
    val_csv = tmp_path / "splits" / "val.csv"
    _write_csv(train_csv, fields, train_rows)
    _write_csv(val_csv, fields, val_rows)

    first = create_subsets(train_csv, val_csv, tmp_path / "out", seed=42)
    first_contents = (tmp_path / "out" / "val_epoch.csv").read_bytes()
    second = create_subsets(train_csv, val_csv, tmp_path / "out", seed=42)

    assert first == {"debug_train.csv": 18, "val_epoch.csv": 5000, "val_robust.csv": 2000}
    assert second == first
    assert (tmp_path / "out" / "val_epoch.csv").read_bytes() == first_contents
    robust_rows = list(csv.DictReader((tmp_path / "out" / "val_robust.csv").open(encoding="utf-8")))
    assert {row["label"] for row in robust_rows} == set(str(index) for index in range(9))


def test_stratified_sample_rejects_too_small_samples():
    rows = [{"file_path": f"{label}.png", "label": str(label)} for label in range(9)]
    with pytest.raises(ValueError, match="at least one"):
        stratified_sample(rows, "label", 8)


def test_perturbations_are_deterministic_and_do_not_mutate_input():
    image = Image.new("RGB", (24, 24), color=(100, 120, 140))
    original = np.asarray(image).copy()
    first = gaussian_noise(image, seed=7)
    second = gaussian_noise(image, seed=7)

    assert np.array_equal(np.asarray(first), np.asarray(second))
    assert np.array_equal(np.asarray(image), original)
    assert set(PERTURBATIONS) == {
        "gaussian_blur",
        "brightness_1_3",
        "brightness_0_7",
        "color_shift",
        "gaussian_noise",
    }
    assert apply_perturbation(image, "color_shift").size == image.size


def test_classification_metrics_and_calibration():
    labels = np.asarray([0, 1, 1, 2])
    predictions = np.asarray([0, 0, 1, 2])
    result = classification_metrics(labels, predictions)
    assert result["accuracy"] == 0.75
    assert result["per_class"]["BACK"]["recall"] == 0.5
    assert result["confusion_matrix"][1][0] == 1

    probabilities = np.zeros((4, 9), dtype=np.float64)
    probabilities[np.arange(4), predictions] = 1.0
    ece, bins = expected_calibration_error(labels, probabilities, bins=5)
    assert ece == pytest.approx(0.25)
    assert sum(item["count"] for item in bins) == 4


def test_knn_detector_fit_score_threshold_and_roundtrip(tmp_path: Path):
    embeddings, labels = _embedding_rows()
    detector = ClassConditionalKNN(k=10).fit(embeddings, labels)
    scores = detector.score(embeddings, labels)
    thresholds, per_class = calibrate_thresholds(detector, embeddings, labels, percentile=95)

    assert np.all(scores == 0.0)
    assert set(thresholds) == set(range(9))
    assert all(len(values) == 2 for values in per_class.values())
    saved = tmp_path / "anomaly_detector.npz"
    detector.save(saved)
    restored = ClassConditionalKNN.load(saved)
    np.testing.assert_array_equal(restored.score(embeddings, labels), scores)


def test_probe_tuning_uses_only_train_and_validation_archives(tmp_path: Path):
    emb, labels = _embedding_rows(count_per_class=3)
    paths = [f"images/train/{label}/{index}.png" for index, label in enumerate(labels)]
    np.savez_compressed(tmp_path / "train.npz", emb=emb, labels=labels, file_paths=np.asarray(paths))
    np.savez_compressed(tmp_path / "val.npz", emb=emb, labels=labels, file_paths=np.asarray(paths))

    x_train, y_train, _ = load_embedding_archive(tmp_path, "train")
    x_val, y_val, _ = load_embedding_archive(tmp_path, "val")
    model, selected_c, metrics, tuning = tune_linear_probe(
        x_train, y_train, x_val, y_val, c_values=(0.1, 1.0), seed=42
    )

    assert selected_c in (0.1, 1.0)
    assert len(tuning) == 2
    assert metrics["macro_f1"] > 0.0
    assert model.predict(x_val).shape == y_val.shape
    dataset_root = tmp_path / "dataset"
    split_dir = dataset_root / "splits"
    paths = [f"images/train/{label}/{index}.png" for index, label in enumerate(y_train)]
    _write_csv(
        split_dir / "train.csv",
        ["file_path", "label"],
        [{"file_path": path, "label": str(label)} for path, label in zip(paths, y_train)],
    )
    verify_split_alignment(dataset_root, "train", y_train, paths)
    with pytest.raises(ValueError, match="Only train and validation"):
        verify_split_alignment(dataset_root, "test", y_train, paths)
    with pytest.raises(ValueError, match="only train.npz and val.npz"):
        load_embedding_archive(tmp_path, "test")


def test_embedding_loader_requires_canonical_arrays(tmp_path: Path):
    emb, labels = _embedding_rows(count_per_class=1)
    path = tmp_path / "train.npz"
    np.savez_compressed(path, emb=emb, labels=labels, file_paths=np.asarray(["x"] * len(labels)))
    loaded, loaded_labels, _ = load_embedding_archive(tmp_path, "train")
    assert loaded.shape == (9, 384)
    np.testing.assert_array_equal(loaded_labels, labels)


def test_anomaly_calibration_uses_validation_only_and_saves_registry_artifacts(tmp_path: Path):
    train_emb, train_labels = _embedding_rows(count_per_class=3)
    val_emb, val_labels = _embedding_rows(count_per_class=2)
    paths = np.asarray([f"images/val/{label}/{i}.png" for i, label in enumerate(val_labels)])
    embeddings_dir = tmp_path / "embeddings"
    embeddings_dir.mkdir()
    np.savez_compressed(
        embeddings_dir / "train.npz",
        emb=train_emb,
        labels=train_labels,
        file_paths=np.asarray([f"images/train/{label}/{i}.png" for i, label in enumerate(train_labels)]),
    )
    np.savez_compressed(embeddings_dir / "val.npz", emb=val_emb, labels=val_labels, file_paths=paths)
    robust_emb = val_emb[::2]
    robust_labels = val_labels[::2]
    robust_paths = paths[::2]
    for perturbation in PERTURBATIONS:
        np.savez_compressed(
            embeddings_dir / f"val_robust_{perturbation}.npz",
            emb=robust_emb,
            labels=robust_labels,
            file_paths=robust_paths,
        )

    registry = tmp_path / "models"
    clf = DummyClassifier(strategy="most_frequent").fit([[0.0], [1.0]], [0, 1])
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    for name in ("train", "val"):
        _write_csv(split_dir / f"{name}.csv", ["file_path", "label"], [{"file_path": "x.png", "label": "0"}])
    save_model_version(
        name="probe",
        version="v001",
        model=clf,
        model_type="embedding_classifier",
        metadata={},
        metrics_val={},
        class_names=CLASS_NAMES,
        preprocess={},
        split_csvs={"train": split_dir / "train.csv", "val": split_dir / "val.csv"},
        registry_root=registry,
    )
    (split_dir / "test.csv").write_text("deliberately invalid and not to be read", encoding="utf-8")

    report = calibrate(
        embeddings_dir=embeddings_dir,
        model_name="probe",
        model_version="v001",
        registry_root=registry,
        output_root=tmp_path / "phase2",
    )

    assert set(report["thresholds"]) == set(CLASS_NAMES)
    assert set(report["robust_validation"]) == set(PERTURBATIONS)
    assert all("detection_rate" in item for item in report["robust_validation"].values())
    assert (registry / "probe" / "v001" / "anomaly" / "detector.npz").is_file()
    assert (tmp_path / "phase2" / "anomaly_report.md").is_file()
