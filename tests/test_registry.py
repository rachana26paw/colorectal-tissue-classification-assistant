import csv
from pathlib import Path

import pytest
import torch
from sklearn.dummy import DummyClassifier

from src.data.dataset import CLASS_NAMES
from src.registry.model_registry import (
    list_models,
    load_model,
    next_version,
    save_model_version,
)


def _split(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file_path", "label"])
        writer.writerow(["images/train/ADI/a.png", 0])
    return path


def test_embedding_classifier_registry_roundtrip_and_immutable_version(tmp_path: Path):
    model = DummyClassifier(strategy="most_frequent").fit([[0.0], [1.0]], [0, 1])
    train_csv = _split(tmp_path / "splits" / "train.csv")
    val_csv = _split(tmp_path / "splits" / "val.csv")
    registry = tmp_path / "experiments" / "models"

    saved = save_model_version(
        name="probe",
        version="v001",
        model=model,
        model_type="embedding_classifier",
        metadata={"seed": 42, "hyperparameters": {"C": 1.0}, "training_time_seconds": 0.1},
        metrics_val={"macro_f1": 0.5},
        class_names=CLASS_NAMES,
        preprocess={"input_range": [0.0, 1.0]},
        split_csvs={"train": train_csv, "val": val_csv},
        registry_root=registry,
    )

    restored = load_model("probe", "v001", registry_root=registry)
    assert restored.predict([[0.5]]).tolist() == [0]
    assert list_models(registry)[0]["model_type"] == "embedding_classifier"
    assert next_version("probe", registry) == "v002"
    with pytest.raises(FileExistsError, match="will not be overwritten"):
        save_model_version(
            name="probe",
            version="v001",
            model=model,
            model_type="embedding_classifier",
            metadata={},
            metrics_val={},
            class_names=CLASS_NAMES,
            preprocess={},
            split_csvs={"train": train_csv, "val": val_csv},
            registry_root=registry,
        )
    assert (saved / "metadata.json").is_file()
    assert not (saved / "metrics_test.json").exists()


def test_cnn_registry_roundtrip_on_cpu(tmp_path: Path):
    model = torch.nn.Linear(3, 2)
    train_csv = _split(tmp_path / "splits" / "train.csv")
    val_csv = _split(tmp_path / "splits" / "val.csv")
    registry = tmp_path / "models"
    save_model_version(
        name="tiny-cnn",
        version="v001",
        model=model,
        model_type="cnn",
        metadata={
            "model_module": "torch.nn",
            "model_class": "Linear",
            "model_config": {"in_features": 3, "out_features": 2},
        },
        metrics_val={},
        class_names=CLASS_NAMES,
        preprocess={},
        split_csvs={"train": train_csv, "val": val_csv},
        registry_root=registry,
    )
    restored = load_model("tiny-cnn", "v001", "cpu", registry)
    assert isinstance(restored, torch.nn.Linear)
    assert not restored.training


def test_registry_rejects_test_split_hashes(tmp_path: Path):
    model = DummyClassifier().fit([[0.0], [1.0]], [0, 1])
    test_csv = _split(tmp_path / "splits" / "test.csv")
    with pytest.raises(ValueError, match="Test split hashes"):
        save_model_version(
            name="probe",
            version="v001",
            model=model,
            model_type="embedding_classifier",
            metadata={},
            metrics_val={},
            class_names=CLASS_NAMES,
            preprocess={},
            split_csvs={"test": test_csv},
            registry_root=tmp_path / "models",
        )
