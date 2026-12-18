import ast
from pathlib import Path

import pytest
import torch

from src.models.custom_cnn import CustomCNN
from src.models.convnext_tiny import build_convnext_tiny
from src.registry.model_registry import load_model, save_model_version


def test_cnn_forward_shapes_on_cpu():
    images = torch.zeros((2, 3, 224, 224))
    custom = CustomCNN()
    output = custom(images)
    assert output.shape == (2, 9)

    convnext = build_convnext_tiny(num_classes=9, pretrained=False)
    convnext.eval()
    with torch.inference_mode():
        output = convnext(images)
    assert output.shape == (2, 9)
    assert convnext.features[-1] is not None


def test_custom_cnn_registry_roundtrip(tmp_path: Path):
    import csv

    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    train_csv = split_dir / "train.csv"
    val_csv = split_dir / "val.csv"
    for path in (train_csv, val_csv):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["file_path", "label"])
            writer.writerow(["images/ADI/a.png", 0])

    model = CustomCNN()
    registry = tmp_path / "models"
    save_model_version(
        name="custom-cnn",
        version="v001",
        model=model,
        model_type="cnn",
        metadata={
            "model_module": "src.models.custom_cnn",
            "model_class": "CustomCNN",
            "model_config": {"num_classes": 9},
        },
        metrics_val={"macro_f1": 0.5},
        class_names=("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"),
        preprocess={"resize": 224},
        split_csvs={"train": train_csv, "val": val_csv},
        registry_root=registry,
    )
    restored = load_model("custom-cnn", "v001", "cpu", registry)
    assert not restored.training
    assert restored(torch.zeros((1, 3, 224, 224))).shape == (1, 9)


def test_training_module_does_not_reference_test_split():
    source = (Path(__file__).resolve().parents[1] / "src" / "train" / "train.py").read_text(
        encoding="utf-8"
    )
    assert "test.csv" not in source
    ast.parse(source)


def test_final_evaluation_requires_confirmation_and_force(tmp_path: Path):
    from src.eval.eval_test import _guard_final_confirmation

    metrics = tmp_path / "metrics_test.json"
    with pytest.raises(PermissionError, match="confirm-final"):
        _guard_final_confirmation(False, metrics, False)
    _guard_final_confirmation(True, metrics, False)
    metrics.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="--force"):
        _guard_final_confirmation(True, metrics, False)
    _guard_final_confirmation(True, metrics, True)
