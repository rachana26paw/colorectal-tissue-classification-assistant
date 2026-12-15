import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.dataset import (
    CLASS_NAMES,
    ColorectalHistologyDataset,
    RandomRotate90,
    build_eval_transform,
    build_train_transform,
)


def _write_split(path: Path, image_path: Path, label: str = "TUM") -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file_path", "label"])
        writer.writerow([image_path.relative_to(path.parent.parent).as_posix(), label])


def test_fixed_class_order_and_string_label(tmp_path: Path):
    root = tmp_path / "data"
    image_path = root / "images" / "train" / "TUM" / "sample.png"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (224, 224), color=(100, 120, 140)).save(image_path)
    split_path = root / "splits" / "train.csv"
    split_path.parent.mkdir()
    _write_split(split_path, image_path)

    dataset = ColorectalHistologyDataset(split_path, root, build_eval_transform())
    image, label = dataset[0]

    assert CLASS_NAMES == ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")
    assert tuple(image.shape) == (3, 224, 224)
    assert label == 8


def test_train_transform_is_worker_safe_and_returns_normalized_tensors(tmp_path: Path):
    root = tmp_path / "data"
    image_path = root / "images" / "train" / "ADI" / "sample.png"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (224, 224), color=(120, 90, 150)).save(image_path)
    split_path = root / "splits" / "train.csv"
    split_path.parent.mkdir()
    _write_split(split_path, image_path, "ADI")

    dataset = ColorectalHistologyDataset(split_path, root, build_train_transform())
    generator = torch.Generator().manual_seed(42)
    loader = DataLoader(dataset, batch_size=1, num_workers=0, generator=generator)
    images, labels = next(iter(loader))

    assert tuple(images.shape) == (1, 3, 224, 224)
    assert labels.tolist() == [0]
    assert torch.isfinite(images).all()


def test_random_rotate_90_only_uses_right_angle_rotations(monkeypatch):
    image = Image.new("RGB", (32, 24), color=(10, 20, 30))
    for turns, expected in ((0, (32, 24)), (1, (24, 32)), (2, (32, 24)), (3, (24, 32))):
        monkeypatch.setattr(torch, "randint", lambda *args, _turns=turns, **kwargs: torch.tensor(_turns))
        assert RandomRotate90()(image).size == expected


def test_dataset_rejects_path_escape(tmp_path: Path):
    root = tmp_path / "data"
    split_path = root / "splits" / "train.csv"
    split_path.parent.mkdir(parents=True)
    with split_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file_path", "label"])
        writer.writerow(["../outside.png", 0])
    dataset = ColorectalHistologyDataset(split_path, root)
    try:
        dataset.image_path(dataset.examples[0])
    except ValueError as exc:
        assert "escapes dataset root" in str(exc)
    else:
        raise AssertionError("Path traversal should be rejected")
