import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


CLASS_NAMES = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# CSV path column names accepted by the preprocessed-data pipeline (Phase 1).
# The Kaggle Phase 1 notebook writes `rel_path`; older local CSVs used `file_path`.
PATH_COLUMNS = ("rel_path", "file_path", "path")


@dataclass(frozen=True)
class ImageExample:
    file_path: str
    label: int


class RandomRotate90:
    """Random right-angle rotation using the per-worker PyTorch RNG."""

    def __call__(self, image: Image.Image) -> Image.Image:
        turns = int(torch.randint(0, 4, size=()).item())
        if turns == 0:
            return image
        return image.transpose(
            (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)[turns - 1]
        )


def load_stats(stats_path: str | Path) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Load mean/std (0-1 RGB scale) from a Phase 1 `stats.json` file."""
    with Path(stats_path).open("r", encoding="utf-8") as handle:
        stats = json.load(handle)
    mean = tuple(float(v) for v in stats["mean"])
    std = tuple(float(v) for v in stats["std"])
    return mean, std


def build_train_transform(
    size: int = 224,
    mean: tuple[float, ...] = IMAGENET_MEAN,
    std: tuple[float, ...] = IMAGENET_STD,
) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            RandomRotate90(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def build_eval_transform(
    size: int = 224,
    mean: tuple[float, ...] = IMAGENET_MEAN,
    std: tuple[float, ...] = IMAGENET_STD,
) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def _path_column(fieldnames: list[str]) -> str:
    for name in PATH_COLUMNS:
        if name in fieldnames:
            return name
    raise ValueError(f"CSV must contain one of these path columns: {PATH_COLUMNS}")


def _label_value(row: dict[str, str], row_number: int) -> int:
    for column in ("label", "class_index", "class"):
        if column in row and row[column] != "":
            value = row[column]
            try:
                label = int(value)
            except ValueError:
                if value not in CLASS_TO_INDEX:
                    raise ValueError(f"Unknown class {value!r} in CSV row {row_number}")
                label = CLASS_TO_INDEX[value]
            if label not in range(len(CLASS_NAMES)):
                raise ValueError(f"Invalid class index {label} in CSV row {row_number}")
            return label
    raise ValueError("CSV must include one of these label columns: label, class_index, class")


def read_examples(csv_path: str | Path) -> list[ImageExample]:
    csv_path = Path(csv_path)
    examples = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{csv_path} has no header row")
        path_col = _path_column(reader.fieldnames)
        for row_number, row in enumerate(reader, start=2):
            file_path = row[path_col].strip()
            if not file_path:
                raise ValueError(f"Empty {path_col} in {csv_path}, row {row_number}")
            examples.append(ImageExample(file_path, _label_value(row, row_number)))
    if not examples:
        raise ValueError(f"Split CSV is empty: {csv_path}")
    return examples


class ColorectalHistologyDataset(Dataset):
    def __init__(
        self,
        csv: str | Path,
        dataset_root: str | Path,
        transform: Callable | None = None,
    ) -> None:
        self.csv_path = Path(csv)
        self.dataset_root = Path(dataset_root).resolve()
        self.examples = read_examples(self.csv_path)
        self.transform = transform or build_eval_transform()

    def __len__(self) -> int:
        return len(self.examples)

    def image_path(self, example: ImageExample) -> Path:
        candidate = Path(example.file_path)
        if candidate.is_absolute():
            path = candidate.resolve()
        else:
            path = (self.dataset_root / candidate).resolve()
            if not path.is_relative_to(self.dataset_root):
                raise ValueError(f"Image path escapes dataset root: {example.file_path}")
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        return path

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        example = self.examples[index]
        path = self.image_path(example)
        with Image.open(path) as image:
            image = image.convert("RGB")
            value = self.transform(image)
        return value, example.label


def make_loaders_from_preprocessed(
    root: str | Path,
    batch_size: int = 32,
    num_workers: int = 4,
    seed: int = 42,
) -> dict:
    """Build PyTorch DataLoaders from a Phase 1 preprocessed folder.

    The folder must contain `stats.json`, `class_map.json`, and `splits/`
    with `train.csv`, `val.csv` (and optionally `test.csv`), as written by
    the Kaggle Phase 1 notebook and its `crc_data.py` module.

    Returns a dict with keys: train, val, (test), class_names, mean, std.
    """
    from torch.utils.data import DataLoader

    root = Path(root).resolve()
    mean, std = load_stats(root / "stats.json")
    with open(root / "class_map.json", "r", encoding="utf-8") as handle:
        class_names = json.load(handle)["class_names"]

    split_dir = root / "splits"
    train_dataset = ColorectalHistologyDataset(
        split_dir / "train.csv", root,
        transform=build_train_transform(mean=mean, std=std),
    )
    val_dataset = ColorectalHistologyDataset(
        split_dir / "val.csv", root,
        transform=build_eval_transform(mean=mean, std=std),
    )

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    loaders = {"train": train_loader, "val": val_loader}
    test_csv = split_dir / "test.csv"
    if test_csv.is_file():
        test_dataset = ColorectalHistologyDataset(
            test_csv, root,
            transform=build_eval_transform(mean=mean, std=std),
        )
        loaders["test"] = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    return {
        "train": loaders["train"],
        "val": loaders["val"],
        "test": loaders.get("test"),
        "class_names": class_names,
        "mean": mean,
        "std": std,
    }
