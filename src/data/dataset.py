import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


CLASS_NAMES = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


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


def build_train_transform(size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            RandomRotate90(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_eval_transform(size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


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
        if not reader.fieldnames or "file_path" not in reader.fieldnames:
            raise ValueError(f"{csv_path} must contain a 'file_path' column")
        for row_number, row in enumerate(reader, start=2):
            file_path = row["file_path"].strip()
            if not file_path:
                raise ValueError(f"Empty file_path in {csv_path}, row {row_number}")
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
        path = (self.dataset_root / example.file_path).resolve()
        if not path.is_relative_to(self.dataset_root):
            raise ValueError(f"Image path escapes dataset root: {example.file_path}")
        return path

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        example = self.examples[index]
        path = self.image_path(example)
        with Image.open(path) as image:
            image = image.convert("RGB")
            value = self.transform(image)
        return value, example.label
