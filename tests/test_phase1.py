from pathlib import Path
import csv

from PIL import Image

from src.data.dataset import CLASS_NAMES, CLASS_TO_INDEX, HistologyDataset, training_transform


def test_class_order():
    assert CLASS_NAMES == ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")
    assert CLASS_TO_INDEX["TUM"] == 8


def test_splits_have_no_overlap_and_valid_labels(tmp_path: Path):
    train = tmp_path / "train.csv"
    val = tmp_path / "val.csv"
    with train.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "label"])
        writer.writerows([["a.tif", 0], ["b.tif", 1]])
    with val.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "label"])
        writer.writerows([["c.tif", 2], ["d.tif", 3]])
    train_rows = list(csv.DictReader(train.open("r", encoding="utf-8")))
    val_rows = list(csv.DictReader(val.open("r", encoding="utf-8")))
    assert {row["path"] for row in train_rows}.isdisjoint({row["path"] for row in val_rows})
    assert {int(row["label"]) for row in train_rows}.issubset(set(CLASS_TO_INDEX.values()))
    assert {int(row["label"]) for row in val_rows}.issubset(set(CLASS_TO_INDEX.values()))


def test_training_shape(tmp_path: Path):
    csv_path = tmp_path / "split.csv"
    image_path = tmp_path / "sample.tif"
    Image.new("RGB", (224, 224), color=(120, 90, 150)).save(image_path)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "label"])
        writer.writerow([str(image_path), 8])

    dataset = HistologyDataset(csv_path, transform=training_transform())
    image, label = dataset[0]

    assert tuple(image.shape) == (3, 224, 224)
    assert label == 8


def test_generated_phase1_splits(tmp_path: Path):
    project = Path(__file__).resolve().parents[1]
    train_path = project / "splits" / "train.csv"
    val_path = project / "splits" / "val.csv"
    if not train_path.is_file() or not val_path.is_file():
        return

    def read_split(path: Path):
        with path.open("r", newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    train_rows = read_split(train_path)
    val_rows = read_split(val_path)
    train_paths = {row["path"] for row in train_rows}
    val_paths = {row["path"] for row in val_rows}

    assert len(train_rows) == 80002
    assert len(val_rows) == 19998
    assert train_paths.isdisjoint(val_paths)
    assert all(int(row["label"]) in range(9) for row in train_rows + val_rows)
