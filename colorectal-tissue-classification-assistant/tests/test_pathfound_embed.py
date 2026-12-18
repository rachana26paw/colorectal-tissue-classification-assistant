import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.models.pathfound_embed import (
    _model_embedding,
    read_split,
    resolve_image_path,
    validate_archive,
)


def test_read_split_preserves_relative_paths_and_class_order(tmp_path: Path):
    csv_path = tmp_path / "train.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file_path", "label"])
        writer.writerows([["images/train/ADI/a.png", "ADI"], ["images/train/TUM/b.png", "8"]])

    paths, labels = read_split(csv_path)

    assert paths == ["images/train/ADI/a.png", "images/train/TUM/b.png"]
    assert labels.tolist() == [0, 8]


def test_validate_archive_requires_canonical_keys_and_csv_order(tmp_path: Path):
    archive_path = tmp_path / "train.npz"
    paths = ["images/train/ADI/a.png", "images/train/TUM/b.png"]
    labels = np.asarray([0, 8], dtype=np.int64)
    emb = np.zeros((2, 384), dtype=np.float32)
    np.savez_compressed(archive_path, emb=emb, labels=labels, file_paths=np.asarray(paths))

    assert validate_archive(archive_path, paths, labels).shape == (2, 384)

    np.savez_compressed(archive_path, emb=emb, labels=labels, file_paths=np.asarray(paths[::-1]))
    with pytest.raises(ValueError, match="path order"):
        validate_archive(archive_path, paths, labels)


def test_validate_archive_rejects_bad_shape_and_non_finite_values(tmp_path: Path):
    archive_path = tmp_path / "bad.npz"
    np.savez_compressed(
        archive_path,
        emb=np.zeros((1, 383), dtype=np.float32),
        labels=np.asarray([0]),
        file_paths=np.asarray(["images/train/ADI/a.png"]),
    )
    with pytest.raises(ValueError, match="embedding shape"):
        validate_archive(archive_path, ["images/train/ADI/a.png"], np.asarray([0]))

    emb = np.zeros((1, 384), dtype=np.float32)
    emb[0, 2] = np.nan
    np.savez_compressed(
        archive_path,
        emb=emb,
        labels=np.asarray([0]),
        file_paths=np.asarray(["images/train/ADI/a.png"]),
    )
    with pytest.raises(ValueError, match="non-finite"):
        validate_archive(archive_path, ["images/train/ADI/a.png"], np.asarray([0]))


def test_model_output_shape_is_checked():
    class Tensor:
        def numpy(self):
            return np.zeros((2, 384), dtype=np.float32)

    assert _model_embedding({"output_0": Tensor()}, 2).shape == (2, 384)
    with pytest.raises(ValueError, match="384"):
        _model_embedding({"output_0": np.zeros((2, 383))}, 2)


def test_resolve_image_path_rejects_root_escape(tmp_path: Path):
    root = tmp_path / "data"
    root.mkdir()
    with pytest.raises(ValueError, match="escapes dataset root"):
        resolve_image_path(root, "../outside.png")


def test_read_image_requires_224_square_image(tmp_path: Path):
    path = tmp_path / "sample.png"
    Image.new("RGB", (32, 32)).save(path)
    from src.models.pathfound_embed import read_image

    with pytest.raises(ValueError, match="224x224"):
        read_image(path)
