import numpy as np
import pytest

from src.models.pathfound_embed import validate_archive


def test_validate_archive_preserves_csv_order(tmp_path):
    archive_path = tmp_path / "train.npz"
    paths = ["data/first.tif", "data/second.tif"]
    labels = np.asarray([2, 8], dtype=np.int64)
    embeddings = np.zeros((2, 384), dtype=np.float32)
    np.savez_compressed(
        archive_path,
        embeddings=embeddings,
        labels=labels,
        paths=np.asarray(paths),
    )

    result = validate_archive(archive_path, paths, labels)

    assert result.shape == (2, 384)


def test_validate_archive_rejects_reordered_paths(tmp_path):
    archive_path = tmp_path / "train.npz"
    np.savez_compressed(
        archive_path,
        embeddings=np.zeros((2, 384), dtype=np.float32),
        labels=np.asarray([2, 8]),
        paths=np.asarray(["data/second.tif", "data/first.tif"]),
    )

    with pytest.raises(ValueError, match="path order"):
        validate_archive(
            archive_path,
            ["data/first.tif", "data/second.tif"],
            np.asarray([2, 8]),
        )


def test_validate_archive_rejects_non_finite_values(tmp_path):
    archive_path = tmp_path / "train.npz"
    embeddings = np.zeros((1, 384), dtype=np.float32)
    embeddings[0, 0] = np.nan
    np.savez_compressed(
        archive_path,
        embeddings=embeddings,
        labels=np.asarray([0]),
        paths=np.asarray(["data/sample.tif"]),
    )

    with pytest.raises(ValueError, match="non-finite"):
        validate_archive(archive_path, ["data/sample.tif"], np.asarray([0]))


def test_validate_archive_rejects_wrong_embedding_shape(tmp_path):
    archive_path = tmp_path / "train.npz"
    np.savez_compressed(
        archive_path,
        embeddings=np.zeros((1, 383), dtype=np.float32),
        labels=np.asarray([0]),
        paths=np.asarray(["data/sample.tif"]),
    )

    with pytest.raises(ValueError, match="embedding shape"):
        validate_archive(archive_path, ["data/sample.tif"], np.asarray([0]))
