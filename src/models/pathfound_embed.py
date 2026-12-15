import argparse
import csv
import os
from pathlib import Path

import numpy as np
from PIL import Image


EMBEDDING_SIZE = 384
IMAGE_SIZE = (224, 224)
SPLITS = ("train", "val", "test")


def read_split(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["path", "label"]:
            raise ValueError(f"{path} must have exactly path,label columns")
        rows = list(reader)
    paths = [row["path"] for row in rows]
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    if not paths or np.any((labels < 0) | (labels > 8)):
        raise ValueError(f"{path} is empty or contains an invalid class index")
    return paths, labels


def validate_archive(
    archive_path: Path,
    expected_paths: list[str],
    expected_labels: np.ndarray,
) -> np.ndarray:
    with np.load(archive_path, allow_pickle=False) as archive:
        required = {"embeddings", "labels", "paths"}
        if not required.issubset(archive.files):
            raise ValueError(f"{archive_path} is missing required arrays")
        embeddings = np.asarray(archive["embeddings"], dtype=np.float32)
        labels = np.asarray(archive["labels"], dtype=np.int64)
        paths = archive["paths"].astype(str).tolist()
    if embeddings.shape != (len(expected_paths), EMBEDDING_SIZE):
        raise ValueError(f"{archive_path} has invalid embedding shape {embeddings.shape}")
    if labels.shape != expected_labels.shape or not np.array_equal(labels, expected_labels):
        raise ValueError(f"{archive_path} labels do not match the split CSV")
    if paths != expected_paths:
        raise ValueError(f"{archive_path} path order does not match the split CSV")
    if not np.isfinite(embeddings).all():
        raise ValueError(f"{archive_path} contains non-finite embeddings")
    return embeddings


def load_model():
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError(
            "Set HF_TOKEN after accepting the Google Path Foundation terms on Hugging Face."
        )
    try:
        import tensorflow as tf
        from huggingface_hub import from_pretrained_keras
    except ImportError as exc:
        raise RuntimeError(
            "Install the separate embedding dependencies with requirements_embed.txt"
        ) from exc

    model = from_pretrained_keras("google/path-foundation")
    return tf, model.signatures["serving_default"]


def read_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.size != IMAGE_SIZE:
            raise ValueError(f"Expected a 224x224 patch, got {image.size}: {path}")
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def save_npz(path: Path, embeddings: np.ndarray, labels: np.ndarray, paths: list[str]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            embeddings=embeddings,
            labels=labels,
            paths=np.asarray(paths, dtype=str),
        )
    os.replace(temporary, path)


def infer_split(
    split_name: str,
    project_root: Path,
    output_dir: Path,
    infer,
    tf,
    batch_size: int,
) -> None:
    csv_path = project_root / "splits" / f"{split_name}.csv"
    paths, labels = read_split(csv_path)
    final_path = output_dir / f"{split_name}.npz"
    if final_path.exists():
        if split_name != "test":
            validate_archive(final_path, paths, labels)
        return

    chunks = []
    expected_chunks = (len(paths) + batch_size - 1) // batch_size
    for chunk_index in range(expected_chunks):
        start = chunk_index * batch_size
        end = min(start + batch_size, len(paths))
        part_path = output_dir / f"{split_name}.part-{chunk_index:06d}.npz"
        part_paths = paths[start:end]
        part_labels = labels[start:end]
        if part_path.exists():
            part = validate_archive(part_path, part_paths, part_labels)
        else:
            images = np.stack([
                read_image(Path(value) if Path(value).is_absolute() else project_root / value)
                for value in part_paths
            ])
            result = infer(tf.constant(images, dtype=tf.float32) / 255.0)
            part = np.asarray(result["output_0"], dtype=np.float32).reshape(len(images), -1)
            if part.shape != (len(images), EMBEDDING_SIZE):
                raise ValueError(f"Model returned unexpected shape {part.shape}")
            if not np.isfinite(part).all():
                raise ValueError(f"Model returned non-finite values in {split_name} batch {chunk_index}")
            save_npz(part_path, part, part_labels, part_paths)
        chunks.append(part)

    save_npz(final_path, np.concatenate(chunks), labels, paths)
    if split_name != "test":
        validate_archive(final_path, paths, labels)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    project_root = args.project_root.resolve()
    output_dir = project_root / "embeddings"
    output_dir.mkdir(parents=True, exist_ok=True)
    tf, infer = load_model()
    for split_name in SPLITS:
        infer_split(split_name, project_root, output_dir, infer, tf, args.batch_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
