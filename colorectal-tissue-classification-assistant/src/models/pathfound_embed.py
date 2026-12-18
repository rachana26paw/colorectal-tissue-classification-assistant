import argparse
import csv
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.eval.perturb import PERTURBATIONS, apply_perturbation


MODEL_ID = "google/path-foundation"
EMBEDDING_SIZE = 384
IMAGE_SIZE = (224, 224)
CLASS_NAMES = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")

# CSV path column names accepted by the preprocessed-data pipeline (Phase 1).
# The Kaggle Phase 1 notebook writes `rel_path`; older local CSVs used `file_path`.
PATH_COLUMNS = ("rel_path", "file_path")


def read_split(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{path} has no header row")
        path_col = next((name for name in PATH_COLUMNS if name in reader.fieldnames), None)
        if path_col is None:
            raise ValueError(f"{path} must contain one of these path columns: {PATH_COLUMNS}")
        label_column = next((name for name in ("label", "class_index", "class") if name in reader.fieldnames), None)
        if label_column is None:
            raise ValueError(f"{path} must contain a label, class_index, or class column")
        rows = list(reader)
    paths = [row[path_col] for row in rows]
    labels = np.asarray([_label_to_index(row[label_column]) for row in rows], dtype=np.int64)
    if not paths:
        raise ValueError(f"{path} is empty")
    return paths, labels


def _label_to_index(value: str) -> int:
    if value in CLASS_NAMES:
        return CLASS_NAMES.index(value)
    try:
        label = int(value)
    except ValueError as exc:
        raise ValueError(f"Unknown class label: {value!r}") from exc
    if label not in range(len(CLASS_NAMES)):
        raise ValueError(f"Invalid class index: {label}")
    return label


def validate_archive(
    archive_path: Path,
    expected_paths: list[str],
    expected_labels: np.ndarray,
) -> np.ndarray:
    with np.load(archive_path, allow_pickle=False) as archive:
        required = {"emb", "labels", "file_paths"}
        if not required.issubset(archive.files):
            raise ValueError(f"{archive_path} is missing required arrays: {required - set(archive.files)}")
        embeddings = np.asarray(archive["emb"], dtype=np.float32)
        labels = np.asarray(archive["labels"], dtype=np.int64)
        paths = archive["file_paths"].astype(str).tolist()
    if embeddings.shape != (len(expected_paths), EMBEDDING_SIZE):
        raise ValueError(f"{archive_path} has invalid embedding shape {embeddings.shape}")
    if labels.shape != expected_labels.shape or not np.array_equal(labels, expected_labels):
        raise ValueError(f"{archive_path} labels do not match the split CSV")
    if paths != expected_paths:
        raise ValueError(f"{archive_path} path order does not match the split CSV")
    if not np.isfinite(embeddings).all():
        raise ValueError(f"{archive_path} contains non-finite embeddings")
    return embeddings


def load_model(token: str | None = None) -> tuple[Any, Any, Any]:
    token = token or os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("Set the HF_TOKEN secret after accepting the Hugging Face model terms.")
    try:
        import tensorflow as tf
        from huggingface_hub import snapshot_download, login
    except ImportError as exc:
        raise RuntimeError("Install tensorflow and huggingface-hub in the separate environment.") from exc

    login(token=token, add_to_git_credential=False)
    model_dir = snapshot_download(repo_id=MODEL_ID, token=token)
    loaded_model = tf.keras.layers.TFSMLayer(model_dir, call_endpoint="serving_default")
    return tf, loaded_model, loaded_model


def resolve_image_path(dataset_root: Path, file_path: str) -> Path:
    root = dataset_root.resolve()
    image_path = (root / file_path).resolve()
    if not image_path.is_relative_to(root):
        raise ValueError(f"CSV file_path escapes dataset root: {file_path}")
    if not image_path.is_file():
        raise FileNotFoundError(f"Image listed in split CSV is missing: {image_path}")
    return image_path


def read_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.size != IMAGE_SIZE:
            raise ValueError(f"Expected a 224x224 patch, got {image.size}: {path}")
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _model_embedding(result: Any, batch_size: int) -> np.ndarray:
    if isinstance(result, dict):
        if "output_0" not in result:
            raise ValueError(f"Unexpected Path Foundation output keys: {tuple(result)}")
        result = result["output_0"]
    if hasattr(result, "numpy"):
        result = result.numpy()
    values = np.asarray(result, dtype=np.float32).reshape(batch_size, -1)
    if values.shape != (batch_size, EMBEDDING_SIZE) or not np.isfinite(values).all():
        raise ValueError(f"Expected finite embeddings shaped (N, 384), got {values.shape}")
    return values


def _infer_batch(model: Any, tf: Any, images: np.ndarray) -> np.ndarray:
    inputs = tf.convert_to_tensor(images, dtype=tf.float32) / 255.0
    return _model_embedding(model(inputs), len(images))


def _atomic_save_npz(
    path: Path,
    emb: np.ndarray,
    labels: np.ndarray,
    file_paths: list[str],
) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            emb=np.asarray(emb, dtype=np.float32),
            labels=np.asarray(labels, dtype=np.int64),
            file_paths=np.asarray(file_paths, dtype=str),
        )
    os.replace(temporary, path)


def _embed_rows(
    *,
    name: str,
    dataset_root: Path,
    split_csv: Path,
    output_path: Path,
    infer: Any,
    tf: Any,
    batch_size: int,
    perturbation: str | None = None,
    seed: int = 42,
) -> dict[str, int | str]:
    paths, labels = read_split(split_csv)
    if output_path.exists():
        if name != "test":
            validate_archive(output_path, paths, labels)
        return {"name": name, "count": len(paths), "status": "already_present"}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    parts = []
    total_batches = (len(paths) + batch_size - 1) // batch_size
    for batch_index in range(total_batches):
        start = batch_index * batch_size
        end = min(start + batch_size, len(paths))
        batch_paths = paths[start:end]
        part_path = output_path.with_name(f"{output_path.stem}.part-{batch_index:06d}.npz")
        batch_labels = labels[start:end]
        if part_path.exists():
            batch_emb = validate_archive(part_path, batch_paths, batch_labels)
        else:
            images = []
            for offset, relative_path in enumerate(batch_paths):
                with Image.open(resolve_image_path(dataset_root, relative_path)) as source:
                    image = source.convert("RGB")
                    if perturbation:
                        image = apply_perturbation(image, perturbation, seed + start + offset)
                    images.append(np.asarray(image, dtype=np.uint8).copy())
            batch_emb = _infer_batch(infer, tf, np.stack(images))
            _atomic_save_npz(part_path, batch_emb, batch_labels, batch_paths)
        parts.append(batch_emb)
        print(f"{name}: batch {batch_index + 1}/{total_batches} checkpointed")

    embeddings = np.concatenate(parts, axis=0)
    _atomic_save_npz(output_path, embeddings, labels, paths)
    if name != "test":
        validate_archive(output_path, paths, labels)
    return {"name": name, "count": len(paths), "status": "created"}


def embed_all(
    dataset_root: str | Path,
    output_dir: str | Path,
    infer: Any,
    tf: Any,
    batch_size: int = 64,
    include_test: bool = True,
) -> list[dict[str, int | str]]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    dataset_root = Path(dataset_root).resolve()
    output_dir = Path(output_dir)
    splits = ("train", "val", "test") if include_test else ("train", "val")
    results = []
    for split in splits:
        results.append(
            _embed_rows(
                name=split,
                dataset_root=dataset_root,
                split_csv=dataset_root / "splits" / f"{split}.csv",
                output_path=output_dir / f"{split}.npz",
                infer=infer,
                tf=tf,
                batch_size=batch_size,
            )
        )
    return results


def embed_robust_validation(
    dataset_root: str | Path,
    output_dir: str | Path,
    infer: Any,
    tf: Any,
    batch_size: int = 64,
    seed: int = 42,
) -> list[dict[str, int | str]]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    dataset_root = Path(dataset_root).resolve()
    output_dir = Path(output_dir)
    results = []
    for perturbation in PERTURBATIONS:
        results.append(
            _embed_rows(
                name=f"val_robust_{perturbation}",
                dataset_root=dataset_root,
                split_csv=dataset_root / "splits" / "val_robust.csv",
                output_path=output_dir / f"val_robust_{perturbation}.npz",
                infer=infer,
                tf=tf,
                batch_size=batch_size,
                perturbation=perturbation,
                seed=seed,
            )
        )
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    dataset_root = args.dataset_root.resolve()
    output_dir = (args.output_dir or dataset_root / "embeddings").resolve()
    tf, _, infer = load_model()
    print(embed_all(dataset_root, output_dir, infer, tf, batch_size=args.batch_size))
    print(embed_robust_validation(dataset_root, output_dir, infer, tf, batch_size=args.batch_size))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
