"""Calibrate anomaly detector for ConvNeXt-Tiny only (batched to avoid OOM)."""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import json

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.anomaly.detector import ClassConditionalKNN, calibrate_thresholds
from src.data.dataset import CLASS_NAMES
from src.registry.model_registry import (
    DEFAULT_REGISTRY_ROOT,
    load_model,
    model_version_dir,
)

DATA_ROOT = Path("D:/PROJECTS/HICCTS/data/CRC-VAL-HE-7K/CRC-VAL-HE-7K")
REGISTRY_ROOT = Path("D:/PROJECTS/HICCTS/experiments/models")
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_transform = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)


def _load_validation_images() -> tuple[np.ndarray, np.ndarray]:
    images: list[np.ndarray] = []
    labels: list[int] = []
    for class_index, class_name in enumerate(CLASS_NAMES):
        class_dir = DATA_ROOT / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Validation class directory not found: {class_dir}")
        for img_path in sorted(class_dir.glob("*.tif")):
            img = Image.open(img_path).convert("RGB")
            images.append(_transform(img).numpy())
            labels.append(class_index)
    if not images:
        raise ValueError("No validation images found.")
    return np.stack(images), np.asarray(labels, dtype=np.int64)


def _extract_cnn_features_batched(
    model: Any, images: np.ndarray, device: str, batch_size: int = 16
) -> np.ndarray:
    """Extract penultimate-layer features in batches to avoid OOM."""
    model.eval()
    model.to(device)
    features: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(images), batch_size):
            batch = torch.from_numpy(images[i : i + batch_size]).to(device)
            x = model.features(batch)
            if hasattr(model, "avgpool"):
                x = model.avgpool(x)
            feat = torch.flatten(x, 1)
            features.append(feat.cpu().numpy())
    return np.concatenate(features, axis=0).astype(np.float32)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    images, labels = _load_validation_images()
    print(f"Loaded {len(images)} validation images across {len(CLASS_NAMES)} classes.")

    model_name, model_version = "convnext-tiny", "v001"
    print(f"\n=== {model_name}/{model_version} ===")

    registry_root = Path(REGISTRY_ROOT)
    model = load_model(model_name, model_version, device=device, registry_root=registry_root)

    print("Extracting features ...")
    embeddings = _extract_cnn_features_batched(model, images, device, batch_size=16)
    print(f"  Feature shape: {embeddings.shape}")

    print("Fitting ClassConditionalKNN (k=10) ...")
    detector = ClassConditionalKNN(k=10).fit(embeddings, labels)

    print("Calibrating thresholds (percentile=95.0) ...")
    thresholds, _ = calibrate_thresholds(detector, embeddings, labels, 95.0)

    version_dir = model_version_dir(model_name, model_version, registry_root)
    artifact_dir = version_dir / "anomaly"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    detector.save(artifact_dir / "detector.npz")
    (artifact_dir / "thresholds.json").write_text(
        json.dumps({CLASS_NAMES[key]: value for key, value in thresholds.items()}, indent=2),
        encoding="utf-8",
    )

    # Compute clean flag rate (batch predictions)
    model.eval()
    model_preds_list: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(images), 16):
            batch_tensor = torch.from_numpy(images[i : i + 16]).to(device)
            logits = model(batch_tensor)
            model_preds_list.append(torch.argmax(logits, dim=1).cpu().numpy())
    model_preds = np.concatenate(model_preds_list)

    scores = detector.score(embeddings, model_preds)
    cutoff = np.asarray([thresholds[int(c)] for c in model_preds], dtype=np.float32)
    clean_flag_rate = float(np.mean(scores > cutoff))

    report = {
        "model_name": model_name,
        "model_version": model_version,
        "k": 10,
        "threshold_percentile": 95.0,
        "embedding_dim": int(embeddings.shape[1]),
        "sample_count": int(len(embeddings)),
        "clean_validation_flag_rate": clean_flag_rate,
        "thresholds": {CLASS_NAMES[key]: float(value) for key, value in thresholds.items()},
    }
    print(json.dumps(report, indent=2))
    print(f"\nArtifacts saved to: {artifact_dir}")


if __name__ == "__main__":
    main()
