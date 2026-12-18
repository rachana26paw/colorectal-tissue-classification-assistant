"""Calibrate anomaly detectors for CNN models (Custom CNN, ConvNeXt-Tiny).

Extracts penultimate-layer features from validation images, fits a
ClassConditionalKNN detector per model, calibrates thresholds, and saves
detector.npz + thresholds.json into each model's anomaly/ folder.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path so `src.*` imports work
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import json
from pathlib import Path
from typing import Any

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
    """Load all validation images and labels from the class-organized directory."""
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


def _extract_cnn_features(
    model: torch.nn.Module, images: np.ndarray, device: str, batch_size: int = 32
) -> np.ndarray:
    """Extract penultimate-layer features from a CNN model.

    For CustomCNN: output of AdaptiveAvgPool2d after final_conv (256-d).
    For ConvNeXt-Tiny: output of model.avgpool before classifier (768-d).
    """
    model.eval()
    model.to(device)
    features: list[np.ndarray] = []

    with torch.inference_mode():
        for i in range(0, len(images), batch_size):
            batch = torch.from_numpy(images[i : i + batch_size]).to(device)

            # CustomCNN: hook before classifier
            if hasattr(model, "features") and hasattr(model, "pool"):
                x = batch
                for block in model.features:
                    x = block(x)
                x = torch.relu(model.final_conv(x))
                x = model.pool(x)
                feat = torch.flatten(x, 1)
            # ConvNeXt-Tiny: hook before classifier
            elif hasattr(model, "features") and hasattr(model, "classifier"):
                x = model.features(batch)
                # ConvNeXt applies avgpool inside features? Let's check: torchvision ConvNeXt
                # has model.features then model.avgpool then model.classifier
                if hasattr(model, "avgpool"):
                    x = model.avgpool(x)
                feat = torch.flatten(x, 1)
            else:
                raise ValueError(f"Unknown CNN architecture: {type(model).__name__}")

            features.append(feat.cpu().numpy())

    return np.concatenate(features, axis=0).astype(np.float32)


def calibrate_cnn_model(
    model_name: str,
    model_version: str,
    images: np.ndarray,
    labels: np.ndarray,
    device: str = "cpu",
    registry_root: str | Path = DEFAULT_REGISTRY_ROOT,
    percentile: float = 95.0,
    k: int = 10,
) -> dict[str, Any]:
    """Fit and calibrate an anomaly detector for a single CNN model."""
    registry_root = Path(registry_root)
    model = load_model(model_name, model_version, device=device, registry_root=registry_root)

    print(f"Extracting features for {model_name}/{model_version} ...")
    embeddings = _extract_cnn_features(model, images, device)

    print(f"Fitting ClassConditionalKNN (k={k}) ...")
    detector = ClassConditionalKNN(k=k).fit(embeddings, labels)

    print(f"Calibrating thresholds (percentile={percentile}) ...")
    thresholds, _ = calibrate_thresholds(detector, embeddings, labels, percentile)

    # Save artifacts
    version_dir = model_version_dir(model_name, model_version, registry_root)
    artifact_dir = version_dir / "anomaly"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    detector.save(artifact_dir / "detector.npz")
    (artifact_dir / "thresholds.json").write_text(
        json.dumps({CLASS_NAMES[key]: value for key, value in thresholds.items()}, indent=2),
        encoding="utf-8",
    )

    # Compute clean flag rate (batch model predictions to avoid OOM)
    model.eval()
    model_preds_list: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(images), 32):
            batch_tensor = torch.from_numpy(images[i : i + 32]).to(device)
            logits = model(batch_tensor)
            model_preds_list.append(torch.argmax(logits, dim=1).cpu().numpy())
    model_preds = np.concatenate(model_preds_list)

    scores = detector.score(embeddings, model_preds)
    cutoff = np.asarray([thresholds[int(c)] for c in model_preds], dtype=np.float32)
    clean_flag_rate = float(np.mean(scores > cutoff))

    report = {
        "model_name": model_name,
        "model_version": model_version,
        "k": k,
        "threshold_percentile": percentile,
        "embedding_dim": int(embeddings.shape[1]),
        "sample_count": int(len(embeddings)),
        "clean_validation_flag_rate": clean_flag_rate,
        "thresholds": {CLASS_NAMES[key]: float(value) for key, value in thresholds.items()},
    }

    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    images, labels = _load_validation_images()
    print(f"Loaded {len(images)} validation images across {len(CLASS_NAMES)} classes.")

    for model_name, model_version in [("custom-cnn", "v001"), ("convnext-tiny", "v001")]:
        print(f"\n=== {model_name}/{model_version} ===")
        calibrate_cnn_model(
            model_name=model_name,
            model_version=model_version,
            images=images,
            labels=labels,
            device=device,
            registry_root=REGISTRY_ROOT,
        )


if __name__ == "__main__":
    main()
