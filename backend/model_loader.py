"""Unified model loader for all three ColoVision model types.

Handles:
  - Path Foundation + Logistic Regression (embedding_classifier)
    * Loads TFSMLayer for 384-dim embeddings
    * Loads joblib logistic regression classifier
  - Custom CNN (cnn) and ConvNeXt-Tiny (cnn)
    * Builds architecture from metadata
    * Loads PyTorch state_dict weights
"""

import importlib
import json
import joblib
import numpy as np
import tensorflow as tf
import torch
from pathlib import Path
from typing import Any

from src.data.dataset import CLASS_NAMES, build_eval_transform, load_stats
from src.models.convnext_tiny import build_convnext_tiny
from src.models.custom_cnn import CustomCNN


class ColoVisionModel:
    """Wrapper around a registered model with preprocessing and inference."""

    def __init__(self, name: str, version: str, registry_root: Path | str = "experiments/models"):
        self.name = name
        self.version = version
        self.registry_root = Path(registry_root).resolve()
        self.version_dir = self.registry_root / name / version
        self.metadata_path = self.version_dir / "metadata.json"
        self.weights_path: Path | None = None
        self.model_type: str = ""
        self.metadata: dict[str, Any] = {}
        self.class_names: list[str] = list(CLASS_NAMES)
        self.preprocess: dict[str, Any] = {}
        self.model: Any = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._load()

    def _load(self) -> None:
        if not self.metadata_path.is_file():
            raise FileNotFoundError(f"Model metadata not found: {self.metadata_path}")
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.model_type = self.metadata.get("model_type", "")
        self.class_names = self.metadata.get("class_names", list(CLASS_NAMES))
        self.preprocess = self.metadata.get("preprocess", {})

        weights_filename = self.metadata.get("weights_file", "")
        self.weights_path = self.version_dir / weights_filename
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"Weights file not found: {self.weights_path}")

        if self.model_type == "embedding_classifier":
            self._load_embedding_classifier()
        elif self.model_type == "cnn":
            self._load_cnn()
        else:
            raise ValueError(f"Unsupported model_type: {self.model_type}")

    def _load_embedding_classifier(self) -> None:
        """Load Path Foundation TFSMLayer + logistic regression classifier."""
        import tensorflow as tf

        # Load Path Foundation embedding model (TFSMLayer for Keras 3 / TF SavedModel)
        embedding_dir = self.version_dir / "embedding_model"
        if embedding_dir.is_dir():
            self.embed_model = tf.keras.layers.TFSMLayer(
                str(embedding_dir), call_endpoint="serving_default"
            )
        else:
            # Embedding model not stored in registry; will be loaded on demand
            self.embed_model = None

        # Load logistic regression classifier
        self.model = joblib.load(self.weights_path)

    def _load_cnn(self) -> None:
        """Load PyTorch CNN model (CustomCNN or ConvNeXt-Tiny)."""
        module_name = self.metadata.get("model_module", "")
        class_name = self.metadata.get("model_class", "")
        model_config = self.metadata.get("model_config", {})

        if module_name == "src.models.custom_cnn" and class_name == "CustomCNN":
            architecture = CustomCNN(**model_config)
        elif module_name == "src.models.convnext_tiny" and class_name == "build_convnext_tiny":
            architecture = build_convnext_tiny(**model_config)
        else:
            raise ValueError(f"Unknown CNN architecture: {module_name}.{class_name}")

        state = torch.load(self.weights_path, map_location=self.device, weights_only=True)
        architecture.load_state_dict(state)
        architecture.to(self.device)
        architecture.eval()
        self.model = architecture

    def predict_cnn(self, image_tensor: torch.Tensor) -> tuple[int, np.ndarray, np.ndarray]:
        """Run CNN inference on a preprocessed image tensor (1, 3, 224, 224).

        Returns (predicted_class_index, probabilities_array, logits_array).
        """
        self.model.eval()
        image_tensor = image_tensor.to(self.device)
        with torch.inference_mode():
            logits = self.model(image_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred = int(probs.argmax())
        return pred, probs, logits.cpu().numpy()[0]

    def predict_embedding(self, image_tensor: torch.Tensor) -> tuple[int, np.ndarray, np.ndarray]:
        """Run Path Foundation + logistic regression inference.

        Converts tensor to numpy, gets 384-dim embedding, runs logistic regression.
        """
        if self.embed_model is None:
            raise RuntimeError("Path Foundation embedding model not loaded. "
                               "Place the SavedModel folder at embedding_model/ in the model version directory.")

        # tensor (1, 3, 224, 224) -> numpy (1, 224, 224, 3) in [0, 255]
        img = image_tensor[0].cpu().numpy()  # (3, 224, 224)
        img = np.transpose(img, (1, 2, 0))   # (224, 224, 3)
        # Denormalize from ImageNet stats back to [0, 1] then [0, 255]
        mean = np.array(self.preprocess.get("mean", [0.485, 0.456, 0.406]))
        std = np.array(self.preprocess.get("std", [0.229, 0.224, 0.225]))
        img = (img * std + mean) * 255.0
        img = np.clip(img, 0, 255).astype(np.uint8)
        img_batch = img[None, ...].astype(np.float32) / 255.0  # (1, 224, 224, 3) in [0, 1]

        # Get embedding from TFSMLayer
        embedding = self.embed_model(img_batch, training=False)
        if hasattr(embedding, "numpy"):
            embedding = embedding.numpy()
        embedding = np.asarray(embedding, dtype=np.float32)
        if embedding.ndim > 2:
            embedding = embedding.reshape(embedding.shape[0], -1)

        # Logistic regression prediction
        probs = self.model.predict_proba(embedding)[0]
        pred = int(self.model.predict(embedding)[0])
        return pred, probs, probs  # probs as logits proxy

    def predict(self, image_tensor: torch.Tensor) -> tuple[int, np.ndarray, np.ndarray]:
        """Dispatch to the appropriate predict method based on model type."""
        if self.model_type == "embedding_classifier":
            return self.predict_embedding(image_tensor)
        return self.predict_cnn(image_tensor)


def list_registered_models(registry_root: Path | str = "experiments/models") -> list[dict[str, Any]]:
    """List all registered model versions with their metadata and metrics."""
    from src.registry.model_registry import list_models as _list_models
    return _list_models(Path(registry_root))


def load_registered_model(
    name: str,
    version: str,
    registry_root: Path | str = "experiments/models",
) -> ColoVisionModel:
    """Load a registered model by name and version."""
    return ColoVisionModel(name, version, registry_root)