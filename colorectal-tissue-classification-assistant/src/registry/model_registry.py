import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_PROJECT_MODELS = PROJECT_ROOT / "experiments" / "models"
_FALLBACK_MODELS = PROJECT_ROOT.parent / "experiments" / "models"
if _DEFAULT_PROJECT_MODELS.is_dir():
    DEFAULT_REGISTRY_ROOT = _DEFAULT_PROJECT_MODELS
else:
    DEFAULT_REGISTRY_ROOT = _FALLBACK_MODELS


def _validate_component(value: str, kind: str) -> str:
    if not _NAME_RE.fullmatch(value) or value in {".", ".."}:
        raise ValueError(f"Invalid {kind}: {value!r}")
    return value


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_hashes(split_csvs: dict[str, str | Path]) -> dict[str, str]:
    return {name: sha256_file(path) for name, path in sorted(split_csvs.items())}


def model_version_dir(
    name: str,
    version: str,
    registry_root: str | Path = DEFAULT_REGISTRY_ROOT,
) -> Path:
    return Path(registry_root) / _validate_component(name, "model name") / _validate_component(version, "version")


def next_version(
    name: str,
    registry_root: str | Path = DEFAULT_REGISTRY_ROOT,
) -> str:
    name = _validate_component(name, "model name")
    model_dir = Path(registry_root) / name
    used = set()
    if model_dir.is_dir():
        used = {path.name for path in model_dir.iterdir() if path.is_dir()}
    index = 1
    while f"v{index:03d}" in used:
        index += 1
    return f"v{index:03d}"


def save_model_version(
    *,
    name: str,
    version: str,
    model: Any,
    model_type: str,
    metadata: dict[str, Any],
    metrics_val: dict[str, Any],
    class_names: list[str] | tuple[str, ...],
    preprocess: dict[str, Any],
    split_csvs: dict[str, str | Path],
    registry_root: str | Path = DEFAULT_REGISTRY_ROOT,
    weights_file: str | None = None,
) -> Path:
    if model_type not in {"cnn", "embedding_classifier"}:
        raise ValueError("model_type must be 'cnn' or 'embedding_classifier'")
    if "test" in split_csvs or any(Path(path).name.lower() == "test.csv" for path in split_csvs.values()):
        raise ValueError("Test split hashes are not permitted in Phase 2 model metadata")
    if not {"train", "val"}.issubset(split_csvs):
        raise ValueError("Model metadata must include train and validation split hashes")
    if len(class_names) != 9:
        raise ValueError("The fixed class_names list must contain exactly nine classes")

    destination = model_version_dir(name, version, registry_root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Model version already exists and will not be overwritten: {destination}")

    if weights_file is None:
        weights_file = "weights.joblib" if model_type == "embedding_classifier" else "weights.pt"
    if Path(weights_file).name != weights_file:
        raise ValueError("weights_file must be a filename, not a path")

    staging = Path(tempfile.mkdtemp(prefix=f".{version}.", dir=destination.parent))
    try:
        if model_type == "embedding_classifier":
            import joblib

            joblib.dump(model, staging / weights_file)
        else:
            import torch

            if not hasattr(model, "state_dict"):
                raise TypeError("CNN models must provide state_dict()")
            torch.save(model.state_dict(), staging / weights_file)

        git_commit = metadata.get("git_commit") or os.environ.get("GIT_COMMIT")
        if not git_commit:
            completed = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=PROJECT_ROOT,
                capture_output=True,
                check=False,
                text=True,
            )
            if completed.returncode != 0:
                raise RuntimeError("Could not determine the current git commit for model metadata")
            git_commit = completed.stdout.strip()
        model_metadata = {
            **metadata,
            "model": name,
            "version": version,
            "model_type": model_type,
            "date": metadata.get("date") or datetime.now(timezone.utc).isoformat(),
            "seed": int(metadata.get("seed", 42)),
            "hyperparameters": metadata.get("hyperparameters", {}),
            "split_csv_sha256": split_hashes(split_csvs),
            "training_time_seconds": float(metadata.get("training_time_seconds", 0.0)),
            "weights_file": weights_file,
            "git_commit": git_commit,
        }
        for filename, value in (
            ("metadata.json", model_metadata),
            ("metrics_val.json", metrics_val),
            ("class_names.json", list(class_names)),
            ("preprocess.json", preprocess),
        ):
            (staging / filename).write_text(json.dumps(value, indent=2), encoding="utf-8")
        if destination.exists():
            raise FileExistsError(f"Model version already exists and will not be overwritten: {destination}")
        os.rename(staging, destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination


def list_models(registry_root: str | Path = DEFAULT_REGISTRY_ROOT) -> list[dict[str, Any]]:
    root = Path(registry_root)
    models = []
    if not root.is_dir():
        return models
    for metadata_path in sorted(root.glob("*/*/metadata.json")):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["registry_path"] = str(metadata_path.parent)
        models.append(metadata)
    return models


def load_model(
    name: str,
    version: str,
    device: str = "cpu",
    registry_root: str | Path = DEFAULT_REGISTRY_ROOT,
) -> Any:
    version_dir = model_version_dir(name, version, registry_root)
    metadata_path = version_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Model version is not registered: {name}/{version}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    weights_path = version_dir / metadata["weights_file"]
    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights are missing: {weights_path}")

    if metadata["model_type"] == "embedding_classifier":
        import joblib

        return joblib.load(weights_path)
    if metadata["model_type"] != "cnn":
        raise ValueError(f"Unsupported registered model type: {metadata['model_type']!r}")

    module_name = metadata.get("model_module")
    class_name = metadata.get("model_class")
    allowed_module = module_name and (
        module_name.startswith("src.models.")
        or module_name in {"torch.nn", "torchvision.models"}
    )
    if not allowed_module or not class_name:
        raise ValueError("CNN metadata must specify src.models.*, torch.nn, or torchvision.models")
    constructor = getattr(importlib.import_module(module_name), class_name)
    model = constructor(**metadata.get("model_config", {}))
    import torch

    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model
