"""Extract Kaggle-trained model archives into the local model registry.

Usage:
    python tools/extract_kaggle_models.py --downloads-folder /path/to/kaggle/downloads

Expected download structure (from Kaggle Output tab -> New Dataset -> download):

    downloads/
    ├── colovision_phase2/          # Path Foundation embeddings + probe
    │   └── registry/
    │       └── path-foundation-logistic-regression/
    │           └── v001/
    │               ├── weights.joblib
    │               ├── metadata.json
    │               ├── metrics_val.json
    │               ├── class_names.json
    │               └── preprocess.json
    ├── colovision_phase3/          # Custom CNN
    │   └── full/
    │       └── registry/
    │           └── custom-cnn/
    │               └── v001/
    │                   ├── weights.pt
    │                   ├── metadata.json
    │                   ├── metrics_val.json
    │                   ├── class_names.json
    │                   └── preprocess.json
    └── colovision_phase4/          # ConvNeXt-Tiny
        └── full/
            └── registry/
                └── convnext-tiny/
                    └── v001/
                        ├── weights.pt
                        ├── metadata.json
                        ├── metrics_test.json
                        ├── class_names.json
                        └── preprocess.json

After running, models are placed in experiments/models/<name>/v001/.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

# Model name mappings from Kaggle output folder to registry name
MODEL_REGISTRY_NAMES = {
    "path-foundation-logistic-regression": "path-foundation-logistic-regression",
    "custom-cnn": "custom-cnn",
    "convnext-tiny": "convnext-tiny",
}

REQUIRED_FILES = {
    "embedding_classifier": {"weights.joblib", "metadata.json", "metrics_val.json", "class_names.json", "preprocess.json"},
    "cnn": {"weights.pt", "metadata.json", "metrics_val.json", "class_names.json", "preprocess.json"},
}


def find_model_archives(downloads_root: Path) -> dict[str, Path]:
    """Scan downloads folder for trained model registry folders.

    Returns dict of {model_name: path_to_v001_folder}.
    """
    found: dict[str, Path] = {}
    downloads_root = Path(downloads_root).resolve()

    if not downloads_root.is_dir():
        print(f"Downloads folder not found: {downloads_root}")
        return found

    # Look for any folder containing a registry/<name>/v001/ structure
    for registry_dir in downloads_root.rglob("registry"):
        if not registry_dir.is_dir():
            continue
        for model_dir in registry_dir.iterdir():
            if not model_dir.is_dir():
                continue
            for version_dir in model_dir.iterdir():
                if not version_dir.is_dir():
                    continue
                if version_dir.name.startswith("v") and (version_dir / "metadata.json").is_file():
                    model_name = model_dir.name
                    print(f"Found model: {model_name} -> {version_dir}")
                    found[model_name] = version_dir

    return found


def validate_model_folder(model_name: str, version_dir: Path) -> str:
    """Check that required files are present. Returns model_type."""
    files = {p.name for p in version_dir.iterdir() if p.is_file()}
    metadata_path = version_dir / "metadata.json"
    if not metadata_path.is_file():
        raise ValueError(f"{model_name}: missing metadata.json")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    model_type = metadata.get("model_type", "")

    if model_type == "embedding_classifier":
        required = REQUIRED_FILES["embedding_classifier"]
    elif model_type == "cnn":
        required = REQUIRED_FILES["cnn"]
    else:
        # Heuristic: weights.joblib -> embedding_classifier, weights.pt -> cnn
        if "weights.joblib" in files:
            model_type = "embedding_classifier"
            required = REQUIRED_FILES["embedding_classifier"]
        elif "weights.pt" in files:
            model_type = "cnn"
            required = REQUIRED_FILES["cnn"]
        else:
            raise ValueError(f"{model_name}: unknown model_type and no recognizable weights file")

    missing = required - files
    if missing:
        raise ValueError(f"{model_name}: missing required files: {missing}")

    return model_type


def copy_to_registry(model_name: str, version_dir: Path, model_type: str, dest_root: Path) -> Path:
    """Copy a model folder into experiments/models/<name>/v001/."""
    dest_root = Path(dest_root).resolve()
    dest = dest_root / model_name / "v001"

    if dest.exists():
        raise FileExistsError(f"Destination already exists: {dest}. Remove it first or use a different version.")

    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(version_dir, dest)
    print(f"Copied {model_name} -> {dest}")
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract Kaggle-trained models into local registry.")
    parser.add_argument("--downloads-folder", type=Path, required=True, help="Folder containing Kaggle download zips/extracted folders")
    parser.add_argument("--registry-root", type=Path, default=None, help="Registry root (default: experiments/models)")
    args = parser.parse_args()

    registry_root = args.registry_root or Path(__file__).resolve().parents[1] / "experiments" / "models"

    found = find_model_archives(args.downloads_folder)
    if not found:
        print("No model archives found. Check the downloads folder structure.")
        return 1

    for model_name, version_dir in found.items():
        try:
            model_type = validate_model_folder(model_name, version_dir)
            copy_to_registry(model_name, version_dir, model_type, registry_root)
        except Exception as exc:
            print(f"ERROR processing {model_name}: {exc}")
            return 1

    print("\nAll models extracted successfully.")
    print(f"Registry root: {registry_root}")
    print("\nNext steps:")
    print("  1. Verify each folder has: weights, metadata.json, metrics_val.json, class_names.json, preprocess.json")
    print("  2. Run: python -m pytest tests/  (to verify nothing is broken)")
    print("  3. For Phase 4 final eval: run eval_test.py --confirm-final to add metrics_test.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())