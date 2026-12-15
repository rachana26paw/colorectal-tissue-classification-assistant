import argparse
import json
import time
from pathlib import Path

from src.data.dataset import CLASS_NAMES
from src.models.pathfound_classifier import (
    DEFAULT_C_VALUES,
    load_embedding_archive,
    tune_linear_probe,
    verify_split_alignment,
)
from src.registry.model_registry import DEFAULT_REGISTRY_ROOT, next_version, save_model_version


MODEL_NAME = "path-foundation-logistic-regression"


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and tune the Phase 2 Path Foundation linear probe.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--embeddings-dir", type=Path, required=True)
    parser.add_argument("--registry-root", type=Path, default=None)
    parser.add_argument("--version", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    embeddings_dir = args.embeddings_dir.resolve()
    registry_root = args.registry_root.resolve() if args.registry_root else None
    train_emb, train_labels, train_paths = load_embedding_archive(embeddings_dir, "train")
    val_emb, val_labels, val_paths = load_embedding_archive(embeddings_dir, "val")
    verify_split_alignment(dataset_root, "train", train_labels, train_paths)
    verify_split_alignment(dataset_root, "val", val_labels, val_paths)

    started = time.perf_counter()
    model, best_c, metrics_val, tuning = tune_linear_probe(
        train_emb,
        train_labels,
        val_emb,
        val_labels,
        seed=args.seed,
    )
    training_time = time.perf_counter() - started

    registry_root = registry_root or DEFAULT_REGISTRY_ROOT
    version = args.version or next_version(MODEL_NAME, registry_root)
    split_csvs = {
        "train": dataset_root / "splits" / "train.csv",
        "val": dataset_root / "splits" / "val.csv",
    }
    destination = save_model_version(
        name=MODEL_NAME,
        version=version,
        model=model,
        model_type="embedding_classifier",
        metadata={
            "seed": args.seed,
            "hyperparameters": {
                "algorithm": "logistic_regression",
                "solver": "lbfgs",
                "max_iter": 1000,
                "C_values": list(DEFAULT_C_VALUES),
                "selected_C": best_c,
            },
            "training_time_seconds": training_time,
            "validation_tuning": tuning,
        },
        metrics_val=metrics_val,
        class_names=CLASS_NAMES,
        preprocess={
            "embedding_model": "google/path-foundation",
            "embedding_size": 384,
            "input_size": [224, 224],
            "input_color": "RGB",
            "input_range": [0.0, 1.0],
        },
        split_csvs=split_csvs,
        registry_root=registry_root,
    )
    print(json.dumps({"model": MODEL_NAME, "version": version, "selected_C": best_c, "metrics_val": metrics_val}, indent=2))
    print(f"Saved registry version: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
