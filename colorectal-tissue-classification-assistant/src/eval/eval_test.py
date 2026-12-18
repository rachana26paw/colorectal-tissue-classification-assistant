import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.dataset import (
    CLASS_NAMES,
    ColorectalHistologyDataset,
    build_eval_transform,
)
from src.eval.metrics import classification_metrics, expected_calibration_error, save_reliability_plot
from src.eval.perturb import PERTURBATIONS, apply_perturbation
from src.explain.gradcam import GradCAM, save_heatmap
from src.registry.model_registry import DEFAULT_REGISTRY_ROOT, list_models, load_model


def _guard_final_confirmation(confirm: bool, metrics_path: Path, force: bool) -> None:
    if not confirm:
        raise PermissionError("Phase 4 test evaluation requires --confirm-final")
    if metrics_path.exists() and not force:
        raise FileExistsError(
            f"{metrics_path} exists; use --force only to deliberately overwrite final test metrics"
        )


def _model_predictions(model, loader, device: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    y_true, y_pred, probabilities = [], [], []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            y_true.append(labels.numpy())
            y_pred.append(probs.argmax(axis=1))
            probabilities.append(probs)
    return np.concatenate(y_true), np.concatenate(y_pred), np.concatenate(probabilities)


def _latency(model, device: str, batch_size: int = 1, warmup: int = 5, repeats: int = 20) -> dict[str, float]:
    model.eval()
    sample = torch.zeros((batch_size, 3, 224, 224), device=device)
    with torch.inference_mode():
        for _ in range(warmup):
            model(sample)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            model(sample)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) * 1000.0 / repeats
    return {"milliseconds": float(elapsed)}


def _load_embedding_archive(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    with np.load(path, allow_pickle=False) as archive:
        required = {"emb", "labels", "file_paths"}
        if not required.issubset(archive.files):
            raise ValueError(f"{path} is missing required arrays")
        embeddings = np.asarray(archive["emb"], dtype=np.float32)
        labels = np.asarray(archive["labels"], dtype=np.int64)
        file_paths = archive["file_paths"].astype(str).tolist()
    if embeddings.ndim != 2 or embeddings.shape[1] != 384 or labels.shape != (len(embeddings),):
        raise ValueError(f"Invalid embedding archive: {path}")
    return embeddings, labels, file_paths


def _top3_similar(train_embeddings: np.ndarray, train_paths: list[str], query: np.ndarray) -> list[str]:
    norm = np.linalg.norm(train_embeddings, axis=1, keepdims=True)
    normalized = np.divide(train_embeddings, norm, out=np.zeros_like(train_embeddings), where=norm > 0)
    query_norm = query / max(np.linalg.norm(query), 1e-12)
    similarities = normalized @ query_norm
    indices = np.argsort(similarities)[-3:][::-1]
    return [train_paths[int(index)] for index in indices]


def _error_analysis(metrics: dict[str, Any]) -> dict[str, Any]:
    matrix = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    pairs = []
    for true_index in range(9):
        for predicted_index in range(9):
            if true_index != predicted_index:
                pairs.append(
                    {
                        "true": CLASS_NAMES[true_index],
                        "predicted": CLASS_NAMES[predicted_index],
                        "count": int(matrix[true_index, predicted_index]),
                    }
                )
    pairs.sort(key=lambda item: item["count"], reverse=True)
    return {"most_confused_pairs": pairs[:10]}


def _pathfound_test_metrics(
    model_name: str,
    model_version: str,
    embeddings_dir: Path,
    registry_root: Path,
) -> tuple[dict[str, Any], list[list[str]]]:
    model = load_model(model_name, model_version, "cpu", registry_root)
    test_embeddings, test_labels, test_paths = _load_embedding_archive(embeddings_dir / "test.npz")
    predicted = np.asarray(model.predict(test_embeddings), dtype=np.int64)
    probabilities = model.predict_proba(test_embeddings)
    metrics = classification_metrics(test_labels, predicted)
    ece, bins = expected_calibration_error(test_labels, probabilities)
    metrics["ece"] = ece
    metrics["reliability_bins"] = bins

    train_embeddings, _, train_paths = _load_embedding_archive(embeddings_dir / "train.npz")
    queries = np.flatnonzero((predicted == test_labels) | (predicted != test_labels))
    top3 = []
    for index in queries[:20]:
        top3.append(_top3_similar(train_embeddings, train_paths, test_embeddings[index]))
    return metrics, top3


def _anomaly_test_flag(
    model_name: str,
    model_version: str,
    embeddings_dir: Path,
    registry_root: Path,
) -> dict[str, Any] | None:
    version_dir = registry_root / model_name / model_version
    detector_path = version_dir / "anomaly" / "detector.npz"
    thresholds_path = version_dir / "anomaly" / "thresholds.json"
    test_path = embeddings_dir / "test.npz"
    if not detector_path.is_file() or not thresholds_path.is_file() or not test_path.is_file():
        return None
    from src.anomaly.detector import ClassConditionalKNN

    detector = ClassConditionalKNN.load(detector_path)
    thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
    embeddings, _, _ = _load_embedding_archive(test_path)
    model = load_model(model_name, model_version, "cpu", registry_root)
    predicted = np.asarray(model.predict(embeddings), dtype=np.int64)
    scores = detector.score(embeddings, predicted)
    cutoffs = np.asarray([thresholds[CLASS_NAMES[int(index)]] for index in predicted])
    return {"flag_rate": float(np.mean(scores > cutoffs)), "sample_count": int(len(scores))}


def _robustness(
    model,
    data_root: Path,
    device: str,
) -> dict[str, Any]:
    robust_csv = data_root / "splits" / "val_robust.csv"
    if not robust_csv.is_file():
        return {"status": "not_available", "reason": "val_robust.csv missing"}
    clean = ColorectalHistologyDataset(robust_csv, data_root, build_eval_transform())
    clean_loader = DataLoader(clean, batch_size=32, shuffle=False)
    y_true, y_pred, probabilities = _model_predictions(model, clean_loader, device)
    clean_metrics = classification_metrics(y_true, y_pred)
    perturbations = {}
    for name in PERTURBATIONS:
        labels, predictions = [], []
        for index in range(len(clean)):
            image_tensor, label = clean[index]
            mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
            std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
            image = torch.clamp(image_tensor * std + mean, 0, 1)
            pil_image = Image.fromarray((image.permute(1, 2, 0).numpy() * 255).astype(np.uint8))
            perturbed = apply_perturbation(pil_image, name)
            tensor = build_eval_transform()(perturbed).unsqueeze(0).to(device)
            with torch.inference_mode():
                probs = torch.softmax(model(tensor), dim=1).cpu().numpy()[0]
            predictions.append(int(probs.argmax()))
            labels.append(label)
        result = classification_metrics(np.asarray(labels), np.asarray(predictions))
        perturbations[name] = {
            "accuracy": result["accuracy"],
            "macro_f1": result["macro_f1"],
            "accuracy_drop": clean_metrics["accuracy"] - result["accuracy"],
            "macro_f1_drop": clean_metrics["macro_f1"] - result["macro_f1"],
        }
    return {
        "status": "complete",
        "source": "val_robust.csv",
        "clean_accuracy": clean_metrics["accuracy"],
        "clean_macro_f1": clean_metrics["macro_f1"],
        "perturbations": perturbations,
    }


def _gradcam_examples(
    model,
    dataset,
    device: str,
    output_dir: Path,
) -> dict[str, Any]:
    target = model.final_conv if hasattr(model, "final_conv") else model.features[-1]
    gradcam = GradCAM(model, target)
    correct, wrong = [], []
    for index in range(len(dataset)):
        image_tensor, label = dataset[index]
        with torch.inference_mode():
            predicted = int(model(image_tensor.unsqueeze(0).to(device)).argmax(dim=1).item())
        item = {"index": index, "true": int(label), "predicted": predicted}
        if predicted == label and len(correct) < 10:
            correct.append(item)
        if predicted != label and len(wrong) < 10:
            wrong.append(item)
        if len(correct) >= 10 and len(wrong) >= 10:
            break

    for kind, examples in (("correct", correct), ("wrong", wrong)):
        for position, item in enumerate(examples, start=1):
            tensor, _ = dataset[item["index"]]
            heatmap = gradcam.generate(tensor.unsqueeze(0).to(device), item["predicted"])
            pil_image = torch.clamp(tensor * torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1) + torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1), 0, 1)
            pil = Image.fromarray((pil_image.permute(1, 2, 0).numpy() * 255).astype(np.uint8))
            save_heatmap(pil, heatmap, output_dir / "gradcam" / f"{kind}_{position:02d}.png")
    return {"correct": correct, "wrong": wrong}


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    data_root = Path(args.data_root).resolve()
    registry_root = Path(args.registry_root).resolve()
    embeddings_dir = Path(args.embeddings_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    metrics_path = output_dir / "metrics_test.json"
    _guard_final_confirmation(args.confirm_final, metrics_path, args.force)
    if not (data_root / "splits" / "test.csv").is_file():
        raise FileNotFoundError("Phase 4 test split is missing")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    test_dataset = ColorectalHistologyDataset(
        data_root / "splits" / "test.csv",
        data_root,
        build_eval_transform(),
    )
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    report: dict[str, Any] = {"status": "Phase 4 final test evaluation", "device": device, "models": {}}

    for entry in list_models(registry_root):
        name = entry["model"]
        version = entry["version"]
        model = load_model(name, version, device, registry_root)
        key = f"{name}/{version}"
        if entry["model_type"] == "embedding_classifier":
            metrics, top3 = _pathfound_test_metrics(name, version, embeddings_dir, registry_root)
            anomaly = _anomaly_test_flag(name, version, embeddings_dir, registry_root)
            start = time.perf_counter()
            test_embeddings, _, _ = _load_embedding_archive(embeddings_dir / "test.npz")
            model.predict(test_embeddings[:32])
            cpu_latency = (time.perf_counter() - start) * 1000.0 / min(32, len(test_embeddings))
            report["models"][key] = {
                "metrics": metrics,
                "error_analysis": _error_analysis(metrics),
                "top3_similar_train_patches": top3,
                "anomaly_test": anomaly,
                "latency": {"cpu_milliseconds_per_sample": float(cpu_latency)},
                "weight_size_bytes": (
                    registry_root / name / version / entry["weights_file"]
                ).stat().st_size,
                "robustness": {"status": "not_applicable", "source": "val_robust.csv"},
            }
            continue

        y_true, y_pred, probabilities = _model_predictions(model, test_loader, device)
        metrics = classification_metrics(y_true, y_pred)
        ece, bins = expected_calibration_error(y_true, probabilities)
        reliability_path = output_dir / "figures" / f"{name}_{version}_reliability.png"
        save_reliability_plot(bins, reliability_path)
        metrics["ece"] = ece
        metrics["reliability_bins"] = bins
        weight_path = registry_root / name / version / entry["weights_file"]
        model_report = {
            "metrics": metrics,
            "error_analysis": _error_analysis(metrics),
            "ece": ece,
            "reliability_plot": str(reliability_path),
            "latency": _latency(model, device),
            "weight_size_bytes": weight_path.stat().st_size,
            "robustness": _robustness(model, data_root, device),
            "anomaly_test": None,
        }
        if name in {"custom-cnn", "convnext-tiny"}:
            model_report["gradcam"] = _gradcam_examples(
                model,
                test_dataset,
                device,
                output_dir / "figures",
            )
        report["models"][key] = model_report

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics_test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_results_markdown(output_dir / "results.md", report)
    for key, model_report in report["models"].items():
        name, version = key.split("/", 1)
        version_dir = registry_root / name / version
        (version_dir / "metrics_test.json").write_text(
            json.dumps(model_report, indent=2),
            encoding="utf-8",
        )
    return report


def _write_results_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Phase 4 final test results",
        "",
        "This is a research and education prototype. It is not a diagnosis.",
        "",
        "Test-set scores below were produced only after `--confirm-final`.",
        "",
        "| Model | Accuracy | Macro-F1 | ECE | Latency ms | Weight bytes |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, model in report["models"].items():
        metrics = model["metrics"]
        if model["latency"]:
            latency = model["latency"].get(
                "milliseconds",
                model["latency"].get("cpu_milliseconds_per_sample", "-"),
            )
        else:
            latency = "-"
        lines.append(
            f"| {key} | {metrics['accuracy']:.6f} | {metrics['macro_f1']:.6f} | "
            f"{metrics.get('ece', '-')} | {latency} | {model['weight_size_bytes']} |"
        )
    lines.extend([
        "",
        "## Limits",
        "",
        "- The NCT validation limitation is recorded in PROJECT.md.",
        "- Anomaly outputs, when available, describe unusual patterns only; they are not diagnostic.",
        "- Robustness was computed only from `val_robust.csv`.",
        "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the one-time registered-model test evaluation.")
    parser.add_argument("--confirm-final", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--registry_root", type=Path, default=DEFAULT_REGISTRY_ROOT)
    parser.add_argument("--embeddings_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("experiments/phase4"))
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()
    evaluate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
