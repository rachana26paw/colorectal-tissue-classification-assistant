import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.data.dataset import (
    CLASS_NAMES,
    ColorectalHistologyDataset,
    build_eval_transform,
    build_train_transform,
)
from src.eval.metrics import classification_metrics
from src.models.convnext_tiny import build_convnext_tiny, configure_finetuning
from src.models.custom_cnn import CustomCNN
from src.registry.model_registry import next_version, save_model_version


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def set_model_trainable(model: nn.Module, ft_mode: str, stage: str) -> None:
    if ft_mode == "head_only" or (ft_mode == "two_stage" and stage == "head"):
        configure_finetuning(model, "head_only")
    else:
        for parameter in model.parameters():
            parameter.requires_grad = True


def collect_predictions(model, loader, device):
    model.eval()
    labels_all, predicted_all = [], []
    probabilities_all = []
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            probabilities = logits.softmax(dim=1).cpu().numpy()
            probabilities_all.append(probabilities)
            predicted_all.append(probabilities.argmax(axis=1))
            labels_all.append(labels.numpy())
    return (
        np.concatenate(labels_all),
        np.concatenate(predicted_all),
        np.concatenate(probabilities_all),
    )


def build_model(model_name: str, ft_mode: str) -> nn.Module:
    if model_name == "custom-cnn":
        return CustomCNN(num_classes=9)
    if model_name == "convnext-tiny":
        return build_convnext_tiny(num_classes=9, pretrained=True)
    raise ValueError("model must be 'custom-cnn' or 'convnext-tiny'")


def train(args: argparse.Namespace) -> Path:
    seed_everything(args.seed)
    data_root = Path(args.data_root).resolve()
    split_dir = data_root / "splits"
    train_csv = split_dir / "debug_train.csv" if args.debug and (split_dir / "debug_train.csv").is_file() else split_dir / "train.csv"
    val_csv = split_dir / "val_epoch.csv" if args.val_subset else split_dir / "val.csv"
    if not train_csv.is_file() or not val_csv.is_file():
        raise FileNotFoundError("Canonical train and val split CSVs are required")

    train_dataset = ColorectalHistologyDataset(train_csv, data_root, build_train_transform())
    val_dataset = ColorectalHistologyDataset(val_csv, data_root, build_eval_transform())
    if args.debug:
        train_dataset = Subset(train_dataset, list(range(min(180, len(train_dataset)))))
        val_dataset = Subset(val_dataset, list(range(min(180, len(val_dataset)))))
    if args.val_subset:
        val_dataset = Subset(val_dataset, list(range(min(args.val_subset, len(val_dataset)))))

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=min(4, args.batch_size),
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(4, args.batch_size),
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.model, args.ft_mode)
    model.to(device)

    if args.model == "convnext-tiny":
        set_model_trainable(model, args.ft_mode, "head")

    start_epoch = 0
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    last_path = out_dir / "last.pt"
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint missing: {resume_path}")
        state = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        start_epoch = int(state["epoch"])

    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.lr,
        weight_decay=0.05 if args.model == "convnext-tiny" else 1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - start_epoch))

    best_f1 = -1.0
    best_epoch = 0
    patience = 5
    bad_epochs = 0
    history = []
    started = time.time()

    for epoch in range(start_epoch, args.epochs):
        if args.model == "convnext-tiny" and args.ft_mode == "two_stage" and epoch == 2:
            set_model_trainable(model, args.ft_mode, "all")
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=args.lr * 0.1,
                weight_decay=0.05,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, args.epochs - epoch)
            )

        model.train()
        epoch_start = time.time()
        running_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)
        scheduler.step()

        labels, predictions, probabilities = collect_predictions(model, val_loader, device)
        metrics = classification_metrics(labels, predictions)
        elapsed = time.time() - epoch_start
        throughput = seen / elapsed if elapsed > 0 else 0.0
        row = {
            "epoch": epoch + 1,
            "loss": running_loss / seen if seen else 0.0,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "seconds": elapsed,
            "samples_per_second": throughput,
        }
        history.append(row)
        print(
            f"epoch={epoch + 1} loss={row['loss']:.6f} val_macro_f1={row['macro_f1']:.6f} "
            f"time={elapsed:.2f}s throughput={throughput:.2f} samples/s"
        )

        torch.save(
            {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "history": history,
                "seed": args.seed,
            },
            out_dir / f"epoch_{epoch + 1:03d}.pt",
        )
        torch.save(
            {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "history": history,
                "seed": args.seed,
            },
            last_path,
        )

        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_epoch = epoch + 1
            bad_epochs = 0
            torch.save(model.state_dict(), out_dir / "best.pt")
        else:
            bad_epochs += 1
        if bad_epochs >= patience:
            break

    with (out_dir / "history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, indent=2, fp=handle)
    with (out_dir / "training_config.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args), indent=2, default=str, fp=handle)

    best_path = out_dir / "best.pt"
    if best_path.is_file():
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    labels, predictions, _ = collect_predictions(model, val_loader, device)
    metrics = classification_metrics(labels, predictions)
    registry_name = args.model
    registry_root = out_dir / "registry"
    version = next_version(registry_name, registry_root)
    model_module = "src.models.custom_cnn" if args.model == "custom-cnn" else "src.models.convnext_tiny"
    model_class = "CustomCNN" if args.model == "custom-cnn" else "build_convnext_tiny"
    model_config = {"num_classes": 9} if args.model == "custom-cnn" else {"num_classes": 9, "pretrained": False}
    metadata = {
        "seed": args.seed,
        "git_commit": _git_commit(),
        "hyperparameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "ft_mode": args.ft_mode,
            "debug": args.debug,
            "val_subset": args.val_subset,
        },
        "training_time_seconds": time.time() - started,
        "best_epoch": best_epoch,
        "model_module": model_module,
        "model_class": model_class,
        "model_config": model_config,
    }
    split_csvs = {"train": train_csv, "val": val_csv}
    saved = save_model_version(
        name=registry_name,
        version=version,
        model=model,
        model_type="cnn",
        metadata=metadata,
        metrics_val=metrics,
        class_names=CLASS_NAMES,
        preprocess={
            "resize": 224,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        split_csvs=split_csvs,
        registry_root=registry_root,
    )
    print(f"Registered: {saved}")
    return out_dir


def _git_commit() -> str:
    import os
    import subprocess

    value = os.environ.get("GIT_COMMIT")
    if value:
        return value
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        check=False,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError("Could not determine git commit")
    return completed.stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the custom CNN or ConvNeXt-Tiny.")
    parser.add_argument("--model", choices=("custom-cnn", "convnext-tiny"), required=True)
    parser.add_argument("--ft_mode", choices=("head_only", "two_stage"), default="head_only")
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--val_subset", type=int, default=0)
    args = parser.parse_args()
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
