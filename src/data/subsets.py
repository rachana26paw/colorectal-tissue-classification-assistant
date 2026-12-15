import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path


SEED = 42
CLASS_NAMES = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")
SUBSET_SIZES = {"val_epoch.csv": 5000, "val_robust.csv": 2000}


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "file_path" not in reader.fieldnames:
            raise ValueError(f"{path} must contain a file_path column")
        label_column = next((name for name in ("label", "class_index", "class") if name in reader.fieldnames), None)
        if label_column is None:
            raise ValueError(f"{path} must contain a label, class_index, or class column")
        return list(reader.fieldnames), list(reader)


def label_index(row: dict[str, str], label_column: str) -> int:
    value = row[label_column]
    if value in CLASS_NAMES:
        return CLASS_NAMES.index(value)
    label = int(value)
    if label not in range(len(CLASS_NAMES)):
        raise ValueError(f"Invalid class label: {value}")
    return label


def stratified_sample(
    rows: list[dict[str, str]],
    label_column: str,
    size: int,
    seed: int = SEED,
) -> list[dict[str, str]]:
    if size < 1 or size > len(rows):
        raise ValueError(f"Requested subset size {size} is invalid for {len(rows)} rows")
    grouped: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[label_index(row, label_column)].append(row)
    if size < len(grouped):
        raise ValueError("Subset size must provide at least one sample for each class")

    rng = random.Random(seed)
    for values in grouped.values():
        rng.shuffle(values)

    exact = {label: size * len(values) / len(rows) for label, values in grouped.items()}
    quotas = {label: min(len(grouped[label]), int(exact[label])) for label in grouped}
    remaining = size - sum(quotas.values())
    priority = sorted(
        grouped,
        key=lambda label: (exact[label] - int(exact[label]), -label),
        reverse=True,
    )
    while remaining:
        changed = False
        for label in priority:
            if quotas[label] < len(grouped[label]):
                quotas[label] += 1
                remaining -= 1
                changed = True
                if not remaining:
                    break
        if not changed:
            raise ValueError("Cannot satisfy requested subset size")

    selected = [row for label, values in grouped.items() for row in values[: quotas[label]]]
    rng.shuffle(selected)
    return selected


def write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def create_subsets(
    train_csv: str | Path,
    val_csv: str | Path,
    output_dir: str | Path,
    seed: int = SEED,
) -> dict[str, int]:
    """Create stratified subsets while preserving source rows and label values."""
    output_dir = Path(output_dir)
    train_fields, train_rows = read_rows(Path(train_csv))
    val_fields, val_rows = read_rows(Path(val_csv))
    if train_fields != val_fields:
        raise ValueError("Train and validation CSV columns must match")
    label_column = next(name for name in ("label", "class_index", "class") if name in train_fields)
    train_sample = stratified_sample(train_rows, label_column, round(len(train_rows) * 0.10), seed)
    write_rows(output_dir / "debug_train.csv", train_fields, train_sample)
    sizes = {"debug_train.csv": len(train_sample)}
    for filename, size in SUBSET_SIZES.items():
        sample = stratified_sample(val_rows, label_column, size, seed)
        write_rows(output_dir / filename, val_fields, sample)
        sizes[filename] = len(sample)
    return sizes


def main() -> None:
    parser = argparse.ArgumentParser(description="Create shared deterministic Phase 2/3/4 subsets.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    root = args.dataset_root.resolve()
    sizes = create_subsets(root / "splits" / "train.csv", root / "splits" / "val.csv", root / "splits", args.seed)
    print(sizes)


if __name__ == "__main__":
    main()
