import csv
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


CLASS_NAMES = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")


def _class_root(base: Path) -> Path:
    candidates = [base, *(path for path in base.iterdir() if path.is_dir())]
    for candidate in candidates:
        if all((candidate / name).is_dir() for name in CLASS_NAMES):
            return candidate
    raise FileNotFoundError(f"Could not find all class folders under {base}")


def _images(root: Path) -> list[tuple[Path, int]]:
    return [
        (path, label)
        for label, name in enumerate(CLASS_NAMES)
        for path in sorted((root / name).iterdir())
        if path.is_file() and path.suffix.lower() in (".tif", ".tiff")
    ]


def _audit(rows: list[tuple[Path, int]]) -> dict:
    hashes = {}
    duplicates = []
    corrupt = []
    wrong_size = []
    sizes = Counter()
    valid = []
    for path, label in rows:
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in hashes:
                duplicates.append({"first": str(hashes[digest]), "duplicate": str(path)})
            else:
                hashes[digest] = path
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                sizes[f"{image.width}x{image.height}"] += 1
                if image.size != (224, 224):
                    wrong_size.append(str(path))
            valid.append((path, label))
        except Exception as exc:
            corrupt.append({"path": str(path), "error": type(exc).__name__})
    return {
        "checked": len(rows),
        "corrupt": corrupt,
        "wrong_size": wrong_size,
        "size_counts": dict(sizes),
        "duplicates": duplicates,
        "hashes": hashes,
        "valid": valid,
    }


def _rgb_stats(rows: list[tuple[Path, int]], sample_size: int = 900) -> dict:
    chosen = random.Random(42).sample(rows, min(sample_size, len(rows)))
    sums = np.zeros(3)
    sums_squared = np.zeros(3)
    pixels = 0
    for path, _ in chosen:
        with Image.open(path) as image:
            values = np.asarray(image.convert("RGB"), dtype=np.float64)
        sums += values.sum(axis=(0, 1))
        sums_squared += np.square(values).sum(axis=(0, 1))
        pixels += values.shape[0] * values.shape[1]
    mean = sums / pixels
    std = np.sqrt(np.maximum(sums_squared / pixels - mean**2, 0))
    return {
        "sample_images": len(chosen),
        "rgb_mean_0_255": mean.tolist(),
        "rgb_std_0_255": std.tolist(),
    }


def _save_grid(rows: list[tuple[Path, int]], output: Path) -> None:
    rng = random.Random(42)
    figure, axes = plt.subplots(3, 3, figsize=(9, 9))
    for label, axis in enumerate(axes.flat):
        candidates = [path for path, value in rows if value == label]
        if not candidates:
            raise ValueError(f"No valid samples for {CLASS_NAMES[label]}")
        with Image.open(rng.choice(candidates)) as image:
            axis.imshow(image.convert("RGB"))
        axis.set_title(CLASS_NAMES[label])
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(output, dpi=140)
    plt.close(figure)


def _remap_split(path: Path, data_root: Path, project_root: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or list(rows[0]) != ["path", "label"]:
        raise ValueError(f"Invalid split CSV: {path}")
    for row in rows:
        label = int(row["label"])
        if label not in range(len(CLASS_NAMES)):
            raise ValueError(f"Invalid label in {path}: {label}")
        parts = row["path"].replace("\\", "/").split("/")
        class_name = CLASS_NAMES[label]
        tail = parts[parts.index(class_name) + 1 :] if class_name in parts else [parts[-1]]
        image_path = data_root / class_name
        for part in tail:
            if part and part not in (".", ".."):
                image_path /= part
        if not image_path.is_file():
            image_path = data_root / class_name / parts[-1]
        if not image_path.is_file():
            raise FileNotFoundError(f"Could not map {row['path']} to {image_path}")
        row["path"] = os.path.relpath(image_path.resolve(), project_root).replace(os.sep, "/")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "label"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def run(nct_input: Path, crc_input: Path, project_root: Path) -> dict:
    project_root = project_root.resolve()
    output_dir = project_root / "experiments" / "phase1"
    output_dir.mkdir(parents=True, exist_ok=True)
    nct_root = _class_root(Path(nct_input))
    crc_root = _class_root(Path(crc_input))
    nct_rows = _images(nct_root)
    crc_rows = _images(crc_root)
    if (len(nct_rows), len(crc_rows)) != (100_000, 7_180):
        raise ValueError(f"Expected 100000 NCT and 7180 CRC-VAL images, found {len(nct_rows)} and {len(crc_rows)}")

    nct_audit = _audit(nct_rows)
    crc_audit = _audit(crc_rows)
    nct_counts = Counter(CLASS_NAMES[label] for _, label in nct_rows)
    crc_counts = Counter(CLASS_NAMES[label] for _, label in crc_rows)
    _save_grid(nct_audit["valid"], output_dir / "nct_samples.png")
    _save_grid(crc_audit["valid"], output_dir / "crc_val_samples.png")

    for title, counts, filename in (
        ("NCT-CRC-HE-100K", nct_counts, "nct_class_counts.png"),
        ("CRC-VAL-HE-7K", crc_counts, "crc_val_class_counts.png"),
    ):
        figure, axis = plt.subplots(figsize=(10, 5))
        axis.bar(CLASS_NAMES, [counts[name] for name in CLASS_NAMES])
        axis.set(title=f"{title} images per class", ylabel="Images")
        figure.tight_layout()
        figure.savefig(output_dir / filename, dpi=140)
        plt.close(figure)

    nct_rgb = _rgb_stats(nct_audit["valid"])
    crc_rgb = _rgb_stats(crc_audit["valid"])
    x = np.arange(3)
    width = 0.35
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, key, title in zip(
        axes, ("rgb_mean_0_255", "rgb_std_0_255"), ("RGB mean", "RGB std")
    ):
        axis.bar(x - width / 2, nct_rgb[key], width, label="NCT")
        axis.bar(x + width / 2, crc_rgb[key], width, label="CRC-VAL")
        axis.set_xticks(x, ("R", "G", "B"))
        axis.set_title(title)
        axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "rgb_comparison.png", dpi=140)
    plt.close(figure)

    splits = project_root / "splits"
    split_rows = {
        "train": _remap_split(splits / "train.csv", nct_root, project_root),
        "val": _remap_split(splits / "val.csv", nct_root, project_root),
        "test": _remap_split(splits / "test.csv", crc_root, project_root),
    }
    counts = {
        name: Counter(int(row["label"]) for row in rows)
        for name, rows in split_rows.items()
    }
    split_counts_match = tuple(map(len, split_rows.values())) == (80_002, 19_998, 7_180)
    if not split_counts_match:
        raise ValueError(f"Unexpected split counts: {[len(rows) for rows in split_rows.values()]}")
    nct_source = Counter(label for _, label in nct_rows)
    crc_source = Counter(label for _, label in crc_rows)
    all_nct = counts["train"] + counts["val"]
    stratified = all(abs(counts["val"][i] / all_nct[i] - 0.2) <= 0.005 for i in range(9))
    source_counts_match = all_nct == nct_source and counts["test"] == crc_source
    resolve = lambda value: (project_root / value).resolve()
    path_sets = {
        name: {resolve(row["path"]) for row in rows}
        for name, rows in split_rows.items()
    }
    no_overlap = all(
        path_sets[left].isdisjoint(path_sets[right])
        for left, right in (("train", "val"), ("train", "test"), ("val", "test"))
    )
    paths_relative = all(
        not Path(row["path"]).is_absolute()
        for rows in split_rows.values()
        for row in rows
    )
    if not paths_relative:
        raise ValueError("Split paths must be relative to the project root")
    cross_hash_overlap = len(set(nct_audit["hashes"]) & set(crc_audit["hashes"]))

    report = {
        "class_order": list(CLASS_NAMES),
        "datasets": {
            "NCT-CRC-HE-100K": {
                "count": len(nct_rows),
                "class_counts": {name: nct_counts[name] for name in CLASS_NAMES},
                "quality": {key: value for key, value in nct_audit.items() if key not in ("hashes", "valid")},
                "rgb": nct_rgb,
            },
            "CRC-VAL-HE-7K": {
                "count": len(crc_rows),
                "class_counts": {name: crc_counts[name] for name in CLASS_NAMES},
                "quality": {key: value for key, value in crc_audit.items() if key not in ("hashes", "valid")},
                "rgb": crc_rgb,
            },
        },
        "splits": {
            "counts": {name: len(rows) for name, rows in split_rows.items()},
            "stratified_train_val": stratified,
            "class_counts": {
                name: {CLASS_NAMES[i]: counts[name][i] for i in range(9)}
                for name in split_rows
            },
            "source_class_counts_match": source_counts_match,
            "paths_relative_to_repo": paths_relative,
            "no_path_overlap": no_overlap,
            "cross_dataset_duplicate_hashes": cross_hash_overlap,
        },
    }
    (output_dir / "phase1_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    fmt = lambda values: ", ".join(f"{value:.2f}" for value in values)
    lines = [
        "# Phase 1 Data Report",
        "",
        "## Image checks and class counts",
        f"- NCT images: {len(nct_rows)}; CRC-VAL images: {len(crc_rows)}.",
        f"- NCT quality: {len(nct_audit['corrupt'])} corrupt, {len(nct_audit['wrong_size'])} wrong-size, {len(nct_audit['duplicates'])} duplicate hashes.",
        f"- CRC-VAL quality: {len(crc_audit['corrupt'])} corrupt, {len(crc_audit['wrong_size'])} wrong-size, {len(crc_audit['duplicates'])} duplicate hashes.",
        "",
        "| Class | CRC-VAL count |",
        "|---|---:|",
        *[f"| {name} | {crc_counts[name]} |" for name in CLASS_NAMES],
        "",
        "## RGB comparison",
        f"- Seeded sample sizes: NCT {nct_rgb['sample_images']}, CRC-VAL {crc_rgb['sample_images']}.",
        f"- NCT mean/std (R,G,B): {fmt(nct_rgb['rgb_mean_0_255'])} / {fmt(nct_rgb['rgb_std_0_255'])}.",
        f"- CRC-VAL mean/std (R,G,B): {fmt(crc_rgb['rgb_mean_0_255'])} / {fmt(crc_rgb['rgb_std_0_255'])}.",
        "- These sampled RGB summaries are descriptive and do not establish that normalization is needed. NORM vs NONORM remains a TEAM DECISION.",
        "",
        "## Split verification",
        f"- Counts: train {len(split_rows['train'])}, validation {len(split_rows['val'])}, test {len(split_rows['test'])}.",
        f"- Train/validation stratification: {stratified}; class counts match source datasets: {source_counts_match}.",
        f"- Paths relative to repo: {paths_relative}; no split path overlap: {no_overlap}; cross-dataset duplicate hashes: {cross_hash_overlap}.",
        "",
        "## Limits",
        "- NCT has no patient IDs. Patches from the same patient or slide can appear in both train and validation, so validation results may be optimistic.",
        "- This research prototype is not for diagnosis. An unusual pattern is not a diagnosis.",
        "",
    ]
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return report
