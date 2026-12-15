import argparse
import hashlib
import json
import random
import sys
import csv
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw


CLASS_NAMES = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
CRC_OFFICIAL_URL = "https://zenodo.org/records/1214456/files/CRC-VAL-HE-7K.zip"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_images(root: Path) -> list[tuple[Path, int]]:
    found = []
    for class_name, class_index in CLASS_TO_INDEX.items():
        found.extend((path, class_index) for path in sorted((root / class_name).glob("*.tif")))
    return found


def inspect_nct(records: list[tuple[Path, int]], max_color_samples: int = 900) -> dict:
    corrupt = []
    wrong_size = []
    hashes = {}
    duplicates = []
    size_counts = Counter()
    channel_sums = [0.0, 0.0, 0.0]
    channel_sums_sq = [0.0, 0.0, 0.0]
    pixel_count = 0

    rng = random.Random(42)
    color_records = rng.sample(records, k=min(max_color_samples, len(records)))
    color_paths = {path for path, _ in color_records}

    for path, _ in records:
        try:
            with Image.open(path) as image:
                image.load()
                rgb = image.convert("RGB")
                size = rgb.size
                size_counts[size] += 1
                if size != (224, 224):
                    wrong_size.append(str(path))
                if path in color_paths:
                    pixels = list(rgb.get_flattened_data()) if hasattr(rgb, "get_flattened_data") else list(rgb.getdata())
                    for red, green, blue in pixels:
                        channel_sums[0] += red
                        channel_sums[1] += green
                        channel_sums[2] += blue
                        channel_sums_sq[0] += red * red
                        channel_sums_sq[1] += green * green
                        channel_sums_sq[2] += blue * blue
                    pixel_count += len(pixels)
        except Exception as exc:
            corrupt.append({"path": str(path), "error": str(exc)})

    if pixel_count:
        means = [value / pixel_count for value in channel_sums]
        spreads = [
            max(0.0, channel_sums_sq[index] / pixel_count - means[index] * means[index]) ** 0.5
            for index in range(3)
        ]
    else:
        means = [0.0, 0.0, 0.0]
        spreads = [0.0, 0.0, 0.0]

    for path, _ in records:
        file_hash = sha256_file(path)
        if file_hash in hashes:
            duplicates.append({"first": str(hashes[file_hash]), "duplicate": str(path)})
        else:
            hashes[file_hash] = path

    return {
        "all_files_checked": len(records),
        "color_sample_size": len(color_paths),
        "corrupt": corrupt,
        "wrong_size": wrong_size,
        "size_counts": {f"{width}x{height}": count for (width, height), count in size_counts.items()},
        "duplicates": duplicates,
        "rgb_mean": [float(value) for value in means],
        "rgb_spread": [float(value) for value in spreads],
    }


def save_split(records: list[tuple[Path, int]], project_root: Path, seed: int = 42) -> dict:
    by_label = defaultdict(list)
    for path, label in records:
        by_label[label].append(str(path.resolve()))
    rng = random.Random(seed)
    train_rows = []
    val_rows = []
    for label in sorted(by_label):
        paths = by_label[label]
        rng.shuffle(paths)
        val_count = max(1, round(len(paths) * 0.20))
        val_rows.extend((path, label) for path in paths[:val_count])
        train_rows.extend((path, label) for path in paths[val_count:])
    split_dir = project_root / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    write_split_csv(split_dir / "train.csv", train_rows)
    write_split_csv(split_dir / "val.csv", val_rows)
    overlap = {path for path, _ in train_rows}.intersection(path for path, _ in val_rows)
    if overlap:
        raise RuntimeError("Train and validation splits overlap")
    return {
        "seed": seed,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "train_class_counts": dict(sorted(Counter(label for _, label in train_rows).items())),
        "val_class_counts": dict(sorted(Counter(label for _, label in val_rows).items())),
    }


def write_split_csv(path: Path, rows: list[tuple[str, int]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "label"])
        writer.writerows(rows)


def save_sample_grid(records: list[tuple[Path, int]], output_path: Path) -> None:
    rng = random.Random(42)
    canvas = Image.new("RGB", (672, 672), "white")
    draw = ImageDraw.Draw(canvas)
    for class_index, class_name in enumerate(CLASS_NAMES):
        candidates = [path for path, label in records if label == class_index]
        path = rng.choice(candidates)
        with Image.open(path) as image:
            sample = image.convert("RGB").resize((224, 224), Image.Resampling.NEAREST)
        column = class_index % 3
        row = class_index // 3
        x = column * 224
        y = row * 224
        canvas.paste(sample, (x, y))
        draw.rectangle((x, y + 196, x + 224, y + 224), fill="white")
        draw.text((x + 8, y + 204), class_name, fill="black")
    canvas.save(output_path)


def save_class_plot(counts: dict[str, int], output_path: Path) -> None:
    canvas = Image.new("RGB", (900, 500), "white")
    draw = ImageDraw.Draw(canvas)
    names = list(counts)
    values = [counts[name] for name in names]
    max_value = max(values)
    left = 70
    bottom = 430
    chart_width = 760
    chart_height = 350
    bar_width = chart_width // len(names)
    for index, (name, value) in enumerate(zip(names, values)):
        height = round(chart_height * value / max_value)
        x = left + index * bar_width
        draw.rectangle((x + 8, bottom - height, x + bar_width - 8, bottom), fill="steelblue")
        draw.text((x + 15, bottom + 8), name, fill="black")
        draw.text((x + 8, bottom - height - 18), str(value), fill="black")
    canvas.save(output_path)


def find_test_directory(project_root: Path) -> list[tuple[Path, int]]:
    candidates = [
        project_root / "dataset" / "CRC-VAL-HE-7K",
        project_root / "CRC-VAL-HE-7K",
        project_root / "data" / "CRC-VAL-HE-7K",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            for root in [candidate, *[path for path in candidate.rglob("*") if path.is_dir()]]:
                if all((root / name).is_dir() for name in CLASS_NAMES):
                    records = discover_images(root)
                    if records:
                        return records
    return []


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--nct-root", type=Path, default=None)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    nct_root = (args.nct_root or project_root / "dataset").resolve()
    report_dir = project_root / "experiments" / "phase1"
    report_dir.mkdir(parents=True, exist_ok=True)

    records = discover_images(nct_root)
    counts = Counter(label for _, label in records)
    nct_counts = {CLASS_NAMES[index]: counts[index] for index in range(len(CLASS_NAMES))}
    if len(records) != 100_000:
        print(f"ERROR: expected 100000 NCT images, found {len(records)}", file=sys.stderr)

    quality = inspect_nct(records)
    split = save_split(records, project_root)
    save_class_plot(nct_counts, report_dir / "nct_class_counts.png")
    save_sample_grid(records, report_dir / "nct_samples.png")

    test_records = find_test_directory(project_root)
    test_status = {
        "dataset": "CRC-VAL-HE-7K",
        "found": bool(test_records),
        "count": len(test_records),
        "official_url": CRC_OFFICIAL_URL,
        "test_csv": "not_created",
        "reason": None if test_records else "CRC-VAL-HE-7K is missing from the workspace",
    }
    if test_records:
        test_rows = sorted((str(path.resolve()), label) for path, label in test_records)
        write_split_csv(project_root / "splits" / "test.csv", test_rows)
        test_status["test_csv"] = "splits/test.csv"
        test_status["reason"] = "Locked test list created"

    report = {
        "nct_file_count": len(records),
        "nct_class_counts": nct_counts,
        "nct_quality": quality,
        "split": split,
        "test": test_status,
        "license": "CC BY 4.0",
        "known_limit": "NCT-CRC-HE-100K has no patient IDs; train and validation may contain patches from the same slides.",
    }
    (report_dir / "phase1_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Phase 1 Data Report",
        "",
        "## NCT-CRC-HE-100K",
        f"- Image count: {len(records)}",
        f"- Split: train={split['train_count']}, validation={split['val_count']}, seed={split['seed']}",
        "",
        "## Class counts",
        "",
        "| Class | Count |",
        "|---|---:|",
    ]
    lines.extend(f"| {name} | {nct_counts[name]} |" for name in CLASS_NAMES)
    lines.extend([
        "",
        "## Files and image checks",
        f"- Corrupt files: {len(quality['corrupt'])}",
        f"- Wrong-size files: {len(quality['wrong_size'])}",
        f"- Duplicate files found in checked sample: {len(quality['duplicates'])}",
        f"- NCT files inspected: {quality['all_files_checked']} images",
        f"- NCT color sample size: {quality['color_sample_size']} images",
        f"- NCT RGB mean (0-255): {[round(value, 2) for value in quality['rgb_mean']]}",
        f"- NCT RGB spread (0-255): {[round(value, 2) for value in quality['rgb_spread']]}",
        "",
        "## CRC-VAL-HE-7K",
        f"- Status: {'FOUND' if test_records else 'MISSING'}",
        f"- Official download: {CRC_OFFICIAL_URL}",
        "",
        "The test CSV was not created because CRC-VAL-HE-7K is missing." if not test_records
        else "The test CSV was created and locked for Phase 4.",
        "",
        "## Limit",
        "NCT-CRC-HE-100K has no patient IDs. Patches from the same patient or slide can appear in both train and validation.",
        "",
    ])
    (report_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if len(records) == 100_000 and test_records else 2


if __name__ == "__main__":
    raise SystemExit(main())
