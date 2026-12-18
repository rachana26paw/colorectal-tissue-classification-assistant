"""Check train/val/test split overlap for patient/slide ID leakage.

Extracts TCGA patient and slide IDs from image file paths in split CSVs
and reports overlaps between any pair of splits. Also analyzes within-split
patient repetition (relevant for patch-based datasets where one patient
contributes many patches). Outputs a JSON summary and a matplotlib chart.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TCGA_RE = re.compile(r"TCGA-[A-Z0-9]{6,}")


def extract_ids(path_str: str) -> tuple[str | None, str | None]:
    """Return (patient_id, slide_id) from a file path.

    TCGA barcodes in this dataset use a shortened format like
    TCGA-AAICEQFN (no internal dashes after TCGA-). The full match is
    used as both patient_id and slide_id since the barcode cannot be
    subdivided further without additional dash-separated segments.
    """
    m = TCGA_RE.search(path_str)
    if not m:
        return None, None
    tcga_id = m.group(0)
    return tcga_id, tcga_id


def load_split(csv_path: Path) -> list[dict[str, str | int]]:
    """Load a split CSV and return rows with extracted IDs."""
    rows: list[dict[str, str | int]] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            path_col = None
            for cand in ("path", "file_path", "rel_path", "filename"):
                if cand in row:
                    path_col = cand
                    break
            if path_col is None:
                continue
            pstr = str(row[path_col])
            patient, slide = extract_ids(pstr)
            rows.append({
                "path": pstr,
                "label": int(row.get("label", -1)),
                "patient_id": patient,
                "slide_id": slide,
            })
    return rows


def check_overlap(split_rows: dict[str, list[dict]]) -> dict:
    """Compute pairwise ID overlaps between splits."""
    split_names = list(split_rows.keys())
    results: dict = {
        "splits": {name: len(rows) for name, rows in split_rows.items()},
        "pairwise_overlap": {},
        "patient_leakage": {},
        "slide_leakage": {},
        "summary": {},
    }

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            pair_key = f"{a}_vs_{b}"

            rows_a, rows_b = split_rows[a], split_rows[b]
            patients_a = {r["patient_id"] for r in rows_a if r["patient_id"]}
            patients_b = {r["patient_id"] for r in rows_b if r["patient_id"]}
            slides_a = {r["slide_id"] for r in rows_a if r["slide_id"]}
            slides_b = {r["slide_id"] for r in rows_b if r["slide_id"]}

            patient_overlap = patients_a & patients_b
            slide_overlap = slides_a & slides_b

            results["pairwise_overlap"][pair_key] = {
                "patient_overlap_count": len(patient_overlap),
                "patient_overlap_ids": sorted(patient_overlap),
                "slide_overlap_count": len(slide_overlap),
                "slide_overlap_ids": sorted(slide_overlap),
                "a_unique_patients": len(patients_a),
                "b_unique_patients": len(patients_b),
                "a_unique_slides": len(slides_a),
                "b_unique_slides": len(slides_b),
            }

            results["patient_leakage"][pair_key] = len(patient_overlap)
            results["slide_leakage"][pair_key] = len(slide_overlap)

    total_pairs = len(results["pairwise_overlap"])
    total_patient_leak = sum(
        v["patient_overlap_count"] for v in results["pairwise_overlap"].values()
    )
    total_slide_leak = sum(
        v["slide_overlap_count"] for v in results["pairwise_overlap"].values()
    )
    results["summary"] = {
        "total_split_pairs_checked": total_pairs,
        "total_patient_leakage": total_patient_leak,
        "total_slide_leakage": total_slide_leak,
        "leakage_detected": total_patient_leak > 0 or total_slide_leak > 0,
    }
    return results


def within_split_patient_analysis(split_rows: dict[str, list[dict]]) -> dict:
    """For each split, count how many patients contribute >1 patch (repetition)."""
    analysis: dict = {}
    for name, rows in split_rows.items():
        patient_counter: Counter = Counter(
            r["patient_id"] for r in rows if r["patient_id"]
        )
        slide_counter: Counter = Counter(
            r["slide_id"] for r in rows if r["slide_id"]
        )
        multi_patch_patients = {p: c for p, c in patient_counter.items() if c > 1}
        multi_patch_slides = {s: c for s, c in slide_counter.items() if c > 1}
        analysis[name] = {
            "total_samples": len(rows),
            "unique_patients": len(patient_counter),
            "unique_slides": len(slide_counter),
            "patients_with_multiple_patches": len(multi_patch_patients),
            "max_patches_per_patient": max(patient_counter.values()) if patient_counter else 0,
            "top_patients": sorted(
                multi_patch_patients.items(), key=lambda x: -x[1]
            )[:10],
            "samples_per_patient_distribution": dict(
                sorted(Counter(patient_counter.values()).items())
            ),
        }
    return analysis


def plot_overlap(results: dict, within: dict, output_path: Path) -> None:
    """Draw a multi-panel chart: pairwise leakage + within-split patient stats."""
    pairs = list(results["pairwise_overlap"].keys())
    patient_counts = [results["pairwise_overlap"][p]["patient_overlap_count"] for p in pairs]
    slide_counts = [results["pairwise_overlap"][p]["slide_overlap_count"] for p in pairs]

    fig = plt.figure(figsize=(14, 6))
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)

    # Panel 1: Pairwise patient/slide overlap
    ax1 = fig.add_subplot(gs[0, 0])
    if pairs:
        x = range(len(pairs))
        width = 0.35
        ax1.bar([i - width / 2 for i in x], patient_counts, width,
                label="Patient overlap", color="#1f77b4")
        ax1.bar([i + width / 2 for i in x], slide_counts, width,
                label="Slide overlap", color="#ff7f0e")
        ax1.set_xticks(list(x))
        ax1.set_xticklabels(
            [p.replace("_vs_", " vs ") for p in pairs],
            rotation=15, ha="right", fontsize=8
        )
        ax1.set_ylabel("Overlapping IDs (count)")
        ax1.set_title("Cross-Split ID Leakage")
        ax1.legend(fontsize=8)
        ax1.grid(axis="y", alpha=0.3)
    else:
        ax1.text(0.5, 0.5, "Only one split available\nCannot check pairwise overlap",
                 ha="center", va="center", transform=ax1.transAxes, fontsize=10)
        ax1.set_title("Cross-Split ID Leakage")
        ax1.axis("off")

    # Panel 2: Aggregate leakage summary
    ax2 = fig.add_subplot(gs[0, 1])
    s = results["summary"]
    labels = ["Patient Leakage", "Slide Leakage"]
    values = [s["total_patient_leakage"], s["total_slide_leakage"]]
    colors = ["#d62728" if v > 0 else "#2ca02c" for v in values]
    bars = ax2.bar(labels, values, color=colors, width=0.5)
    ax2.set_ylabel("Total Overlapping IDs (all pairs)")
    ax2.set_title("Aggregate Leakage Summary")
    ax2.grid(axis="y", alpha=0.3)
    for bar, v in zip(bars, values):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1, str(v),
                 ha="center", va="bottom", fontsize=12, fontweight="bold")
    status = "LEAKAGE DETECTED" if s["leakage_detected"] else "NO LEAKAGE DETECTED"
    ax2.text(0.5, -0.32, status, transform=ax2.transAxes, ha="center", fontsize=11,
             color="#d62728" if s["leakage_detected"] else "#2ca02c", fontweight="bold")

    # Panel 3: Unique patients per split
    ax3 = fig.add_subplot(gs[0, 2])
    split_names = list(within.keys())
    unique_patients = [within[n]["unique_patients"] for n in split_names]
    total_samples = [within[n]["total_samples"] for n in split_names]
    x3 = range(len(split_names))
    ax3.bar([i - 0.2 for i in x3], unique_patients, 0.4, label="Unique Patients", color="#2ca02c")
    ax3.bar([i + 0.2 for i in x3], total_samples, 0.4, label="Total Samples", color="#1f77b4")
    ax3.set_xticks(list(x3))
    ax3.set_xticklabels(split_names, fontsize=9)
    ax3.set_ylabel("Count")
    ax3.set_title("Samples vs Unique Patients per Split")
    ax3.legend(fontsize=8)
    ax3.grid(axis="y", alpha=0.3)

    # Panel 4: Patients with multiple patches (repetition within split)
    ax4 = fig.add_subplot(gs[1, 0])
    multi_pat = [within[n]["patients_with_multiple_patches"] for n in split_names]
    ax4.bar(split_names, multi_pat, color="#ff7f0e", width=0.5)
    ax4.set_ylabel("Patients with >1 Patch")
    ax4.set_title("Within-Split Patient Repetition")
    ax4.grid(axis="y", alpha=0.3)
    for i, v in enumerate(multi_pat):
        ax4.text(i, v + 0.1, str(v), ha="center", va="bottom", fontsize=9)

    # Panel 5: Max patches per patient
    ax5 = fig.add_subplot(gs[1, 1])
    max_patch = [within[n]["max_patches_per_patient"] for n in split_names]
    ax5.bar(split_names, max_patch, color="#9467bd", width=0.5)
    ax5.set_ylabel("Max Patches from One Patient")
    ax5.set_title("Most Patches Contributed by a Single Patient")
    ax5.grid(axis="y", alpha=0.3)
    for i, v in enumerate(max_patch):
        ax5.text(i, v + 0.1, str(v), ha="center", va="bottom", fontsize=9)

    # Panel 6: Verdict box
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")
    verdict_lines = [
        "SPLIT OVERLAP VERDICT",
        "",
        f"Pairs checked: {s['total_split_pairs_checked']}",
        f"Patient leakage: {s['total_patient_leakage']}",
        f"Slide leakage:   {s['total_slide_leakage']}",
        "",
    ]
    if s["leakage_detected"]:
        verdict_lines.append("RESULT: LEAKAGE DETECTED")
        verdict_lines.append("Same patient/slide appears in multiple splits.")
        verdict_lines.append("Accuracy may be inflated.")
        color = "#d62728"
    elif s["total_split_pairs_checked"] == 0:
        verdict_lines.append("RESULT: CHECK NOT POSSIBLE")
        verdict_lines.append("Only one split CSV found (test.csv).")
        verdict_lines.append("train.csv / val.csv are missing.")
        color = "#ff7f0e"
    else:
        verdict_lines.append("RESULT: NO LEAKAGE DETECTED")
        verdict_lines.append("Train/val/test splits are disjoint by patient/slide ID.")
        color = "#2ca02c"
    verdict_lines.extend(["", "NOTE: NCT cohort has no patient/slide",
                          "IDs in filenames, so cross-split leakage",
                          "cannot be fully ruled out."])

    ax6.text(0.05, 0.95, "\n".join(verdict_lines), transform=ax6.transAxes,
             fontsize=10, va="top", fontfamily="monospace",
             bbox=dict(boxstyle="round", facecolor="#f8f9fa", edgecolor=color, linewidth=1.5))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_patient_distribution(within: dict, output_path: Path) -> None:
    """Draw a horizontal bar chart of top patients by patch count per split."""
    fig, axes = plt.subplots(1, len(within), figsize=(5 * len(within), 6))
    if len(within) == 1:
        axes = [axes]

    for ax, (name, data) in zip(axes, within.items()):
        top = data["top_patients"][:8]
        if not top:
            ax.text(0.5, 0.5, f"{name}: No TCGA IDs found",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_title(name)
            ax.axis("off")
            continue
        patients = [t[0] for t in top]
        counts = [t[1] for t in top]
        ax.barh(range(len(patients)), counts, color="#1f77b4")
        ax.set_yticks(range(len(patients)))
        ax.set_yticklabels([p.replace("TCGA-", "") for p in patients], fontsize=8)
        ax.set_xlabel("Patch Count")
        ax.set_title(f"{name} — Top Patients by Patch Count")
        ax.grid(axis="x", alpha=0.3)
        ax.invert_yaxis()

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check train/val/test split ID overlap")
    parser.add_argument("--splits-dir", type=Path, default=Path("dataset/splits"))
    parser.add_argument("--output-json", type=Path, default=Path("experiments/split_overlap_report.json"))
    parser.add_argument("--output-plot", type=Path, default=Path("experiments/split_overlap_plot.png"))
    parser.add_argument("--output-dist", type=Path, default=Path("experiments/patient_distribution_plot.png"))
    args = parser.parse_args()

    splits_dir: Path = args.splits_dir
    split_files = {"train": "train.csv", "val": "val.csv", "test": "test.csv"}

    split_rows: dict[str, list[dict]] = {}
    for name, fname in split_files.items():
        p = splits_dir / fname
        if p.is_file():
            split_rows[name] = load_split(p)
            print(f"Loaded {name}: {len(split_rows[name])} rows from {p}")
        else:
            print(f"SKIPPED {name}: {p} not found")

    if not split_rows:
        print("ERROR: No split CSVs found.")
        return 1

    within = within_split_patient_analysis(split_rows)

    if len(split_rows) < 2:
        results = {
            "splits": {k: len(v) for k, v in split_rows.items()},
            "pairwise_overlap": {},
            "patient_leakage": {},
            "slide_leakage": {},
            "within_split_analysis": within,
            "summary": {
                "total_split_pairs_checked": 0,
                "total_patient_leakage": 0,
                "total_slide_leakage": 0,
                "leakage_detected": False,
                "note": "Only one split available; pairwise overlap check not possible.",
            },
        }
    else:
        overlap = check_overlap(split_rows)
        overlap["within_split_analysis"] = within
        results = overlap

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nReport written to: {args.output_json}")

    plot_overlap(results, within, args.output_plot)
    print(f"Overlap plot written to: {args.output_plot}")

    plot_patient_distribution(within, args.output_dist)
    print(f"Patient distribution plot written to: {args.output_dist}")

    # Print summary
    s = results["summary"]
    print("\n=== OVERLAP SUMMARY ===")
    for k, v in s.items():
        print(f"  {k}: {v}")
    print("\n=== WITHIN-SPLIT PATIENT ANALYSIS ===")
    for name, data in within.items():
        print(f"\n  {name}:")
        print(f"    Total samples:       {data['total_samples']}")
        print(f"    Unique patients:     {data['unique_patients']}")
        print(f"    Unique slides:       {data['unique_slides']}")
        print(f"    Patients w/ >1 patch: {data['patients_with_multiple_patches']}")
        print(f"    Max patches/patient:  {data['max_patches_per_patient']}")
        if data["top_patients"]:
            print(f"    Top patients: {data['top_patients'][:3]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
