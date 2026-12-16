"""Fixed-template structured report generator (PROJECT.md Section 11)."""

from __future__ import annotations

from src.knowledge.loader import CLASS_NAMES
from src.report.templates import AnalysisReportData

_STATUS_LABELS = {
    "assessed": "Assessed",
    "unable_to_assess": "Unable to assess",
    "model_unavailable": "Model unavailable",
}


def format_assessment_status(status: str) -> str:
    return _STATUS_LABELS.get(status, status)


def render_markdown_report(report: AnalysisReportData) -> str:
    """Render a deterministic Markdown report separating Model Observations from Established Tissue Facts."""
    img = report.image
    mdl = report.model
    cal_note = "calibrated" if report.threshold_calibrated else "provisional, uncalibrated"
    demo_prefix = " [DEMO PREVIEW]" if report.is_demo_preview else ""

    lines: list[str] = [
        f"# ColoVision Tissue Analysis Report{demo_prefix}",
        "",
        f"> **Disclaimer:** {report.disclaimer}",
        "",
        "## Run Metadata",
        "",
        f"- **Analysis ID:** `{report.analysis_id}`",
        f"- **Timestamp (UTC):** `{report.timestamp_utc}`",
        f"- **Assessment Status:** **{format_assessment_status(report.assessment_status)}**",
        f"- **Model:** `{mdl.model_name or 'Unavailable'}` (`{mdl.model_version or 'Unavailable'}`)",
        "",
        "---",
        "",
        "## Part 1 — Model Observations",
        "",
        "### Image Summary",
        f"- **Filename:** `{img.filename}`",
        f"- **Dimensions:** `{img.width} x {img.height} px`",
        f"- **Color Mode:** `{img.original_mode}`" + (" (converted to RGB)" if img.converted_to_rgb else ""),
        f"- **File Size:** `{img.file_size_bytes / 1024:.1f} KB`",
        f"- **SHA-256 Hash:** `{img.sha256}`",
        f"- **Workflow Mode:** `{img.analysis_mode}`"
        + (f" ({img.grid_rows}x{img.grid_cols} grid, {img.patch_count} patches)" if img.patch_count > 1 else ""),
    ]

    if img.quality_warnings:
        lines.append("- **Quality Checks:** " + "; ".join(img.quality_warnings))

    lines.extend(["", "### Classification Summary"])
    if not mdl.available:
        lines.append(f"- **Status:** Unavailable — {mdl.unavailable_reason or 'No trained model registered.'}")
        lines.append("- **Predicted Tissue Category:** Unavailable")
        lines.append(f"- **Confidence Cutoff:** `{report.confidence_threshold:.2f}` ({cal_note})")
    else:
        if report.assessment_status == "unable_to_assess":
            lines.append("- **Assessment Outcome:** **Unable to assess**")
            if report.unable_to_assess_reasons:
                for reason in report.unable_to_assess_reasons:
                    lines.append(f"  - Reason: {reason}")
        if report.predicted_class_code:
            lines.append(
                f"- **Top Model Class:** `{report.predicted_class_code}` — {report.predicted_class_name or ''}"
            )
        else:
            lines.append("- **Top Model Class:** Unavailable")
        if report.confidence is not None:
            lines.append(
                f"- **Top Probability:** `{report.confidence * 100:.2f}%` "
                f"(cutoff `{report.confidence_threshold:.2f}`, {cal_note})"
            )
        else:
            lines.append(f"- **Top Probability:** Unavailable (cutoff `{report.confidence_threshold:.2f}`, {cal_note})")
        if report.inference_time_ms is not None:
            lines.append(f"- **Inference Time:** `{report.inference_time_ms:.1f} ms`")

    lines.extend(["", "### Nine-Class Probabilities"])
    if report.probabilities:
        lines.append("| Class | Probability |")
        lines.append("|---|---:|")
        ordered = sorted(
            ((code, float(report.probabilities.get(code, 0.0))) for code in CLASS_NAMES),
            key=lambda item: item[1],
            reverse=True,
        )
        for code, prob in ordered:
            lines.append(f"| {code} | {prob * 100:.2f}% |")
    else:
        lines.append("Unavailable (no trained classifier executed).")

    lines.extend(["", "### Unusual-Pattern Analysis"])
    up = report.unusual_patterns
    if up.status == "available":
        flagged_text = "Unusual pattern flagged" if up.is_flagged else "Within reference threshold"
        lines.append(f"- **Pattern Status:** {flagged_text}")
        if up.score is not None and up.threshold is not None:
            lines.append(f"- **Cosine k-NN Distance:** `{up.score:.4f}` (threshold `{up.threshold:.4f}`)")
        if up.flagged_patch_count is not None and up.total_patches is not None:
            lines.append(f"- **Flagged Patches:** `{up.flagged_patch_count} / {up.total_patches}`")
        lines.append(
            "- *Note:* An unusual-pattern flag reflects distance from training reference embeddings and is not a diagnosis."
        )
    else:
        lines.append(f"- **Status:** Unavailable — {up.unavailable_reason or 'Anomaly detector not available.'}")

    lines.extend(["", "### Visual Explanations"])
    exp = report.explanations
    lines.append(f"- **Patch Grid:** {'Available' if exp.patch_grid_available else 'Unavailable'} — {exp.patch_grid_note}")
    lines.append(f"- **Grad-CAM:** {'Available' if exp.gradcam_available else 'Unavailable'} — {exp.gradcam_note}")
    lines.append(
        f"- **Anomaly Heatmap:** {'Available' if exp.anomaly_heatmap_available else 'Unavailable'} — {exp.anomaly_heatmap_note}"
    )
    lines.append(
        f"- **Similar Training Patches:** {'Available' if exp.similar_patches_available else 'Unavailable'} — {exp.similar_patches_note}"
    )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Part 2 — Established Tissue Facts (Knowledge Base)",
            "",
            "*The factual reference below comes solely from the curated tissue knowledge file and is separate from model observations.*",
            "",
        ]
    )
    kb = report.knowledge
    if kb is not None and not kb.is_fallback:
        lines.extend(
            [
                f"- **Tissue Category:** `{kb.code}` — {kb.name}",
                f"- **Verification Status:** {kb.verification_label}",
                f"- **Definition:** {kb.definition}",
                f"- **Main Cells:** {kb.main_cells}",
                f"- **Microscopic Appearance:** {kb.microscopic_appearance}",
                f"- **Function:** {kb.function}",
                f"- **Relevance to Colon:** {kb.relevance_to_colon}",
                f"- **Context & Distinction from Disease:** {kb.disease_associations}",
            ]
        )
        if kb.sources:
            lines.append("- **Sources:**")
            for src in kb.sources:
                lines.append(f"  - {src}")
    else:
        lines.append("Unavailable — no assessed tissue category or matching knowledge entry.")

    lines.extend(["", "---", "", "## Part 3 — Limitations & Research Notice", ""])
    for limit in report.limitations:
        lines.append(f"- {limit}")
    lines.extend(["", f"**Mandatory Notice:** {report.disclaimer}", ""])
    return "\n".join(lines)
