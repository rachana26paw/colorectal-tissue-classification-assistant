"""Report generator for ColoVision analysis results (PROJECT.md Section 11).

Uses fixed templates filled from model outputs and the tissue knowledge file.
Separates "model observation" from "established fact" in the text.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.knowledge.loader import get_knowledge


DISCLAIMER = (
    "This is a research and education prototype. It is not a diagnosis. "
    "A pathologist must review any finding."
)


def _format_probabilities(probabilities: dict[str, float]) -> str:
    lines = []
    for code, prob in sorted(probabilities.items(), key=lambda x: -x[1]):
        lines.append(f"  - {code}: {prob:.4f} ({prob * 100:.2f}%)")
    return "\n".join(lines)


def generate_report(
    *,
    image_name: str,
    predicted_class: str,
    confidence: float,
    probabilities: dict[str, float],
    model_name: str,
    model_version: str,
    anomaly_result: dict[str, Any] | None = None,
    gradcam_available: bool = False,
    knowledge_path: str | Path | None = None,
    run_id: str | None = None,
) -> str:
    """Generate a text report from analysis results.

    Parameters
    ----------
    image_name : str
        Name of the uploaded image.
    predicted_class : str
        Predicted class code (e.g. "TUM", "NORM").
    confidence : float
        Top-class probability (0-1).
    probabilities : dict[str, float]
        Class code -> probability for all 9 classes.
    model_name : str
        Name of the model used.
    model_version : str
        Version of the model used.
    anomaly_result : dict, optional
        Anomaly detection result with keys: flagged (bool), score (float),
        threshold (float), flagged_patches (list).
    gradcam_available : bool
        Whether Grad-CAM heatmap was generated.
    knowledge_path : str | Path, optional
        Path to tissue_knowledge.json.
    run_id : str, optional
        Saved run identifier.
    """
    knowledge = get_knowledge(predicted_class, knowledge_path) if knowledge_path else None

    lines: list[str] = []
    lines.append("# ColoVision Analysis Report")
    lines.append("")
    lines.append(f"**Generated:** {datetime.now(timezone.utc).isoformat()}")
    if run_id:
        lines.append(f"**Run ID:** {run_id}")
    lines.append(f"**Image:** {image_name}")
    lines.append(f"**Model:** {model_name} (version {model_version})")
    lines.append("")

    # --- Image summary ---
    lines.append("## Image Summary")
    lines.append("")
    lines.append(f"Uploaded image: {image_name}")
    lines.append("")

    # --- Model observation (separated from established fact) ---
    lines.append("## Model Observation")
    lines.append("")
    lines.append(f"**Predicted class:** {predicted_class}")
    lines.append(f"**Confidence:** {confidence:.4f} ({confidence * 100:.2f}%)")
    lines.append("")
    lines.append("**Class probabilities:**")
    lines.append(_format_probabilities(probabilities))
    lines.append("")

    # --- Established fact from knowledge file ---
    lines.append("## Tissue Facts (Established Knowledge)")
    lines.append("")
    if knowledge:
        lines.append(f"**Tissue:** {knowledge.get('name', predicted_class)}")
        lines.append(f"**Definition:** {knowledge.get('definition', 'Not available.')}")
        lines.append(f"**Main cells:** {knowledge.get('main_cells', 'Not available.')}")
        lines.append(f"**Microscopic appearance:** {knowledge.get('microscopic_appearance', 'Not available.')}")
        lines.append(f"**Function:** {knowledge.get('function', 'Not available.')}")
        lines.append(f"**Relevance to colon:** {knowledge.get('relevance_to_colon', 'Not available.')}")
        if knowledge.get("disease_associations"):
            lines.append(f"**Disease associations:** {knowledge['disease_associations']}")
        if knowledge.get("sources"):
            lines.append(f"**Sources:** {', '.join(knowledge['sources'])}")
    else:
        lines.append("*No knowledge entry available for this class.*")
    lines.append("")

    # --- Grad-CAM ---
    lines.append("## Visual Explanation")
    lines.append("")
    if gradcam_available:
        lines.append("Grad-CAM heatmap generated for the predicted class. Highlighted regions indicate")
        lines.append("the image areas most influential for the model's prediction.")
    else:
        lines.append("Grad-CAM not available for this model type.")
    lines.append("")

    # --- Anomaly result ---
    lines.append("## Unusual Pattern Detection")
    lines.append("")
    if anomaly_result:
        flagged = anomaly_result.get("flagged", False)
        score = anomaly_result.get("score", 0.0)
        threshold = anomaly_result.get("threshold", 0.0)
        lines.append(f"**Flagged:** {'Yes' if flagged else 'No'}")
        lines.append(f"**Anomaly score:** {score:.4f}")
        lines.append(f"**Threshold:** {threshold:.4f}")
        if anomaly_result.get("flagged_patches"):
            lines.append(f"**Flagged patches:** {len(anomaly_result['flagged_patches'])}")
            lines.append("  (see heatmap for locations)")
    else:
        lines.append("*Anomaly detection not run.*")
    lines.append("")

    # --- Limits ---
    lines.append("## Limits")
    lines.append("")
    lines.append("- The system does not name a disease and does not diagnose.")
    lines.append("- The term 'unusual pattern' is used; no diagnostic claim is made.")
    lines.append("- NCT-CRC-HE-100K has no patient IDs; validation metrics may be optimistic.")
    lines.append("- Validation scores may not reflect performance on new patients.")
    lines.append("")

    # --- Disclaimer ---
    lines.append("## Disclaimer")
    lines.append("")
    lines.append(DISCLAIMER)
    lines.append("")

    return "\n".join(lines)


def save_report(report_text: str, output_path: str | Path) -> Path:
    """Save report text to a file and return the path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report_text, encoding="utf-8")
    return output_path


def generate_json_report(
    *,
    run_id: str,
    image_name: str,
    image_hash: str,
    model_name: str,
    model_version: str,
    predicted_class: str,
    confidence: float,
    probabilities: dict[str, float],
    anomaly_result: dict[str, Any] | None = None,
    gradcam_available: bool = False,
    report_text: str | None = None,
) -> dict[str, Any]:
    """Generate a JSON-serializable report object for saving runs."""
    return {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "image_name": image_name,
        "image_hash": image_hash,
        "model_name": model_name,
        "model_version": model_version,
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": probabilities,
        "anomaly_result": anomaly_result,
        "gradcam_available": gradcam_available,
        "report_text": report_text,
        "disclaimer": DISCLAIMER,
    }