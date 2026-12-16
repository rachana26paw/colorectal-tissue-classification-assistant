"""PDF report exporter using fpdf2 with clean scientific layout and safe fallbacks."""

from __future__ import annotations

from io import BytesIO
from typing import Iterable

from PIL import Image

from src.knowledge.loader import CLASS_NAMES
from src.report.generator import format_assessment_status
from src.report.templates import AnalysisReportData

_UNICODE_REPLACEMENTS = {
    "\u00d7": "x",
    "\u2014": "-",
    "\u2013": "-",
    "\u00b7": "|",
    "\u03bc": "u",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2022": "-",
    "\u2026": "...",
    "\u00a0": " ",
}


def _pdf_safe(text: str) -> str:
    """Normalize text safely for core Latin-1 PDF fonts without raising encoding errors."""
    cleaned = str(text)
    for src, dst in _UNICODE_REPLACEMENTS.items():
        cleaned = cleaned.replace(src, dst)
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


def _image_to_png_stream(image: Image.Image, max_dim: int = 448) -> BytesIO:
    copy = image.convert("RGB").copy()
    copy.thumbnail((max_dim, max_dim))
    stream = BytesIO()
    copy.save(stream, format="PNG")
    stream.seek(0)
    return stream


def generate_pdf_bytes(
    report: AnalysisReportData,
    visual_images: dict[str, Image.Image] | None = None,
) -> tuple[bytes | None, str | None]:
    """Build a structured A4 PDF report via fpdf2. Returns (pdf_bytes, error_message)."""
    try:
        from fpdf import FPDF
        from fpdf.enums import XPos, YPos
    except Exception as exc:
        return None, f"PDF library fpdf2 is unavailable: {exc}"

    try:
        pdf = FPDF(orientation="P", unit="mm", format="A4")
        pdf.set_auto_page_break(auto=True, margin=16)
        pdf.set_margins(15, 14, 15)
        pdf.add_page()

        usable_w = pdf.w - pdf.l_margin - pdf.r_margin

        def section_title(title: str) -> None:
            pdf.ln(3)
            pdf.set_fill_color(238, 244, 246)
            pdf.set_text_color(13, 35, 44)
            pdf.set_font("Helvetica", "B", 10.5)
            pdf.cell(
                usable_w,
                7.2,
                _pdf_safe(f"  {title}"),
                fill=True,
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )
            pdf.ln(1.5)

        def kv_line(label: str, value: str) -> None:
            pdf.set_text_color(70, 86, 100)
            pdf.set_font("Helvetica", "B", 9)
            pdf.cell(46, 5.5, _pdf_safe(label), new_x=XPos.RIGHT, new_y=YPos.TOP)
            pdf.set_text_color(22, 30, 38)
            pdf.set_font("Helvetica", "", 9)
            pdf.multi_cell(usable_w - 46, 5.5, _pdf_safe(value), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        def bullet_lines(items: Iterable[str]) -> None:
            pdf.set_text_color(35, 46, 56)
            pdf.set_font("Helvetica", "", 8.8)
            for item in items:
                pdf.multi_cell(usable_w, 4.8, _pdf_safe(f"- {item}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        # Header banner
        pdf.set_fill_color(13, 20, 25)
        pdf.set_text_color(241, 245, 249)
        pdf.set_font("Helvetica", "B", 14)
        title_suffix = " [DEMO PREVIEW]" if report.is_demo_preview else ""
        pdf.cell(
            usable_w,
            11,
            _pdf_safe(f"  ColoVision - Colorectal Tissue Analysis Report{title_suffix}"),
            fill=True,
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.set_fill_color(20, 184, 166)
        pdf.cell(usable_w, 1.2, "", fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(2.5)

        # Top disclaimer notice
        pdf.set_draw_color(20, 184, 166)
        pdf.set_fill_color(245, 250, 250)
        pdf.set_text_color(25, 45, 52)
        pdf.set_font("Helvetica", "B", 8.8)
        pdf.multi_cell(
            usable_w,
            5.0,
            _pdf_safe(f"RESEARCH NOTICE: {report.disclaimer}"),
            border=1,
            fill=True,
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )

        # Metadata & Image
        section_title("1. Analysis Metadata & Uploaded Image")
        img = report.image
        kv_line("Analysis ID:", report.analysis_id)
        kv_line("Timestamp (UTC):", report.timestamp_utc)
        kv_line("Assessment Status:", format_assessment_status(report.assessment_status))
        kv_line("Model:", f"{report.model.model_name or 'Unavailable'} ({report.model.model_version or 'Unavailable'})")
        kv_line("Filename:", img.filename)
        kv_line("Dimensions / Mode:", f"{img.width} x {img.height} px | {img.original_mode}" + (" -> RGB" if img.converted_to_rgb else ""))
        kv_line("File Size / SHA-256:", f"{img.file_size_bytes / 1024:.1f} KB | {img.sha256[:24]}...")
        mode_desc = img.analysis_mode
        if img.patch_count > 1:
            mode_desc += f" ({img.grid_rows}x{img.grid_cols} grid, {img.patch_count} patches)"
        kv_line("Image Processing:", mode_desc)
        if img.quality_warnings:
            kv_line("Quality Checks:", "; ".join(img.quality_warnings))

        # Part 1: Model Observations
        section_title("2. Model Observations (Automated Research Output)")
        cal_text = "calibrated" if report.threshold_calibrated else "provisional, uncalibrated"
        if not report.model.available:
            kv_line("Model Status:", f"Unavailable - {report.model.unavailable_reason or 'No trained model registered.'}")
            kv_line("Predicted Category:", "Unavailable")
            kv_line("Confidence Cutoff:", f"{report.confidence_threshold:.2f} ({cal_text})")
        else:
            if report.assessment_status == "unable_to_assess":
                kv_line("Outcome:", "Unable to assess")
                if report.unable_to_assess_reasons:
                    kv_line("Gate Trigger(s):", "; ".join(report.unable_to_assess_reasons))
            pred_label = (
                f"{report.predicted_class_code} - {report.predicted_class_name or ''}"
                if report.predicted_class_code
                else "Unavailable"
            )
            kv_line("Top Model Class:", pred_label)
            conf_label = (
                f"{report.confidence * 100:.2f}% (cutoff {report.confidence_threshold:.2f}, {cal_text})"
                if report.confidence is not None
                else f"Unavailable (cutoff {report.confidence_threshold:.2f}, {cal_text})"
            )
            kv_line("Confidence:", conf_label)
            if report.inference_time_ms is not None:
                kv_line("Inference Time:", f"{report.inference_time_ms:.1f} ms")

        # Probabilities table
        pdf.ln(1)
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(30, 41, 59)
        pdf.cell(usable_w, 5.5, "Nine-Class Probabilities:", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        if report.probabilities:
            ordered = sorted(
                ((code, float(report.probabilities.get(code, 0.0))) for code in CLASS_NAMES),
                key=lambda item: item[1],
                reverse=True,
            )
            pdf.set_font("Courier", "", 8.5)
            for idx in range(0, len(ordered), 3):
                chunk = ordered[idx : idx + 3]
                row_text = "   |   ".join(f"{code:>4}: {prob * 100:5.2f}%" for code, prob in chunk)
                pdf.cell(usable_w, 5.0, _pdf_safe(row_text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        else:
            pdf.set_font("Helvetica", "I", 8.8)
            pdf.set_text_color(100, 116, 139)
            pdf.cell(usable_w, 5.0, "Unavailable (no trained classifier executed).", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        # Unusual patterns & visual explanations
        section_title("3. Unusual-Pattern Findings & Visual Explanations")
        up = report.unusual_patterns
        if up.status == "available":
            kv_line("Pattern Status:", "Unusual pattern flagged" if up.is_flagged else "Within reference threshold")
            if up.score is not None and up.threshold is not None:
                kv_line("Embedding Distance:", f"{up.score:.4f} (threshold {up.threshold:.4f})")
            if up.flagged_patch_count is not None and up.total_patches is not None:
                kv_line("Flagged Patches:", f"{up.flagged_patch_count} / {up.total_patches}")
        else:
            kv_line("Unusual Patterns:", f"Unavailable - {up.unavailable_reason or 'Detector unavailable.'}")

        exp = report.explanations
        kv_line("Patch Grid:", f"{'Available' if exp.patch_grid_available else 'Unavailable'} - {exp.patch_grid_note}")
        kv_line("Grad-CAM:", f"{'Available' if exp.gradcam_available else 'Unavailable'} - {exp.gradcam_note}")
        kv_line("Anomaly Heatmap:", f"{'Available' if exp.anomaly_heatmap_available else 'Unavailable'} - {exp.anomaly_heatmap_note}")
        kv_line("Similar Patches:", f"{'Available' if exp.similar_patches_available else 'Unavailable'} - {exp.similar_patches_note}")

        # Embed up to 3 genuine specimen/visual explanation thumbnails side-by-side when supplied
        if visual_images:
            selected = [(k, v) for k, v in visual_images.items() if isinstance(v, Image.Image)][:3]
            if selected:
                pdf.ln(2)
                if pdf.get_y() > 235:
                    pdf.add_page()
                thumb_w = min(54.0, (usable_w - 8.0 * (len(selected) - 1)) / len(selected))
                y_start = pdf.get_y()
                x_cursor = pdf.l_margin
                for caption, pil_img in selected:
                    stream = _image_to_png_stream(pil_img)
                    pdf.image(stream, x=x_cursor, y=y_start, w=thumb_w, h=thumb_w)
                    pdf.set_xy(x_cursor, y_start + thumb_w + 1.2)
                    pdf.set_font("Helvetica", "B", 8)
                    pdf.set_text_color(70, 86, 100)
                    pdf.cell(thumb_w, 4.5, _pdf_safe(caption), align="C")
                    x_cursor += thumb_w + 6.0
                pdf.set_y(y_start + thumb_w + 7.5)

        # Part 2: Established Tissue Facts (Knowledge Base)
        section_title("4. Established Tissue Facts (Curated Knowledge Base)")
        kb = report.knowledge
        if kb is not None and not kb.is_fallback:
            kv_line("Tissue Category:", f"{kb.code} - {kb.name}")
            kv_line("Verification:", kb.verification_label)
            kv_line("Definition:", kb.definition)
            kv_line("Main Cells:", kb.main_cells)
            kv_line("Microscopic Appearance:", kb.microscopic_appearance)
            kv_line("Function:", kb.function)
            kv_line("Relevance to Colon:", kb.relevance_to_colon)
            kv_line("Context / Non-Disease:", kb.disease_associations)
            if kb.sources:
                kv_line("Sources:", "; ".join(kb.sources))
        else:
            pdf.set_font("Helvetica", "I", 8.8)
            pdf.set_text_color(100, 116, 139)
            pdf.cell(
                usable_w,
                5.5,
                "Unavailable - no assessed tissue category or knowledge entry selected.",
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )

        # Limitations & Disclaimer
        section_title("5. Limitations & Mandatory Disclaimer")
        bullet_lines(report.limitations)
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(15, 23, 42)
        pdf.multi_cell(usable_w, 5.2, _pdf_safe(report.disclaimer), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        raw_output = pdf.output()
        return bytes(raw_output), None
    except Exception as exc:
        return None, f"Failed to generate PDF report: {exc}"
