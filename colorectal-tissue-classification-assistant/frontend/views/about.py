"""About page — finalized scientific overview strictly aligned with PROJECT.md."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from frontend.components.icons import icon_img
from frontend.components.ui import (
    render_demo_banner,
    render_disclaimer_bar,
    render_html,
    render_topbar,
    status_pill_html,
)
from frontend.config import CANONICAL_MODELS, TISSUE_CLASSES
from frontend.services.frontend_bridge import fetch_knowledge_verification_counts
from frontend.state import check_api_online

_CLASS_DOT_TONE: dict[str, str] = {
    "ADI": "cv-dot-muted",
    "BACK": "cv-dot-muted",
    "DEB": "cv-dot-amber",
    "LYM": "cv-dot-he",
    "MUC": "cv-dot-mint",
    "MUS": "cv-dot-eosin",
    "NORM": "cv-dot-mint",
    "STR": "cv-dot-eosin",
    "TUM": "cv-dot-he",
}


def render(registered_models: list[dict[str, Any]]) -> None:
    render_topbar("about", len(registered_models))
    render_demo_banner()

    verified_count, total_kb = fetch_knowledge_verification_counts(api_online=check_api_online())
    kb_pill = (
        status_pill_html(f"{verified_count} / {total_kb} Verified", tone="mint")
        if verified_count == len(TISSUE_CLASSES)
        else status_pill_html(f"Knowledge: {verified_count} / {total_kb} Human-Verified", tone="amber")
    )

    # Row 1: Objective & Datasets
    top_left, top_right = st.columns([1.05, 1.0], gap="medium")
    with top_left:
        render_html(
            f"""
            <div class="cv-panel cv-enter">
                <div class="cv-panel-head">
                    <div class="cv-panel-title">
                        {icon_img("microscope", size=16, color="#14B8A6")}
                        <span>Project Objective</span>
                    </div>
                    {status_pill_html("9-Class H&E", tone="he")}
                </div>
                <p class="cv-panel-sub" style="margin-bottom:10px;">
                    Classify colorectal H&amp;E tissue images into nine fixed categories,
                    highlight unusual patch patterns in Path Foundation embedding space,
                    and generate structured research reports with model comparison.
                </p>
                <ul class="cv-bullet-list">
                    <li class="cv-bullet-item"><strong>Three model families:</strong> Path Foundation + classifier, Custom CNN, and pretrained ConvNeXt-Tiny.</li>
                    <li class="cv-bullet-item"><strong>Unusual patterns:</strong> Class-conditional cosine k-NN distance (never disease or cancer diagnosis).</li>
                    <li class="cv-bullet-item"><strong>Visual explanations:</strong> Grad-CAM on CNN models and top-3 similar training patches for Path Foundation.</li>
                </ul>
            </div>
            """
        )

    with top_right:
        render_html(
            f"""
            <div class="cv-panel cv-enter">
                <div class="cv-panel-head">
                    <div class="cv-panel-title">
                        {icon_img("database", size=16, color="#14B8A6")}
                        <span>Datasets</span>
                    </div>
                    <span class="cv-mono" style="font-size:11.5px;color:#A3B3C4;">224×224 px · 0.5 μm/px</span>
                </div>
                <div class="cv-dataset-grid">
                    <div class="cv-dataset-tile">
                        <div class="cv-telemetry-label">NCT-CRC-HE-100K</div>
                        <div class="cv-telemetry-value">100,000</div>
                        <div class="cv-telemetry-foot">80 / 20 stratified train &amp; val</div>
                    </div>
                    <div class="cv-dataset-tile">
                        <div class="cv-telemetry-label">CRC-VAL-HE-7K</div>
                        <div class="cv-telemetry-value">7,180</div>
                        <div class="cv-telemetry-foot">Locked final test · 50 patients</div>
                    </div>
                </div>
                <div class="cv-kv-row">
                    <span class="cv-kv-k">Archive source</span>
                    <span class="cv-kv-v">Zenodo 1214456 (CC BY 4.0)</span>
                </div>
                <div class="cv-kv-row">
                    <span class="cv-kv-k">Excluded dataset</span>
                    <span class="cv-kv-v">PathMNIST (28×28 too small)</span>
                </div>
            </div>
            """
        )

    render_html('<div class="cv-spacer-md"></div>')

    # Row 2: Nine Tissue Categories (exact PROJECT.md Section 3.1 taxonomy only)
    class_tiles = "".join(
        f'<div class="cv-class-tile">'
        f'<div class="cv-class-head">'
        f'<span class="cv-class-code"><span class="cv-dot {_CLASS_DOT_TONE.get(item.code, "cv-dot-muted")}" style="margin-right:0;"></span>{html.escape(item.code)}</span>'
        f'<span class="cv-class-idx">{item.index:02d}</span>'
        f"</div>"
        f'<div class="cv-class-name">{html.escape(item.name)}</div>'
        f"</div>"
        for item in TISSUE_CLASSES
    )
    render_html(
        f"""
        <div class="cv-panel cv-enter">
            <div class="cv-panel-head">
                <div class="cv-panel-title">
                    {icon_img("grid", size=15, color="#14B8A6")}
                    <span>Nine Colorectal Tissue Categories</span>
                </div>
                <div class="cv-inline-row" style="gap:8px;">
                    {kb_pill}
                    <span class="cv-mono" style="font-size:11px;color:#A3B3C4;">Fixed index 0–8</span>
                </div>
            </div>
            <div class="cv-class-grid">{class_tiles}</div>
        </div>
        """
    )

    render_html('<div class="cv-spacer-md"></div>')

    # Row 3: Five-Step Workflow
    steps = (
        ("01", "Upload", "Validate PNG, JPG, or TIF H&E input"),
        ("02", "Classify", "Compute 9-class probabilities"),
        ("03", "Pattern Score", "Flag unusual patches via k-NN distance"),
        ("04", "Explain", "Grad-CAM (CNNs) or top-3 similar patches"),
        ("05", "Report", "Structured summary, limits & PDF"),
    )
    step_cards = "".join(
        f'<div class="cv-step">'
        f'<div class="cv-step-num">STEP {num}</div>'
        f'<div class="cv-step-title">{title}</div>'
        f'<div class="cv-step-sub">{sub}</div>'
        f"</div>"
        for num, title, sub in steps
    )
    render_html(
        f"""
        <div class="cv-panel cv-enter">
            <div class="cv-panel-head">
                <div class="cv-panel-title">
                    {icon_img("layers", size=15, color="#14B8A6")}
                    <span>Project Workflow</span>
                </div>
            </div>
            <div class="cv-workflow">{step_cards}</div>
        </div>
        """
    )

    render_html('<div class="cv-spacer-md"></div>')

    # Row 4: Model Approaches & Stack | Research Limitations
    bot_left, bot_right = st.columns(2, gap="medium")
    with bot_left:
        models_rows = "".join(
            f'<div class="cv-kv-row">'
            f'<span class="cv-kv-k">{html.escape(m.display_name)}</span>'
            f'<span class="cv-kv-v">{html.escape(m.model_type)}</span>'
            f"</div>"
            for m in CANONICAL_MODELS
        )
        stack_pills = "".join(
            status_pill_html(tag, tone="muted")
            for tag in (
                "PyTorch & torchvision",
                "Path Foundation (TF isolated)",
                "scikit-learn",
                "FastAPI",
                "Streamlit",
                "Plotly",
                "SQLite",
                "fpdf2",
                "pytest",
            )
        )
        render_html(
            f"""
            <div class="cv-panel cv-enter">
                <div class="cv-panel-head">
                    <div class="cv-panel-title">
                        {icon_img("cpu", size=15, color="#14B8A6")}
                        <span>Model Approaches &amp; Tech Stack</span>
                    </div>
                </div>
                {models_rows}
                <div class="cv-chip-wrap">{stack_pills}</div>
            </div>
            """
        )

    with bot_right:
        limits = (
            ("No NCT patient IDs", "Train and validation splits may share slides; final scores come only from CRC-VAL-HE-7K."),
            ("Unusual pattern only", "Anomaly scoring measures embedding distance and never diagnoses disease or cancer."),
            ("Cancer-cohort source", "NCT normal-labeled patches come from cancer patients and may contain unseen changes."),
            ("Unable-to-assess gate", "Low confidence, non-tissue input, or predicted BACK refuse classification."),
            ("Privacy by default", "Saved runs store the SHA-256 image hash only unless the user explicitly consents."),
        )
        limit_items = "".join(
            f'<li class="cv-bullet-item"><strong>{title}:</strong> {desc}</li>'
            for title, desc in limits
        )
        render_html(
            f"""
            <div class="cv-panel cv-enter">
                <div class="cv-panel-head">
                    <div class="cv-panel-title">
                        {icon_img("shield", size=15, color="#F59E0B")}
                        <span>Research Limitations</span>
                    </div>
                </div>
                <ul class="cv-bullet-list">{limit_items}</ul>
            </div>
            """
        )

    render_disclaimer_bar()
