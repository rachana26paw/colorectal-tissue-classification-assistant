"""Analyze page — connected to FastAPI POST /analyze, GET /models & GET /knowledge/{code}."""

from __future__ import annotations

import hashlib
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
from frontend.config import (
    CONFIDENCE_THRESHOLD_CALIBRATED,
    MAX_UPLOAD_MB,
    SUPPORTED_IMAGE_FORMATS,
)
from frontend.services.frontend_bridge import (
    UiAnalyzeResult,
    fetch_knowledge_entry,
    fetch_models_payload,
    fetch_run_pdf_bytes,
    submit_analyze,
)
from frontend.state import (
    check_api_online,
    get_confidence_threshold,
    is_demo_mode,
)
from src.knowledge.loader import CLASS_NAMES, TissueKnowledgeEntry
from src.registry.run_history import SavedRunRecord, reconstruct_report_data
from src.report.generator import format_assessment_status
from src.report.pdf_export import generate_pdf_bytes

VIEWER_MODES = ("Original", "Patch Grid", "Anomaly Heatmap", "Grad-CAM", "Similar Patches")


def _probability_chart(probabilities: dict[str, float]):
    import plotly.graph_objects as go

    ordered = sorted(
        ((code, float(probabilities.get(code, 0.0))) for code in CLASS_NAMES),
        key=lambda item: item[1],
    )
    codes = [item[0] for item in ordered]
    values = [item[1] * 100.0 for item in ordered]
    colors = ["#14B8A6" if idx == len(ordered) - 1 else "#243544" for idx in range(len(ordered))]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=codes,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=11, color="#A3B3C4"),
            hovertemplate="<b>%{y}</b>: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        height=245,
        margin=dict(l=8, r=46, t=6, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            range=[0, 108],
            showgrid=True,
            gridcolor="rgba(24,35,45,0.7)",
            zeroline=False,
            ticksuffix="%",
            tickfont=dict(family="JetBrains Mono, monospace", size=10, color="#6C7E90"),
        ),
        yaxis=dict(
            showgrid=False,
            tickfont=dict(family="JetBrains Mono, monospace", size=11, color="#F1F5F9"),
        ),
        bargap=0.28,
    )
    return fig


def _render_knowledge_card(entry: TissueKnowledgeEntry, *, context_label: str) -> None:
    verify_tone = "mint" if entry.is_verified else ("red" if entry.is_fallback else "amber")
    sources_html = (
        "".join(
            f'<li class="cv-bullet-item" style="font-size:11.5px;padding:4px 0;">{html.escape(src)}</li>'
            for src in entry.sources
        )
        if entry.sources
        else '<li class="cv-bullet-item" style="font-size:11.5px;padding:4px 0;">No references listed.</li>'
    )
    render_html(
        f"""
        <div class="cv-panel cv-enter">
            <div class="cv-panel-head" style="margin-bottom:8px;">
                <div class="cv-panel-title">
                    {icon_img("file_text", size=15, color="#14B8A6")}
                    <span>{html.escape(entry.code)} — {html.escape(entry.name)}</span>
                </div>
                <div class="cv-inline-row" style="gap:6px;">
                    {status_pill_html(context_label, tone="he")}
                    {status_pill_html(entry.verification_label, tone=verify_tone)}
                </div>
            </div>
            <p class="cv-panel-sub" style="margin-bottom:10px;">{html.escape(entry.definition)}</p>
            <div class="cv-kv-row">
                <span class="cv-kv-k">Main cells</span>
                <span style="font-size:12px;color:#F1F5F9;text-align:right;max-width:68%;">{html.escape(entry.main_cells)}</span>
            </div>
            <div class="cv-kv-row">
                <span class="cv-kv-k">Microscopic view</span>
                <span style="font-size:12px;color:#F1F5F9;text-align:right;max-width:68%;">{html.escape(entry.microscopic_appearance)}</span>
            </div>
            <div class="cv-kv-row">
                <span class="cv-kv-k">Function</span>
                <span style="font-size:12px;color:#F1F5F9;text-align:right;max-width:68%;">{html.escape(entry.function)}</span>
            </div>
            <div class="cv-kv-row">
                <span class="cv-kv-k">Colon context</span>
                <span style="font-size:12px;color:#F1F5F9;text-align:right;max-width:68%;">{html.escape(entry.relevance_to_colon)}</span>
            </div>
            <div class="cv-kv-row">
                <span class="cv-kv-k">Non-disease note</span>
                <span style="font-size:12px;color:#A3B3C4;text-align:right;max-width:68%;">{html.escape(entry.disease_associations)}</span>
            </div>
            <div class="cv-model-foot">
                <strong>Sources</strong>
                <ul class="cv-bullet-list" style="margin-top:4px;">{sources_html}</ul>
            </div>
        </div>
        """
    )


def _select_active_mode(result: UiAnalyzeResult) -> str:
    current = st.session_state.get("analyze_viewer_mode", "Original")
    if current not in VIEWER_MODES or not result.viewer_modes_available.get(current, False):
        current = "Original"
        st.session_state["analyze_viewer_mode"] = current
    return current


def _all_versions_from_payload(models_payload: dict[str, Any]) -> list[dict[str, Any]]:
    versions: list[dict[str, Any]] = []
    for fam in models_payload.get("canonical", []):
        versions.extend(fam.get("versions", []))
    versions.extend(models_payload.get("extra_versions", []))
    return versions


def _pdf_from_ui_result(result: UiAnalyzeResult, *, api_online: bool) -> tuple[bytes | None, str | None]:
    if result.saved_run_id and api_online:
        pdf_bytes, err = fetch_run_pdf_bytes(result.saved_run_id, api_online=True)
        if pdf_bytes is not None:
            return pdf_bytes, None

    rep = result.report
    img = rep.get("image", {})
    mdl = rep.get("model", {})
    pred = rep.get("prediction", {})
    up = rep.get("unusual_patterns", {})
    synthetic_rec = SavedRunRecord(
        run_id=result.analysis_id,
        timestamp_utc=result.timestamp_utc,
        image_sha256=str(img.get("sha256", "")),
        image_filename=str(img.get("filename", "specimen")),
        image_width=int(img.get("width", 0)),
        image_height=int(img.get("height", 0)),
        stored_image_path=None,
        model_name=mdl.get("model_name"),
        model_version=mdl.get("model_version"),
        assessment_status=result.assessment_status,
        predicted_class=pred.get("predicted_class_code"),
        confidence=pred.get("confidence"),
        probabilities=pred.get("probabilities"),
        anomaly_status=str(up.get("status", "unavailable")),
        anomaly_flagged=up.get("is_flagged"),
        flagged_patch_count=up.get("flagged_patch_count"),
        inference_time_ms=pred.get("inference_time_ms"),
        report_markdown=result.markdown_report,
        report_json=rep,
        is_demo_preview=bool(rep.get("is_demo_preview", False)),
    )
    report_data = reconstruct_report_data(synthetic_rec)
    visuals: dict[str, Any] = {}
    if result.original_image is not None:
        visuals["Original Specimen"] = result.original_image
    if result.patch_grid_image is not None:
        visuals["Patch Grid"] = result.patch_grid_image
    if result.gradcam_image is not None:
        visuals["Grad-CAM"] = result.gradcam_image
    elif result.anomaly_heatmap_image is not None:
        visuals["Anomaly Heatmap"] = result.anomaly_heatmap_image
    return generate_pdf_bytes(report_data, visual_images=visuals)


def render(registered_models: list[dict[str, Any]]) -> None:
    render_topbar("analyze", len(registered_models))
    render_demo_banner()

    api_online = check_api_online()
    models_payload, _ = fetch_models_payload(api_online=api_online)
    all_versions = _all_versions_from_payload(models_payload)
    cal_text = "Calibrated" if CONFIDENCE_THRESHOLD_CALIBRATED else "Uncalibrated"

    left_col, right_col = st.columns([1.62, 1.0], gap="large")

    selected_model_name: str | None = None
    selected_model_version: str | None = None
    with right_col:
        with st.container(border=True):
            render_html(
                f"""
                <div class="cv-panel-head" style="margin-bottom:8px;">
                    <div class="cv-panel-title">
                        {icon_img("sliders", size=15, color="#14B8A6")}
                        <span>Analysis Configuration</span>
                    </div>
                </div>
                """
            )

            if all_versions:
                labels = [
                    f"{v['model_name']} ({v['version']})"
                    + ("" if v["lifecycle"]["available_for_inference"] else " · Unavailable")
                    for v in all_versions
                ]
                chosen_label = st.selectbox("Model", options=labels, key="analyze_model_select")
                chosen_ver = all_versions[labels.index(chosen_label)]
                selected_model_name = chosen_ver["model_name"]
                selected_model_version = chosen_ver["version"]
                if not chosen_ver["lifecycle"]["available_for_inference"] and chosen_ver["lifecycle"].get("unavailable_reason"):
                    render_html(
                        f'<div style="font-size:11.5px;color:#FBBF24;margin:-4px 0 8px 0;">'
                        f'{html.escape(str(chosen_ver["lifecycle"]["unavailable_reason"]))}</div>'
                    )
            else:
                st.selectbox(
                    "Model",
                    options=["No trained models registered"],
                    disabled=True,
                    key="analyze_model_select_empty",
                )

            threshold = st.slider(
                f"Unable-to-assess cutoff ({cal_text})",
                min_value=0.30,
                max_value=0.95,
                value=float(get_confidence_threshold()),
                step=0.05,
                key="analyze_cutoff_slider",
                help="Provisional uncalibrated threshold (PROJECT.md Section 14). Predictions below this cutoff trigger 'Unable to assess'.",
            )
            st.session_state["confidence_threshold"] = float(threshold)

            api_text = "Online" if api_online else "Offline"
            api_dot = "cv-dot-mint" if api_online else "cv-dot-muted"
            render_html(
                f"""
                <div class="cv-kv-row" style="margin-top:4px;">
                    <span class="cv-kv-k">Backend API</span>
                    <span class="cv-kv-v"><span class="cv-dot {api_dot}"></span>{api_text}</span>
                </div>
                <div class="cv-kv-row">
                    <span class="cv-kv-k">Cutoff status</span>
                    <span class="cv-kv-v">{threshold:.2f} · {cal_text}</span>
                </div>
                <div class="cv-kv-row">
                    <span class="cv-kv-k">Storage policy</span>
                    <span class="cv-kv-v">SHA-256 hash only</span>
                </div>
                """
            )

    result: UiAnalyzeResult | None = None
    upload_error: str | None = None
    raw_upload_bytes: bytes | None = None
    uploaded_name: str | None = None

    with left_col:
        with st.container(border=True):
            uploaded = st.file_uploader(
                "Upload H&E colorectal tissue image",
                type=list(SUPPORTED_IMAGE_FORMATS),
                key="analyze_file_uploader",
                label_visibility="collapsed",
                help=f"Accepted formats: PNG, JPG, TIF (max {MAX_UPLOAD_MB} MB).",
            )

            if uploaded is not None:
                raw_upload_bytes = uploaded.getvalue()
                uploaded_name = uploaded.name
                digest = hashlib.sha256(raw_upload_bytes).hexdigest() if raw_upload_bytes else "empty"
                cache_key = (
                    digest,
                    uploaded_name,
                    selected_model_name,
                    selected_model_version,
                    round(threshold, 4),
                    is_demo_mode(),
                    api_online,
                )
                if st.session_state.get("analyze_cache_key") != cache_key:
                    with st.spinner("Validating specimen and running available analysis..."):
                        result, upload_error = submit_analyze(
                            uploaded_name,
                            raw_upload_bytes,
                            model_name=selected_model_name,
                            model_version=selected_model_version,
                            confidence_threshold=threshold,
                            save_to_history=False,
                            store_image_consent=False,
                            demo_mode=is_demo_mode(),
                            api_online=api_online,
                        )
                    st.session_state["analyze_cache_key"] = cache_key
                    st.session_state["analyze_result"] = result
                    st.session_state["analyze_error"] = upload_error
                    st.session_state["analyze_viewer_mode"] = "Original"
                else:
                    result = st.session_state.get("analyze_result")
                    upload_error = st.session_state.get("analyze_error")

            img_info = result.report.get("image", {}) if result else {}
            dim_label = (
                f"{img_info.get('width', 0)}×{img_info.get('height', 0)} px"
                if result is not None
                else f"PNG · JPG · TIF · max {MAX_UPLOAD_MB} MB"
            )
            render_html(
                f"""
                <div class="cv-panel-head" style="margin-top:6px;">
                    <div class="cv-panel-title">
                        {icon_img("microscope", size=16, color="#14B8A6")}
                        <span>Slide Specimen Canvas</span>
                    </div>
                    <span class="cv-mono" style="font-size:11.5px;color:#A3B3C4;">{html.escape(dim_label)}</span>
                </div>
                """
            )

            if upload_error:
                render_html(
                    f"""
                    <div class="cv-slide-stage" style="min-height:200px;border-color:rgba(239,68,68,0.40);">
                        {status_pill_html("Validation Error", tone="red")}
                        <div class="cv-stage-title">{html.escape(upload_error)}</div>
                    </div>
                    """
                )
            elif result is not None and result.original_image is not None:
                active_mode = _select_active_mode(result)
                display_img = result.original_image
                if active_mode == "Patch Grid" and result.patch_grid_image is not None:
                    display_img = result.patch_grid_image
                elif active_mode == "Grad-CAM" and result.gradcam_image is not None:
                    display_img = result.gradcam_image
                elif active_mode == "Anomaly Heatmap" and result.anomaly_heatmap_image is not None:
                    display_img = result.anomaly_heatmap_image

                st.image(display_img, use_container_width=True)

                analysis_mode = str(img_info.get("analysis_mode", "single_patch_224"))
                mode_label = (
                    f"{img_info.get('grid_rows', 0)}×{img_info.get('grid_cols', 0)} grid ({img_info.get('patch_count', 0)} patches)"
                    if analysis_mode == "whole_image_and_patch_grid"
                    else ("Native 224×224 patch" if analysis_mode == "single_patch_224" else "Whole-image resize")
                )
                file_kb = float(img_info.get("file_size_bytes", 0)) / 1024.0
                render_html(
                    f"""
                    <div class="cv-specimen-meta">
                        <span class="cv-mono">{html.escape(str(img_info.get('filename', 'specimen')))}</span>
                        <span class="cv-mono">{img_info.get('width', 0)}×{img_info.get('height', 0)} px · {html.escape(str(img_info.get('original_mode', 'RGB')))} · {file_kb:.1f} KB</span>
                        <span>{html.escape(mode_label)}</span>
                    </div>
                    """
                )

                mode_cols = st.columns(len(VIEWER_MODES), gap="small")
                for col, mode in zip(mode_cols, VIEWER_MODES):
                    is_avail = result.viewer_modes_available.get(mode, False)
                    is_active = mode == active_mode
                    with col:
                        if st.button(
                            mode,
                            key=f"viewer_mode_{mode}",
                            type="primary" if is_active else "secondary",
                            disabled=not is_avail,
                            use_container_width=True,
                            help=result.viewer_mode_notes.get(mode, ""),
                        ):
                            st.session_state["analyze_viewer_mode"] = mode
                            st.rerun()

                active_note = result.viewer_mode_notes.get(active_mode, "")
                if active_note:
                    render_html(
                        f'<div style="font-size:11.5px;color:#A3B3C4;margin-top:6px;">'
                        f'<strong>{html.escape(active_mode)}:</strong> {html.escape(active_note)}</div>'
                    )
            else:
                render_html(
                    f"""
                    <div class="cv-slide-stage cv-enter">
                        <span class="cv-reticle-tl"></span>
                        <span class="cv-reticle-tr"></span>
                        <span class="cv-reticle-bl"></span>
                        <span class="cv-reticle-br"></span>
                        <div class="cv-stage-icon">{icon_img("upload", size=19, color="#2DD4BF")}</div>
                        <div class="cv-stage-title">Load an H&amp;E Colorectal Tissue Specimen</div>
                        <div class="cv-stage-hint">
                            Upload a <span class="cv-mono">PNG</span>, <span class="cv-mono">JPG</span>, or <span class="cv-mono">TIF</span>
                            image (limit <span class="cv-mono">{MAX_UPLOAD_MB} MB</span>). Images larger than 224×224 generate both whole-image and patch-grid views.
                        </div>
                        <span class="cv-stage-scale">0.5 μm/px reference</span>
                    </div>
                    <div class="cv-layer-bar">
                        <span class="cv-layer-item cv-layer-disabled">Original</span>
                        <span class="cv-layer-item cv-layer-disabled">Patch Grid</span>
                        <span class="cv-layer-item cv-layer-disabled">Anomaly Heatmap</span>
                        <span class="cv-layer-item cv-layer-disabled">Grad-CAM</span>
                        <span class="cv-layer-item cv-layer-disabled">Similar Patches</span>
                    </div>
                    """
                )

        pred_info = result.report.get("prediction", {}) if result else {}
        if result is not None and pred_info.get("probabilities"):
            render_html('<div class="cv-spacer-sm"></div>')
            with st.container(border=True):
                render_html(
                    f"""
                    <div class="cv-panel-head" style="margin-bottom:4px;">
                        <div class="cv-panel-title">
                            {icon_img("layers", size=15, color="#14B8A6")}
                            <span>Nine-Class Probabilities</span>
                        </div>
                        <span class="cv-mono" style="font-size:11px;color:#A3B3C4;">{html.escape(str(result.report.get('model', {}).get('model_name') or ''))}</span>
                    </div>
                    """
                )
                st.plotly_chart(
                    _probability_chart(pred_info["probabilities"]),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )

        render_html('<div class="cv-spacer-sm"></div>')
        kb_payload = result.report.get("knowledge") if result else None
        if kb_payload and not kb_payload.get("is_fallback"):
            matched_entry = fetch_knowledge_entry(str(kb_payload["code"]), api_online=api_online)
            _render_knowledge_card(matched_entry, context_label="Matched Class Reference")
        else:
            with st.container(border=True):
                render_html(
                    f"""
                    <div class="cv-panel-head" style="margin-bottom:6px;">
                        <div class="cv-panel-title">
                            {icon_img("file_text", size=15, color="#14B8A6")}
                            <span>Tissue Reference Library (9 Classes)</span>
                        </div>
                        {status_pill_html("Reference Only · Not a Prediction", tone="muted")}
                    </div>
                    """
                )
                chosen_code = st.selectbox(
                    "Inspect curated histology reference",
                    options=list(CLASS_NAMES),
                    index=6,
                    key="analyze_kb_browser",
                    label_visibility="collapsed",
                )
                entry = fetch_knowledge_entry(chosen_code, api_online=api_online)
            render_html('<div class="cv-spacer-sm"></div>')
            _render_knowledge_card(entry, context_label="Reference Lookup")

    with right_col:
        render_html('<div class="cv-spacer-sm"></div>')

        if result is None:
            slot_badge = (
                status_pill_html("DEMO", tone="amber")
                if is_demo_mode()
                else '<span class="cv-mono" style="font-size:11px;color:#6C7E90;">Awaiting upload</span>'
            )
            render_html(
                f"""
                <div class="cv-panel cv-enter">
                    <div class="cv-panel-head">
                        <div class="cv-panel-title">
                            {icon_img("layers", size=15, color="#14B8A6")}
                            <span>Analysis Readout</span>
                        </div>
                        {slot_badge}
                    </div>
                    <div class="cv-kv-row"><span class="cv-kv-k">Assessment status</span><span class="cv-kv-v">—</span></div>
                    <div class="cv-kv-row"><span class="cv-kv-k">Predicted tissue</span><span class="cv-kv-v">—</span></div>
                    <div class="cv-kv-row"><span class="cv-kv-k">Top confidence</span><span class="cv-kv-v">—</span></div>
                    <div class="cv-kv-row"><span class="cv-kv-k">Unusual patterns</span><span class="cv-kv-v">—</span></div>
                    <div class="cv-kv-row"><span class="cv-kv-k">Report &amp; PDF</span><span class="cv-kv-v">Available after upload</span></div>
                </div>
                """
            )
        else:
            rep = result.report
            mdl = rep.get("model", {})
            pred = rep.get("prediction", {})
            up = rep.get("unusual_patterns", {})
            img_meta = rep.get("image", {})
            status_tone = {
                "assessed": "mint",
                "unable_to_assess": "amber",
                "model_unavailable": "muted",
            }.get(result.assessment_status, "muted")

            reasons_html = ""
            reasons = rep.get("unable_to_assess_reasons", [])
            if reasons:
                items = "".join(
                    f'<li class="cv-bullet-item" style="color:#FDE68A;font-size:12px;">{html.escape(str(r))}</li>'
                    for r in reasons
                )
                reasons_html = f'<ul class="cv-bullet-list" style="margin-bottom:8px;">{items}</ul>'
            elif not mdl.get("available") and mdl.get("unavailable_reason"):
                reasons_html = (
                    f'<div style="font-size:12px;color:#A3B3C4;margin-bottom:8px;">'
                    f'{html.escape(str(mdl["unavailable_reason"]))}</div>'
                )

            pred_text = (
                f"{pred['predicted_class_code']} ({pred.get('predicted_class_name', '')})"
                if pred.get("predicted_class_code")
                else "Unavailable"
            )
            conf_text = f"{float(pred['confidence']) * 100:.1f}%" if pred.get("confidence") is not None else "Unavailable"
            up_text = (
                ("Unusual pattern flagged" if up.get("is_flagged") else "Within threshold")
                if up.get("status") == "available"
                else "Unavailable"
            )
            patch_text = (
                f"{img_meta.get('patch_count', 0)} tiles ({img_meta.get('grid_rows', 0)}×{img_meta.get('grid_cols', 0)})"
                if img_meta.get("analysis_mode") == "whole_image_and_patch_grid"
                else "Single patch"
            )
            via_label = "FastAPI HTTP" if result.via_api else "Local fallback"

            render_html(
                f"""
                <div class="cv-panel cv-enter">
                    <div class="cv-panel-head">
                        <div class="cv-panel-title">
                            {icon_img("layers", size=15, color="#14B8A6")}
                            <span>Analysis Readout</span>
                        </div>
                        {status_pill_html(format_assessment_status(result.assessment_status), tone=status_tone, dot=True)}
                    </div>
                    {reasons_html}
                    <div class="cv-kv-row"><span class="cv-kv-k">Analysis ID</span><span class="cv-kv-v">{html.escape(result.analysis_id)}</span></div>
                    <div class="cv-kv-row"><span class="cv-kv-k">Predicted tissue</span><span class="cv-kv-v">{html.escape(pred_text)}</span></div>
                    <div class="cv-kv-row"><span class="cv-kv-k">Confidence</span><span class="cv-kv-v">{html.escape(conf_text)}</span></div>
                    <div class="cv-kv-row"><span class="cv-kv-k">Unusual patterns</span><span class="cv-kv-v">{html.escape(up_text)}</span></div>
                    <div class="cv-kv-row"><span class="cv-kv-k">Patch workflow</span><span class="cv-kv-v">{html.escape(patch_text)}</span></div>
                    <div class="cv-kv-row"><span class="cv-kv-k">Execution path</span><span class="cv-kv-v">{via_label}</span></div>
                    <div class="cv-kv-row"><span class="cv-kv-k">Image SHA-256</span><span class="cv-kv-v">{html.escape(str(img_meta.get('sha256', ''))[:16])}…</span></div>
                </div>
                """
            )

            render_html('<div class="cv-spacer-sm"></div>')

            with st.container(border=True):
                render_html(
                    f"""
                    <div class="cv-panel-head" style="margin-bottom:8px;">
                        <div class="cv-panel-title">
                            {icon_img("file_text", size=15, color="#14B8A6")}
                            <span>Report &amp; PDF Export</span>
                        </div>
                        {status_pill_html("Ready", tone="mint")}
                    </div>
                    """
                )

                pdf_bytes, pdf_error = _pdf_from_ui_result(result, api_online=api_online)
                if pdf_bytes is not None:
                    st.download_button(
                        "Download PDF Report",
                        data=pdf_bytes,
                        file_name=f"colovision_{result.analysis_id}.pdf",
                        mime="application/pdf",
                        type="primary",
                        use_container_width=True,
                        key="analyze_download_pdf",
                    )
                else:
                    render_html(
                        f'<div style="font-size:12px;color:#F87171;margin-bottom:8px;">'
                        f'{html.escape(pdf_error or "PDF export failed.")}</div>'
                    )
                    st.download_button(
                        "Download Markdown Report (Fallback)",
                        data=result.markdown_report.encode("utf-8"),
                        file_name=f"colovision_{result.analysis_id}.md",
                        mime="text/markdown",
                        use_container_width=True,
                        key="analyze_download_md_fallback",
                    )

                with st.expander("Preview Structured Report", expanded=False):
                    st.markdown(result.markdown_report)

                render_html('<div class="cv-spacer-sm"></div>')
                consent_store_img = st.checkbox(
                    "Also save uploaded image copy (off by default — SHA-256 hash only)",
                    value=False,
                    key=f"analyze_store_img_{result.analysis_id}",
                )
                if st.button(
                    "Save Run to History",
                    key=f"analyze_save_run_{result.analysis_id}",
                    type="secondary",
                    use_container_width=True,
                ):
                    if raw_upload_bytes is not None and uploaded_name is not None:
                        saved_res, save_err = submit_analyze(
                            uploaded_name,
                            raw_upload_bytes,
                            model_name=selected_model_name,
                            model_version=selected_model_version,
                            confidence_threshold=threshold,
                            save_to_history=True,
                            store_image_consent=consent_store_img,
                            demo_mode=is_demo_mode(),
                            api_online=api_online,
                        )
                        if save_err or saved_res is None:
                            render_html(
                                f'<div style="font-size:12px;color:#F87171;margin-top:6px;">{html.escape(save_err or "Failed to save run.")}</div>'
                            )
                        else:
                            st.session_state["analyze_result"] = saved_res
                            msg = f"Saved run {saved_res.saved_run_id or saved_res.analysis_id} to History."
                            render_html(
                                f'<div style="font-size:12px;color:#2DD4BF;margin-top:6px;">{html.escape(msg)}</div>'
                            )

    render_disclaimer_bar()
