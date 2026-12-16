"""Compare page — connected to FastAPI GET /models and POST /compare."""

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
from frontend.config import MAX_UPLOAD_MB, SUPPORTED_IMAGE_FORMATS
from frontend.services.frontend_bridge import fetch_models_payload, submit_compare
from frontend.services.model_catalog import (
    extract_confusion_matrix,
    extract_latency_ms,
    extract_per_class,
    extract_scalar,
    format_bytes,
)
from frontend.state import check_api_online, get_confidence_threshold, is_demo_mode
from src.knowledge.loader import CLASS_NAMES
from src.report.generator import format_assessment_status

_MODEL_ACCENTS = ("cv-panel-accent-he", "cv-panel-accent-teal", "cv-panel-accent-eosin")


def _comparison_prob_chart(entries: list[dict[str, Any]]):
    import plotly.graph_objects as go

    palette = ("#818CF8", "#14B8A6", "#E879A9", "#38BDF8")
    fig = go.Figure()
    for idx, entry in enumerate(entries):
        probs = entry.get("probabilities")
        if not probs:
            continue
        fig.add_trace(
            go.Bar(
                name=f"{entry['model_name']} ({entry['version']})",
                x=list(CLASS_NAMES),
                y=[float(probs.get(code, 0.0)) * 100.0 for code in CLASS_NAMES],
                marker_color=palette[idx % len(palette)],
                hovertemplate="<b>%{x}</b>: %{y:.2f}%<extra>%{fullData.name}</extra>",
            )
        )
    fig.update_layout(
        barmode="group",
        height=265,
        margin=dict(l=10, r=10, t=12, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=11, color="#A3B3C4")),
        yaxis=dict(
            range=[0, 105],
            ticksuffix="%",
            gridcolor="rgba(24,35,45,0.7)",
            tickfont=dict(family="JetBrains Mono, monospace", size=10, color="#6C7E90"),
        ),
        xaxis=dict(tickfont=dict(family="JetBrains Mono, monospace", size=11, color="#F1F5F9")),
    )
    return fig


def _confusion_matrix_fig(matrix: list[list[int]], title: str):
    import plotly.graph_objects as go

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=list(CLASS_NAMES),
            y=list(CLASS_NAMES),
            colorscale=[[0.0, "#0A1015"], [0.4, "#134E4A"], [1.0, "#14B8A6"]],
            text=matrix,
            texttemplate="%{text}",
            textfont=dict(family="JetBrains Mono, monospace", size=10, color="#F1F5F9"),
            hovertemplate="True %{y} · Pred %{x}: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color="#F1F5F9")),
        height=340,
        margin=dict(l=20, r=10, t=36, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="Predicted", tickfont=dict(family="JetBrains Mono, monospace", size=10, color="#A3B3C4")),
        yaxis=dict(
            title="True",
            autorange="reversed",
            tickfont=dict(family="JetBrains Mono, monospace", size=10, color="#A3B3C4"),
        ),
    )
    return fig


def _fmt_metric(val: float | None, pct: bool = False) -> str:
    if val is None:
        return "Unavailable"
    return f"{val * 100:.2f}%" if pct else f"{val:.4f}"


def render(registered_models: list[dict[str, Any]]) -> None:
    render_topbar("compare", len(registered_models))
    render_demo_banner()

    api_online = check_api_online()
    models_payload, _ = fetch_models_payload(api_online=api_online)
    canonical_items = models_payload.get("canonical", [])
    extra_versions = models_payload.get("extra_versions", [])
    phase4_map = models_payload.get("phase4_benchmark", {})
    catalog_notes = models_payload.get("notes", [])

    all_versions = [v for fam in canonical_items for v in fam.get("versions", [])] + extra_versions
    ready_versions = [v for v in all_versions if v["lifecycle"]["available_for_inference"]]

    with st.container(border=True):
        render_html(
            f"""
            <div class="cv-panel-head" style="margin-bottom:8px;">
                <div class="cv-panel-title">
                    {icon_img("compare", size=16, color="#14B8A6")}
                    <span>Single-Image Multi-Model Comparison</span>
                </div>
                {status_pill_html(f"{len(ready_versions)} Model(s) Ready", tone="mint" if ready_versions else "muted", dot=True)}
            </div>
            <p class="cv-panel-sub" style="margin-bottom:10px;">
                Compare predictions on one tissue specimen to inspect agreement or disagreement.
                Single-image outputs never rank model quality — use the dataset evaluation benchmarks below.
            </p>
            """
        )

        u_col, m_col = st.columns([1.25, 1.0], gap="medium")
        with u_col:
            uploaded = st.file_uploader(
                "Upload H&E specimen to compare",
                type=list(SUPPORTED_IMAGE_FORMATS),
                key="compare_file_uploader",
                label_visibility="collapsed",
                help=f"Accepted formats: PNG, JPG, TIF (max {MAX_UPLOAD_MB} MB).",
            )
        with m_col:
            if ready_versions:
                cap_ids = [f"{v['model_name']}/{v['version']}" for v in ready_versions]
                selected_ids = st.multiselect(
                    "Models to compare",
                    options=cap_ids,
                    default=cap_ids,
                    key="compare_model_select",
                )
            else:
                st.multiselect(
                    "Models to compare",
                    options=["No trained models available for inference"],
                    default=[],
                    disabled=True,
                    key="compare_model_select_empty",
                )
                selected_ids = []

    comparison: dict[str, Any] | None = None
    upload_error: str | None = None
    if uploaded is not None:
        with st.spinner("Running selected models on specimen..."):
            comparison, upload_error = submit_compare(
                uploaded.name,
                uploaded.getvalue(),
                model_ids=selected_ids,
                confidence_threshold=get_confidence_threshold(),
                demo_mode=is_demo_mode(),
                api_online=api_online,
            )

    render_html('<div class="cv-spacer-sm"></div>')

    if upload_error:
        render_html(
            f'<div class="cv-demo-banner" style="border-color:rgba(239,68,68,0.4);background:rgba(239,68,68,0.1);color:#FCA5A5;">'
            f'{html.escape(upload_error)}</div>'
        )
    elif comparison is not None:
        tone_map = {"agree": "mint", "disagree": "amber", "single_model": "he", "no_predictions": "muted"}
        ag_status = str(comparison.get("agreement_status", "no_predictions"))
        render_html(
            f"""
            <div class="cv-agreement-bar cv-enter">
                <div class="cv-inline-row">
                    {icon_img("microscope", size=15, color="#14B8A6")}
                    <div>
                        <div style="font-size:13px;font-weight:600;color:#F1F5F9;">{html.escape(str(comparison['specimen_filename']))} ({comparison['specimen_width']}×{comparison['specimen_height']} px)</div>
                        <div style="font-size:11.5px;color:#A3B3C4;">{html.escape(str(comparison['agreement_label']))}</div>
                    </div>
                </div>
                {status_pill_html(ag_status.replace("_", " ").title(), tone=tone_map.get(ag_status, "muted"), dot=True)}
            </div>
            """
        )

    entries = comparison.get("entries", []) if comparison else []
    if entries:
        cols = st.columns(min(3, len(entries)), gap="medium")
        for idx, entry in enumerate(entries):
            col = cols[idx % len(cols)]
            accent_cls = _MODEL_ACCENTS[idx % len(_MODEL_ACCENTS)]
            if entry.get("error") or not entry.get("assessment_status"):
                pred_val = "Error"
                conf_val = "Unavailable"
                up_val = "Unavailable"
                lat_val = "Unavailable"
                pill = status_pill_html("Failed", tone="red", dot=True)
                note_html = f'<div style="font-size:11.5px;color:#FCA5A5;margin-top:6px;">{html.escape(str(entry.get("error") or "Unavailable"))}</div>'
            else:
                pred_val = (
                    f"{entry['predicted_class_code']} ({entry.get('predicted_class_name', '')})"
                    if entry.get("predicted_class_code")
                    else "Unavailable"
                )
                conf_val = f"{float(entry['confidence']) * 100:.1f}%" if entry.get("confidence") is not None else "Unavailable"
                up_val = (
                    ("Flagged" if entry.get("anomaly_flagged") else "Within threshold")
                    if entry.get("anomaly_status") == "available"
                    else "Unavailable"
                )
                lat_val = f"{float(entry['inference_time_ms']):.1f} ms" if entry.get("inference_time_ms") is not None else "Unavailable"
                st_str = str(entry["assessment_status"])
                st_tone = "mint" if st_str == "assessed" else ("amber" if st_str == "unable_to_assess" else "muted")
                pill = status_pill_html(format_assessment_status(st_str), tone=st_tone, dot=True)
                note_html = ""

            with col:
                render_html(
                    f"""
                    <div class="cv-panel {accent_cls} cv-enter">
                        <div class="cv-panel-head" style="margin-bottom:6px;">
                            <div class="cv-panel-title" style="font-size:13.5px;">{html.escape(str(entry['model_name']))} ({html.escape(str(entry['version']))})</div>
                            {pill}
                        </div>
                        <div class="cv-kv-row"><span class="cv-kv-k">Predicted class</span><span class="cv-kv-v">{html.escape(pred_val)}</span></div>
                        <div class="cv-kv-row"><span class="cv-kv-k">Confidence</span><span class="cv-kv-v">{html.escape(conf_val)}</span></div>
                        <div class="cv-kv-row"><span class="cv-kv-k">Unusual patterns</span><span class="cv-kv-v">{html.escape(up_val)}</span></div>
                        <div class="cv-kv-row"><span class="cv-kv-k">Inference time</span><span class="cv-kv-v">{html.escape(lat_val)}</span></div>
                        {note_html}
                    </div>
                    """
                )

        if any(e.get("probabilities") for e in entries):
            render_html('<div class="cv-spacer-sm"></div>')
            with st.container(border=True):
                render_html(
                    f"""
                    <div class="cv-panel-head" style="margin-bottom:4px;">
                        <div class="cv-panel-title">
                            {icon_img("layers", size=15, color="#14B8A6")}
                            <span>Single-Specimen Probability Comparison</span>
                        </div>
                    </div>
                    """
                )
                st.plotly_chart(_comparison_prob_chart(entries), use_container_width=True, config={"displayModeBar": False})
    else:
        cols = st.columns(3, gap="medium")
        for col, fam, accent_cls in zip(cols, canonical_items, _MODEL_ACCENTS):
            lc = fam["lifecycle"]
            latest = fam.get("latest")
            status_html = (
                status_pill_html(f"Ready · {latest['version']}", tone="mint", dot=True)
                if lc["available_for_inference"] and latest
                else '<span class="cv-mono" style="font-size:11px;color:#6C7E90;"><span class="cv-dot cv-dot-muted"></span>Unavailable</span>'
            )
            with col:
                render_html(
                    f"""
                    <div class="cv-panel {accent_cls} cv-enter">
                        <div class="cv-panel-head" style="margin-bottom:6px;">
                            <div class="cv-panel-title" style="font-size:13.5px;">{html.escape(str(fam['short_name']))}</div>
                            {status_html}
                        </div>
                        <div class="cv-panel-sub" style="margin-bottom:10px;font-size:12px;">{html.escape(str(fam['model_type']))}</div>
                        <div class="cv-kv-row"><span class="cv-kv-k">Predicted class</span><span class="cv-kv-v">—</span></div>
                        <div class="cv-kv-row"><span class="cv-kv-k">Confidence</span><span class="cv-kv-v">—</span></div>
                        <div class="cv-kv-row"><span class="cv-kv-k">Unusual patterns</span><span class="cv-kv-v">—</span></div>
                        <div class="cv-kv-row"><span class="cv-kv-k">Inference time</span><span class="cv-kv-v">—</span></div>
                    </div>
                    """
                )

    render_html('<div class="cv-spacer-md"></div>')
    evaluated_test = [v for v in all_versions if v["lifecycle"]["test_evaluated"]]
    evaluated_val = [v for v in all_versions if v["lifecycle"]["val_evaluated"]]

    for note in catalog_notes:
        render_html(f'<div style="font-size:12px;color:#FBBF24;margin-bottom:8px;">{html.escape(str(note))}</div>')

    render_html(
        f"""
        <div class="cv-panel-head" style="margin-bottom:8px;">
            <div class="cv-panel-title">
                {icon_img("grid", size=15, color="#14B8A6")}
                <span>Dataset-Level Evaluation Benchmarks (Fair Model Comparison)</span>
            </div>
            {status_pill_html("Test Set Evaluated" if (evaluated_test or phase4_map) else "CRC-VAL-HE-7K Locked", tone="mint" if (evaluated_test or phase4_map) else "amber")}
        </div>
        """
    )

    if evaluated_test or phase4_map:
        rows_html = []
        cm_candidates: list[tuple[str, list[list[int]]]] = []
        per_class_candidates: list[tuple[str, dict[str, dict[str, Any]]]] = []

        source_map = (
            phase4_map
            if phase4_map
            else {f"{v['model_name']}/{v['version']}": v["metrics_test"] for v in evaluated_test if v.get("metrics_test")}
        )
        for key, payload in source_map.items():
            acc = extract_scalar(payload, "accuracy")
            f1 = extract_scalar(payload, "macro_f1")
            ece = extract_scalar(payload, "ece")
            lat = extract_latency_ms(payload)
            wsize = payload.get("weight_size_bytes") if isinstance(payload, dict) else None
            rows_html.append(
                f'<div class="cv-bench-row">'
                f'<span class="cv-mono">{html.escape(str(key))}</span>'
                f'<span class="cv-mono">{_fmt_metric(acc, pct=True)}</span>'
                f'<span class="cv-mono">{_fmt_metric(f1)}</span>'
                f'<span class="cv-mono">{_fmt_metric(ece)}</span>'
                f'<span class="cv-mono">{f"{lat:.1f} ms" if lat is not None else "Unavailable"}</span>'
                f'<span class="cv-mono">{format_bytes(int(wsize)) if isinstance(wsize, (int, float)) else "Unavailable"}</span>'
                f"</div>"
            )
            cm = extract_confusion_matrix(payload)
            if cm:
                cm_candidates.append((str(key), cm))
            pc = extract_per_class(payload)
            if pc:
                per_class_candidates.append((str(key), pc))

        render_html(
            f"""
            <div class="cv-bench-head">
                <span>Model (Test Set)</span>
                <span>Accuracy</span>
                <span>Macro-F1</span>
                <span>ECE</span>
                <span>Latency</span>
                <span>Weight Size</span>
            </div>
            <div class="cv-panel" style="border-radius:0 0 10px 10px;padding:6px 16px;">
                {"".join(rows_html)}
            </div>
            """
        )

        if per_class_candidates:
            with st.expander("Per-Class Precision & Recall (Final Test Set)", expanded=False):
                for key, pc in per_class_candidates:
                    st.markdown(f"**{key}**")
                    table_rows = [
                        {
                            "Class": code,
                            "Precision": f"{float(pc[code]['precision']):.4f}" if code in pc and "precision" in pc[code] else "—",
                            "Recall": f"{float(pc[code]['recall']):.4f}" if code in pc and "recall" in pc[code] else "—",
                            "F1": f"{float(pc[code]['f1']):.4f}" if code in pc and "f1" in pc[code] else "—",
                            "Support": pc[code].get("support", "—") if code in pc else "—",
                        }
                        for code in CLASS_NAMES
                    ]
                    st.dataframe(table_rows, use_container_width=True, hide_index=True)

        if cm_candidates:
            with st.expander("Confusion Matrices (Final Test Set)", expanded=False):
                cm_cols = st.columns(min(2, len(cm_candidates)), gap="medium")
                for idx, (key, matrix) in enumerate(cm_candidates):
                    with cm_cols[idx % len(cm_cols)]:
                        st.plotly_chart(_confusion_matrix_fig(matrix, key), use_container_width=True, config={"displayModeBar": False})
    else:
        render_html(
            f"""
            <div class="cv-bench-head">
                <span>Model</span>
                <span>Accuracy</span>
                <span>Macro-F1</span>
                <span>ECE</span>
                <span>Latency</span>
                <span>Weight Size</span>
            </div>
            <div class="cv-ledger-empty cv-enter">
                <div class="cv-stage-icon">{icon_img("lock", size=18, color="#2DD4BF")}</div>
                <div class="cv-empty-title">Final test-set metrics unavailable</div>
                <div class="cv-empty-sub">
                    CRC-VAL-HE-7K accuracy, macro-F1, precision, recall, ECE, and confusion matrices populate automatically
                    once final evaluation writes <span class="cv-mono">experiments/phase4/metrics_test.json</span>.
                </div>
            </div>
            """
        )

    if evaluated_val:
        render_html('<div class="cv-spacer-sm"></div>')
        with st.expander("Saved Validation Metrics (NCT-CRC-HE-100K — Tuning Only)", expanded=False):
            val_rows = [
                {
                    "Model": f"{v['model_name']}/{v['version']}",
                    "Val Accuracy": _fmt_metric(extract_scalar(v.get("metrics_val"), "accuracy"), pct=True),
                    "Val Macro-F1": _fmt_metric(extract_scalar(v.get("metrics_val"), "macro_f1")),
                    "Weight Size": format_bytes(v.get("weight_size_bytes")),
                }
                for v in evaluated_val
            ]
            st.dataframe(val_rows, use_container_width=True, hide_index=True)

    render_disclaimer_bar()
