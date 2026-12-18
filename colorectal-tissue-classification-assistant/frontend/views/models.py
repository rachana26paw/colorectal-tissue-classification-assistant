"""Models page — connected to FastAPI GET /models with five-stage lifecycle view."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from frontend.components.icons import icon_img
from frontend.components.ui import (
    render_demo_banner,
    render_disclaimer_bar,
    render_html,
    render_telemetry_strip,
    render_topbar,
    status_pill_html,
)
from frontend.services.frontend_bridge import fetch_models_payload
from frontend.services.model_catalog import (
    extract_per_class,
    extract_scalar,
    format_bytes,
)
from frontend.state import check_api_online
from src.knowledge.loader import CLASS_NAMES

_MODEL_ACCENTS = ("cv-panel-accent-he", "cv-panel-accent-teal", "cv-panel-accent-eosin")


def _fmt_metric(val: float | None, pct: bool = False) -> str:
    if val is None:
        return "Unavailable"
    return f"{val * 100:.2f}%" if pct else f"{val:.4f}"


def _format_preprocess(preprocess: dict[str, Any]) -> str:
    if not preprocess:
        return "Unavailable"
    parts: list[str] = []
    if "input_size" in preprocess:
        parts.append(f"size={preprocess['input_size']}")
    elif "resize" in preprocess:
        parts.append(f"resize={preprocess['resize']}")
    if "embedding_model" in preprocess:
        parts.append(str(preprocess["embedding_model"]))
    if "mean" in preprocess and isinstance(preprocess["mean"], list):
        parts.append("mean=[" + ",".join(f"{float(v):.3f}" for v in preprocess["mean"]) + "]")
    if "input_range" in preprocess:
        parts.append(f"range={preprocess['input_range']}")
    return " · ".join(parts) if parts else "Present"


def _lifecycle_strip_html(lc: dict[str, Any]) -> str:
    stages = (
        ("Implemented", bool(lc.get("implemented"))),
        ("Trained", bool(lc.get("trained"))),
        ("Evaluated", bool(lc.get("val_evaluated") or lc.get("test_evaluated"))),
        ("Registered", bool(lc.get("registered"))),
        ("Inference", bool(lc.get("available_for_inference"))),
    )
    chips = []
    for label, flag in stages:
        dot = "cv-dot-mint" if flag else "cv-dot-muted"
        color = "#F1F5F9" if flag else "#6C7E90"
        chips.append(
            f'<span style="display:inline-flex;align-items:center;font-size:11px;color:{color};'
            f'background:#111A21;border:1px solid #18232D;border-radius:5px;padding:2.5px 7px;">'
            f'<span class="cv-dot {dot}" style="margin-right:5px;"></span>{label}</span>'
        )
    return f'<div style="display:flex;gap:5px;flex-wrap:wrap;margin:8px 0 12px 0;">{"".join(chips)}</div>'


def _saved_metrics_chart(versions: list[dict[str, Any]]):
    import plotly.graph_objects as go

    names = [f"{v['model_name']}/{v['version']}" for v in versions]
    val_f1 = [extract_scalar(v.get("metrics_val"), "macro_f1") for v in versions]
    test_f1 = [extract_scalar(v.get("metrics_test"), "macro_f1") for v in versions]

    fig = go.Figure()
    if any(x is not None for x in val_f1):
        fig.add_trace(
            go.Bar(
                name="Validation Macro-F1 (NCT)",
                x=names,
                y=[x if x is not None else 0.0 for x in val_f1],
                marker_color="#818CF8",
            )
        )
    if any(x is not None for x in test_f1):
        fig.add_trace(
            go.Bar(
                name="Final Test Macro-F1 (CRC-VAL)",
                x=names,
                y=[x if x is not None else 0.0 for x in test_f1],
                marker_color="#14B8A6",
            )
        )
    fig.update_layout(
        barmode="group",
        height=250,
        margin=dict(l=12, r=12, t=12, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=11, color="#A3B3C4")),
        yaxis=dict(
            range=[0, 1.05],
            gridcolor="rgba(24,35,45,0.7)",
            tickfont=dict(family="JetBrains Mono, monospace", size=10, color="#6C7E90"),
        ),
        xaxis=dict(tickfont=dict(family="JetBrains Mono, monospace", size=11, color="#F1F5F9")),
    )
    return fig


def _per_class_accuracy_chart(metrics_val: dict[str, Any] | None) -> Any | None:
    """Horizontal bar chart of per-class accuracy (recall) from validation metrics."""
    if not metrics_val:
        return None
    pc = extract_per_class(metrics_val)
    if not pc:
        return None

    import plotly.graph_objects as go

    codes = []
    recalls = []
    for code in CLASS_NAMES:
        entry = pc.get(code, {})
        if "recall" in entry:
            codes.append(code)
            recalls.append(float(entry["recall"]) * 100.0)

    if not codes:
        return None

    fig = go.Figure(
        go.Bar(
            x=recalls,
            y=codes,
            orientation="h",
            marker=dict(color="#14B8A6", line=dict(width=0)),
            text=[f"{v:.1f}%" for v in recalls],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=10, color="#A3B3C4"),
            hovertemplate="<b>%{y}</b>: %{x:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        height=210,
        margin=dict(l=4, r=4, t=24, b=4),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            range=[0, 108],
            showgrid=True,
            gridcolor="rgba(24,35,45,0.7)",
            zeroline=False,
            ticksuffix="%",
            tickfont=dict(family="JetBrains Mono, monospace", size=9, color="#6C7E90"),
        ),
        yaxis=dict(
            showgrid=False,
            tickfont=dict(family="JetBrains Mono, monospace", size=10, color="#F1F5F9"),
            autorange="reversed",
        ),
        bargap=0.35,
    )
    return fig


def render(registered_models: list[dict[str, Any]]) -> None:
    render_topbar("models", len(registered_models))
    render_demo_banner()

    api_online = check_api_online()
    models_payload, _ = fetch_models_payload(api_online=api_online)
    canonical_items = models_payload.get("canonical", [])
    extra_versions = models_payload.get("extra_versions", [])
    catalog_notes = models_payload.get("notes", [])

    all_versions = [v for fam in canonical_items for v in fam.get("versions", [])] + extra_versions
    reg_count = sum(1 for v in all_versions if v["lifecycle"]["registered"])
    trained_count = sum(1 for v in all_versions if v["lifecycle"]["trained"])
    val_count = sum(1 for v in all_versions if v["lifecycle"]["val_evaluated"])
    test_count = sum(1 for v in all_versions if v["lifecycle"]["test_evaluated"])

    render_telemetry_strip(
        [
            ("Implemented Families", "3", "Code ready in src/models/"),
            ("Registered / Trained", f"{reg_count} / {trained_count}", "experiments/models/"),
            ("Validation Evaluated", f"{val_count} / 3", "NCT-CRC-HE-100K val"),
            ("Test Evaluated", f"{test_count} / 3" if test_count else "Locked", "CRC-VAL-HE-7K"),
        ]
    )

    render_html('<div class="cv-spacer-md"></div>')

    cols = st.columns(3, gap="medium")
    for col, fam, accent_cls in zip(cols, canonical_items, _MODEL_ACCENTS):
        latest = fam.get("latest")
        lc = fam["lifecycle"]

        top_pill = (
            status_pill_html(f"Inference Ready · {latest['version']}", tone="mint", dot=True)
            if lc["available_for_inference"] and latest
            else (
                status_pill_html(f"Registered · {latest['version']}", tone="he", dot=True)
                if lc["registered"] and latest
                else status_pill_html("Not Trained / Unregistered", tone="amber", dot=True)
            )
        )

        val_f1 = _fmt_metric(extract_scalar(latest.get("metrics_val"), "macro_f1")) if latest else "Unavailable"
        val_acc = _fmt_metric(extract_scalar(latest.get("metrics_val"), "accuracy"), pct=True) if latest else "Unavailable"
        test_f1 = _fmt_metric(extract_scalar(latest.get("metrics_test"), "macro_f1")) if latest else "Unavailable"
        test_acc = _fmt_metric(extract_scalar(latest.get("metrics_test"), "accuracy"), pct=True) if latest else "Unavailable"
        weight_size = format_bytes(latest.get("weight_size_bytes")) if latest else "Unavailable"
        prep_text = _format_preprocess(latest.get("preprocess", {})) if latest else "Unavailable"
        warn_html = ""
        if latest and latest.get("warnings"):
            warn_html = (
                f'<div style="font-size:11.5px;color:#FBBF24;margin-top:8px;">'
                f'Warning: {html.escape("; ".join(str(w) for w in latest["warnings"]))}</div>'
            )
        elif not lc["available_for_inference"] and lc.get("unavailable_reason") and lc["registered"]:
            warn_html = (
                f'<div style="font-size:11.5px;color:#A3B3C4;margin-top:8px;">'
                f'Inference note: {html.escape(str(lc["unavailable_reason"]))}</div>'
            )

        with col:
            render_html(
                f"""
                <div class="cv-panel {accent_cls} cv-enter">
                    <div class="cv-panel-head" style="margin-bottom:4px;">
                        <div class="cv-panel-title" style="font-size:14px;">
                            {icon_img("cpu", size=15, color="#14B8A6")}
                            <span>{html.escape(str(fam['display_name']))}</span>
                        </div>
                    </div>
                    <div style="display:flex;align-items:center;gap:8px;margin-bottom:4px;">
                        {top_pill}
                        <span style="font-size:11.5px;color:#A3B3C4;">{html.escape(str(fam['model_type']))}</span>
                    </div>
                    {_lifecycle_strip_html(lc)}
                    <div class="cv-kv-row"><span class="cv-kv-k">Version</span><span class="cv-kv-v">{html.escape(str(latest['version'])) if latest else "Unavailable"}</span></div>
                    <div class="cv-kv-row"><span class="cv-kv-k">Val Macro-F1 / Acc</span><span class="cv-kv-v">{html.escape(val_f1)} / {html.escape(val_acc)}</span></div>
                    <div class="cv-kv-row"><span class="cv-kv-k">Test Macro-F1 / Acc</span><span class="cv-kv-v">{html.escape(test_f1)} / {html.escape(test_acc)}</span></div>
                    <div class="cv-kv-row"><span class="cv-kv-k">Model size</span><span class="cv-kv-v">{html.escape(weight_size)}</span></div>
                    <div class="cv-kv-row"><span class="cv-kv-k">Preprocessing</span><span class="cv-kv-v" style="max-width:62%;">{html.escape(prep_text)}</span></div>
                    {f'<div class="cv-spacer-sm"></div><div style="font-size:11.5px;color:#A3B3C4;margin-bottom:2px;">Per-class accuracy (validation recall)</div>' if latest and extract_per_class(latest.get("metrics_val")) else ""}
                    <div class="cv-model-foot">
                        <div><strong>Architecture:</strong> {html.escape(str(fam['architecture']))}</div>
                        <div style="margin-top:4px;"><strong>Explainability:</strong> {html.escape(str(fam['explainability']))}</div>
                    </div>
                    {warn_html}
                </div>
                """
            )

            if latest and extract_per_class(latest.get("metrics_val")):
                st.plotly_chart(
                    _per_class_accuracy_chart(latest.get("metrics_val")),
                    use_container_width=True,
                    config={"displayModeBar": False},
                    key=f"per_class_acc_{fam['registry_name']}_{latest['version']}",
                )

            if latest and (extract_per_class(latest.get("metrics_val")) or extract_per_class(latest.get("metrics_test"))):
                with st.expander(f"Per-class metrics ({latest['version']})", expanded=False):
                    pc = extract_per_class(latest.get("metrics_test")) or extract_per_class(latest.get("metrics_val")) or {}
                    rows = [
                        {
                            "Class": code,
                            "Precision": f"{float(pc[code]['precision']):.4f}" if code in pc and "precision" in pc[code] else "—",
                            "Recall": f"{float(pc[code]['recall']):.4f}" if code in pc and "recall" in pc[code] else "—",
                            "F1": f"{float(pc[code]['f1']):.4f}" if code in pc and "f1" in pc[code] else "—",
                        }
                        for code in CLASS_NAMES
                    ]
                    st.dataframe(rows, use_container_width=True, hide_index=True)

    evaluated_versions = [
        v for v in all_versions if v["lifecycle"]["val_evaluated"] or v["lifecycle"]["test_evaluated"]
    ]
    if evaluated_versions:
        render_html('<div class="cv-spacer-md"></div>')
        with st.container(border=True):
            render_html(
                f"""
                <div class="cv-panel-head" style="margin-bottom:4px;">
                    <div class="cv-panel-title">
                        {icon_img("layers", size=15, color="#14B8A6")}
                        <span>Saved Macro-F1 Comparison</span>
                    </div>
                </div>
                """
            )
            st.plotly_chart(_saved_metrics_chart(evaluated_versions), use_container_width=True, config={"displayModeBar": False})
    else:
        render_html(
            f"""
            <div class="cv-spacer-sm"></div>
            <div class="cv-inline-row" style="padding:10px 14px;background:#0D1419;border:1px solid #18232D;border-radius:8px;font-size:12px;color:#A3B3C4;">
                {icon_img("database", size=14, color="#14B8A6")}
                <span>No trained model versions are currently registered under <span class="cv-mono">experiments/models/</span>. Model cards, preprocessing specs, and comparison charts populate automatically from saved registry artefacts.</span>
            </div>
            """
        )

    for note in catalog_notes:
        render_html(f'<div style="font-size:12px;color:#FBBF24;margin-top:8px;">{html.escape(str(note))}</div>')

    render_disclaimer_bar()
