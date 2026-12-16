"""History page — connected to FastAPI GET/DELETE /runs and GET /runs/{id}/pdf."""

from __future__ import annotations

import csv
import html
import io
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
from frontend.services.frontend_bridge import (
    delete_saved_run,
    fetch_run_markdown,
    fetch_run_pdf_bytes,
    fetch_runs,
)
from frontend.state import check_api_online
from src.report.generator import format_assessment_status


def _runs_to_csv(records: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "run_id",
            "timestamp_utc",
            "model_name",
            "model_version",
            "assessment_status",
            "predicted_class",
            "confidence",
            "anomaly_status",
            "anomaly_flagged",
            "flagged_patch_count",
            "inference_time_ms",
            "image_filename",
            "image_sha256",
            "is_demo_preview",
        ]
    )
    for rec in records:
        conf = rec.get("confidence")
        lat = rec.get("inference_time_ms")
        writer.writerow(
            [
                rec["run_id"],
                rec["timestamp_utc"],
                rec.get("model_name") or "",
                rec.get("model_version") or "",
                rec["assessment_status"],
                rec.get("predicted_class") or "",
                f"{float(conf):.6f}" if conf is not None else "",
                rec.get("anomaly_status") or "",
                "" if rec.get("anomaly_flagged") is None else str(rec["anomaly_flagged"]),
                "" if rec.get("flagged_patch_count") is None else str(rec["flagged_patch_count"]),
                f"{float(lat):.2f}" if lat is not None else "",
                rec.get("image_filename") or "",
                rec.get("image_sha256") or "",
                str(bool(rec.get("is_demo_preview", False))),
            ]
        )
    return buf.getvalue()


def render(registered_models: list[dict[str, Any]]) -> None:
    render_topbar(
        "history",
        len(registered_models),
        action_pill=status_pill_html("Hash-Only Privacy", tone="mint"),
    )
    render_demo_banner()

    api_online = check_api_online()

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([2.0, 1.0, 0.9, 1.0], gap="small")
        with f1:
            search = st.text_input(
                "Search runs",
                placeholder="Search by run ID, filename, class, or SHA-256 hash",
                label_visibility="collapsed",
                key="history_search",
            )
        with f2:
            model_options = ["All models"] + [m.registry_name for m in CANONICAL_MODELS]
            model_filter = st.selectbox(
                "Model filter",
                options=model_options,
                label_visibility="collapsed",
                key="history_model_filter",
            )
        with f3:
            class_filter = st.selectbox(
                "Class filter",
                options=["All classes"] + [c.code for c in TISSUE_CLASSES],
                label_visibility="collapsed",
                key="history_class_filter",
            )
        with f4:
            status_filter = st.selectbox(
                "Status filter",
                options=["All statuses", "assessed", "unable_to_assess", "model_unavailable"],
                format_func=lambda s: "All statuses" if s == "All statuses" else format_assessment_status(s),
                label_visibility="collapsed",
                key="history_status_filter",
            )

        render_html(
            f"""
            <div class="cv-inline-row" style="margin-top:6px;font-size:12px;color:#A3B3C4;">
                {icon_img("lock", size=14, color="#14B8A6")}
                <span>Runs store the image SHA-256 hash by default; original tissue images are stored only with explicit user consent.</span>
            </div>
            """
        )

    total_count, records, db_error = fetch_runs(
        search=search,
        model_filter=model_filter,
        class_filter=class_filter,
        status_filter=status_filter,
        api_online=api_online,
    )

    render_html('<div class="cv-spacer-sm"></div>')

    if db_error:
        render_html(
            f"""
            <div class="cv-panel" style="border-color:rgba(239,68,68,0.4);">
                <div class="cv-panel-head" style="margin-bottom:6px;">
                    <div class="cv-panel-title">
                        {icon_img("alert", size=15, color="#F87171")}
                        <span>Run History Error</span>
                    </div>
                    {status_pill_html("Unavailable", tone="red")}
                </div>
                <p class="cv-panel-sub">{html.escape(db_error)}</p>
            </div>
            """
        )
        render_disclaimer_bar()
        return

    if records:
        bar_l, bar_r = st.columns([3.0, 1.0])
        with bar_l:
            render_html(
                f'<div style="font-size:12.5px;color:#A3B3C4;padding-top:6px;">'
                f'Showing <span class="cv-mono" style="color:#F1F5F9;">{len(records)}</span> of '
                f'<span class="cv-mono" style="color:#F1F5F9;">{total_count}</span> saved run(s)</div>'
            )
        with bar_r:
            st.download_button(
                "Export CSV",
                data=_runs_to_csv(records).encode("utf-8"),
                file_name="colovision_run_history.csv",
                mime="text/csv",
                use_container_width=True,
                key="history_export_csv",
            )

        selected_open_id = st.session_state.get("history_open_run_id")
        pending_delete_id = st.session_state.get("history_confirm_delete_id")

        for rec in records:
            run_id = str(rec["run_id"])
            local_rec = rec.get("_local_record")
            status_str = str(rec["assessment_status"])
            tone = {"assessed": "mint", "unable_to_assess": "amber", "model_unavailable": "muted"}.get(status_str, "muted")
            pred_label = str(rec.get("predicted_class") or "Unavailable")
            conf_label = f"{float(rec['confidence']) * 100:.1f}%" if rec.get("confidence") is not None else "—"
            model_label = f"{rec.get('model_name') or 'None'} ({rec.get('model_version') or '—'})"
            demo_tag = status_pill_html("DEMO", tone="amber") if rec.get("is_demo_preview") else ""
            img_tag = (
                status_pill_html("Image Saved", tone="he")
                if rec.get("has_stored_image")
                else status_pill_html("Hash Only", tone="muted")
            )

            with st.container(border=True):
                render_html(
                    f"""
                    <div class="cv-panel-head" style="margin-bottom:6px;">
                        <div class="cv-inline-row" style="flex-wrap:wrap;gap:8px;">
                            <span class="cv-mono" style="font-size:12.5px;font-weight:600;color:#F1F5F9;">{html.escape(run_id)}</span>
                            <span class="cv-mono" style="font-size:11.5px;color:#6C7E90;">{html.escape(str(rec['timestamp_utc']))}</span>
                            {status_pill_html(format_assessment_status(status_str), tone=tone, dot=True)}
                            {img_tag}
                            {demo_tag}
                        </div>
                        <span class="cv-mono" style="font-size:11px;color:#6C7E90;">SHA-256: {html.escape(str(rec['image_sha256'])[:14])}…</span>
                    </div>
                    <div class="cv-kv-row">
                        <span class="cv-kv-k">Specimen · Model</span>
                        <span class="cv-kv-v">{html.escape(str(rec['image_filename']))} ({rec['image_width']}×{rec['image_height']}) · {html.escape(model_label)}</span>
                    </div>
                    <div class="cv-kv-row">
                        <span class="cv-kv-k">Prediction · Confidence</span>
                        <span class="cv-kv-v">{html.escape(pred_label)} · {html.escape(conf_label)}</span>
                    </div>
                    """
                )

                a1, a2, a3 = st.columns([1.0, 1.0, 1.0], gap="small")
                with a1:
                    is_open = selected_open_id == run_id
                    if st.button(
                        "Close Report" if is_open else "Open Report",
                        key=f"hist_open_{run_id}",
                        type="primary" if is_open else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state["history_open_run_id"] = None if is_open else run_id
                        st.rerun()

                with a2:
                    pdf_bytes, pdf_err = fetch_run_pdf_bytes(run_id, local_record=local_rec, api_online=api_online)
                    if pdf_bytes is not None:
                        st.download_button(
                            "Download PDF",
                            data=pdf_bytes,
                            file_name=f"colovision_{run_id}.pdf",
                            mime="application/pdf",
                            use_container_width=True,
                            key=f"hist_pdf_{run_id}",
                        )
                    else:
                        md_text, _ = fetch_run_markdown(run_id, local_record=local_rec, api_online=api_online)
                        st.download_button(
                            "Download Markdown",
                            data=(md_text or "Report unavailable.").encode("utf-8"),
                            file_name=f"colovision_{run_id}.md",
                            mime="text/markdown",
                            use_container_width=True,
                            key=f"hist_md_{run_id}",
                            help=pdf_err or "Markdown fallback",
                        )

                with a3:
                    if pending_delete_id == run_id:
                        c_del, c_can = st.columns(2, gap="small")
                        with c_del:
                            if st.button("Confirm", key=f"hist_del_yes_{run_id}", type="primary", use_container_width=True):
                                ok, del_err = delete_saved_run(run_id, api_online=api_online)
                                if del_err or not ok:
                                    st.error(del_err or "Failed to delete run.")
                                else:
                                    st.session_state["history_confirm_delete_id"] = None
                                    if st.session_state.get("history_open_run_id") == run_id:
                                        st.session_state["history_open_run_id"] = None
                                    st.rerun()
                        with c_can:
                            if st.button("Cancel", key=f"hist_del_no_{run_id}", use_container_width=True):
                                st.session_state["history_confirm_delete_id"] = None
                                st.rerun()
                    else:
                        if st.button("Delete", key=f"hist_del_{run_id}", use_container_width=True):
                            st.session_state["history_confirm_delete_id"] = run_id
                            st.rerun()

                if selected_open_id == run_id:
                    md_text, md_err = fetch_run_markdown(run_id, local_record=local_rec, api_online=api_online)
                    render_html('<div class="cv-spacer-sm"></div>')
                    if md_err or not md_text:
                        st.error(md_err or "Report unavailable.")
                    else:
                        st.markdown(md_text)
    else:
        empty_title = "No matching runs found" if total_count > 0 else "No saved analyses"
        empty_sub = (
            "Adjust your search query or filters to view saved records."
            if total_count > 0
            else "Save a completed run from the Analyze page to view, export, or manage it here."
        )
        render_html(
            f"""
            <div class="cv-ledger-head">
                <span>Date &amp; Time</span>
                <span>Model &amp; Version</span>
                <span>Class</span>
                <span>Confidence</span>
                <span>Unusual Patterns</span>
                <span>Actions</span>
            </div>
            <div class="cv-ledger-empty cv-enter">
                <div class="cv-stage-icon">{icon_img("history", size=19, color="#2DD4BF")}</div>
                <div class="cv-empty-title">{html.escape(empty_title)}</div>
                <div class="cv-empty-sub">{html.escape(empty_sub)}</div>
            </div>
            """
        )

    render_disclaimer_bar()
