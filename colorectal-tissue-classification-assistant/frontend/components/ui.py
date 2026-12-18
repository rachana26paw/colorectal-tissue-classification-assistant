"""Reusable digital-pathology UI components using Streamlit's native st.html()."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import streamlit as st

from frontend.components.icons import brand_logo_img, icon_img
from frontend.config import (
    APP_NAME,
    CONFIDENCE_THRESHOLD_CALIBRATED,
    DISCLAIMER_TEXT,
    NAV_BY_KEY,
    NAV_ITEMS,
    SHORT_DISCLAIMER,
)
from frontend.state import (
    check_api_online,
    get_active_page,
    get_confidence_threshold,
    is_demo_mode,
    set_active_page,
)

THEME_CSS_PATH = Path(__file__).resolve().parents[1] / "styles" / "theme.css"


def compact_html(markup: str) -> str:
    """Normalize indentation and blank lines in HTML fragments."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def render_html(markup: str) -> None:
    """Render HTML via st.html() so Markdown never converts markup into code blocks."""
    st.html(compact_html(markup))


def load_theme_css() -> str:
    """Read the dark theme stylesheet."""
    return THEME_CSS_PATH.read_text(encoding="utf-8")


def inject_theme() -> None:
    """Inject the ColoVision stylesheet into the active Streamlit document."""
    st.markdown(f"<style>{load_theme_css()}</style>", unsafe_allow_html=True)


def status_pill_html(label: str, tone: str = "muted", dot: bool = False) -> str:
    """Build a compact status badge. Tones: mint, he, amber, red, muted."""
    safe = html.escape(label)
    tone_cls = {
        "mint": "cv-pill-mint",
        "he": "cv-pill-he",
        "amber": "cv-pill-amber",
        "red": "cv-pill-red",
        "muted": "cv-pill-muted",
    }.get(tone, "cv-pill-muted")
    dot_cls = {
        "mint": "cv-dot-mint",
        "he": "cv-dot-he",
        "amber": "cv-dot-amber",
        "red": "cv-dot-red",
        "muted": "cv-dot-muted",
    }.get(tone, "cv-dot-muted")
    dot_html = f'<span class="cv-dot {dot_cls}"></span>' if dot else ""
    return f'<span class="cv-pill {tone_cls}">{dot_html}{safe}</span>'


def render_sidebar(registered_models: list[dict[str, Any]]) -> str:
    """Render the persistent left navigation rail and compact instrument status."""
    active_page = get_active_page()
    model_count = len(registered_models)
    threshold = get_confidence_threshold()
    cal_tag = "Calibrated" if CONFIDENCE_THRESHOLD_CALIBRATED else "Uncalibrated"
    api_online = check_api_online()

    with st.sidebar:
        render_html(
            f"""
            <div class="cv-brand">
                {brand_logo_img(32)}
                <div>
                    <div class="cv-brand-name">Colo<span class="cv-brand-accent">Vision</span></div>
                    <div class="cv-brand-sub">Colorectal Pathology</div>
                </div>
            </div>
            <div class="cv-nav-label">Workspace</div>
            """
        )

        for item in NAV_ITEMS:
            is_active = item.key == active_page
            if st.button(
                item.label,
                key=f"nav_{item.key}",
                icon=item.icon,
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                if not is_active:
                    set_active_page(item.key)
                    st.rerun()

        reg_dot = "cv-dot-mint" if model_count > 0 else "cv-dot-amber"
        reg_label = f"{model_count} ready" if model_count > 0 else "0 / 3"
        api_dot = "cv-dot-mint" if api_online else "cv-dot-muted"
        api_label = "Online" if api_online else "Offline"

        render_html(
            f"""
            <div class="cv-sidebar-status">
                <div class="cv-nav-label" style="padding:0 0 6px 0;">Environment</div>
                <div class="cv-status-row">
                    <span><span class="cv-dot {reg_dot}"></span>Models</span>
                    <span class="cv-status-val">{html.escape(reg_label)}</span>
                </div>
                <div class="cv-status-row">
                    <span><span class="cv-dot {api_dot}"></span>Backend API</span>
                    <span class="cv-status-val">{html.escape(api_label)}</span>
                </div>
                <div class="cv-status-row">
                    <span><span class="cv-dot cv-dot-amber"></span>Cutoff</span>
                    <span class="cv-status-val">{threshold:.2f} · {cal_tag}</span>
                </div>
            </div>
            """
        )

        st.toggle(
            "DEMO Preview",
            key="demo_mode",
            help="Highlight layout slots as DEMO while trained model weights are unavailable.",
        )

        render_html(
            f"""
            <div class="cv-sidebar-foot">
                <span class="cv-he-bar"></span>
                <span>{html.escape(SHORT_DISCLAIMER)}</span>
            </div>
            """
        )

    return get_active_page()


def render_topbar(
    page_key: str,
    registered_count: int,
    action_pill: str | None = None,
) -> None:
    """Render a minimal, crisp page header bar."""
    del registered_count
    nav = NAV_BY_KEY[page_key]
    pills: list[str] = []
    if is_demo_mode():
        pills.append(status_pill_html("DEMO PREVIEW", tone="amber", dot=True))
    if action_pill:
        pills.append(action_pill)
    pills.append(status_pill_html("Research Prototype", tone="muted"))

    render_html(
        f"""
        <div class="cv-topbar cv-enter">
            <div class="cv-topbar-left">
                <div class="cv-breadcrumb">{html.escape(APP_NAME)} / {html.escape(nav.label)}</div>
                <h1 class="cv-page-title">{html.escape(nav.label)}</h1>
                <div class="cv-page-subtitle">{html.escape(nav.subtitle)}</div>
            </div>
            <div class="cv-topbar-right">
                {"".join(pills)}
            </div>
        </div>
        """
    )


def render_demo_banner() -> None:
    """Show an explicit DEMO banner whenever DEMO Preview is enabled."""
    if not is_demo_mode():
        return
    render_html(
        f"""
        <div class="cv-demo-banner cv-enter">
            <div class="cv-inline-row">
                {icon_img("alert", size=15, color="#FBBF24")}
                <span><strong>DEMO Preview</strong> — Interface layout preview only. No predictions, probabilities, or metrics are fabricated.</span>
            </div>
            {status_pill_html("DEMO", tone="amber")}
        </div>
        """
    )


def render_telemetry_strip(items: list[tuple[str, str, str]]) -> None:
    """Render a sleek hairline-divided telemetry bar (avoids heavy repeated boxes)."""
    cells = "".join(
        f'<div class="cv-telemetry-cell">'
        f'<div class="cv-telemetry-label">{html.escape(label)}</div>'
        f'<div class="cv-telemetry-value">{html.escape(value)}</div>'
        f'<div class="cv-telemetry-foot">{html.escape(foot)}</div>'
        f"</div>"
        for label, value, foot in items
    )
    render_html(f'<div class="cv-telemetry cv-enter">{cells}</div>')


def render_metric_grid(items: list[tuple[str, str, str]]) -> None:
    """Alias retained for clean compatibility across views."""
    render_telemetry_strip(items)


def render_empty_state(
    icon_name: str,
    title: str,
    subtitle: str,
    badge: tuple[str, str] | None = None,
) -> None:
    """Render a calm, balanced empty or unavailable state."""
    badge_html = status_pill_html(badge[0], tone=badge[1]) if badge else ""
    render_html(
        f"""
        <div class="cv-empty cv-enter">
            <div class="cv-stage-icon">{icon_img(icon_name, size=19, color="#2DD4BF")}</div>
            {badge_html}
            <div class="cv-empty-title">{html.escape(title)}</div>
            <div class="cv-empty-sub">{html.escape(subtitle)}</div>
        </div>
        """
    )


def render_disclaimer_bar() -> None:
    """Render the mandatory PROJECT.md Section 11 research disclaimer."""
    render_html(
        f"""
        <div class="cv-disclaimer">
            {icon_img("shield", size=15, color="#14B8A6")}
            <span>{html.escape(DISCLAIMER_TEXT)}</span>
        </div>
        """
    )
