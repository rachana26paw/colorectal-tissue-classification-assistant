"""ColoVision Streamlit application entry point."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.components.ui import inject_theme, render_sidebar
from frontend.config import APP_NAME, APP_TAGLINE
from frontend.state import discover_registered_models, init_session_state
from frontend.views import about, analyze, compare, history, models

PAGE_RENDERERS = {
    "analyze": analyze.render,
    "compare": compare.render,
    "history": history.render,
    "models": models.render,
    "about": about.render,
}


def main() -> None:
    st.set_page_config(
        page_title=f"{APP_NAME} — {APP_TAGLINE}",
        page_icon=":material/biotech:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()
    init_session_state()

    registered_models = discover_registered_models()
    active_page = render_sidebar(registered_models)
    renderer = PAGE_RENDERERS.get(active_page, analyze.render)
    renderer(registered_models)


if __name__ == "__main__":
    main()
