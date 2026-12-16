"""Stage 2 tests: frontend shell, theme, SVG icons, dynamic registry, and 5-page navigation."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data.dataset import CLASS_NAMES


def test_frontend_config_matches_project_spec():
    from frontend.config import (
        CONFIDENCE_THRESHOLD_CALIBRATED,
        DISCLAIMER_TEXT,
        NAV_KEYS,
        PROVISIONAL_CONFIDENCE_THRESHOLD,
        TISSUE_CLASSES,
    )

    assert NAV_KEYS == ("analyze", "compare", "history", "models", "about")
    assert tuple(c.code for c in TISSUE_CLASSES) == CLASS_NAMES
    assert [c.index for c in TISSUE_CLASSES] == list(range(9))
    assert PROVISIONAL_CONFIDENCE_THRESHOLD == pytest.approx(0.60)
    assert CONFIDENCE_THRESHOLD_CALIBRATED is False
    assert (
        "This is a research and education prototype. It is not a diagnosis. "
        "A pathologist must review any finding."
    ) in DISCLAIMER_TEXT


def test_theme_css_and_svg_icons():
    from frontend.components.icons import brand_logo_svg, svg_icon
    from frontend.components.ui import load_theme_css, status_pill_html

    css = load_theme_css()
    for token in ("#070B0E", "#0D1419", "#14B8A6", "#10B981"):
        assert token in css

    assert brand_logo_svg().startswith("<svg ")
    for name in ("microscope", "upload", "layers", "compare", "history", "cpu", "shield", "unknown_fallback"):
        rendered = svg_icon(name)
        assert rendered.startswith("<svg ")
        assert rendered.endswith("</svg>")

    pill = status_pill_html("DEMO <unsafe>", tone="amber", dot=True)
    assert "&lt;unsafe&gt;" in pill
    assert "cv-pill-amber" in pill


def test_discover_registered_models_handles_missing_and_corrupt_dirs(tmp_path: Path):
    from frontend.state import discover_registered_models

    assert discover_registered_models(tmp_path / "does_not_exist") == []

    bad = tmp_path / "models" / "broken" / "v001"
    bad.mkdir(parents=True)
    (bad / "metadata.json").write_text("{not valid json", encoding="utf-8")
    assert discover_registered_models(tmp_path / "models") == []


def test_streamlit_app_shell_navigation_and_demo_toggle():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "frontend" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception
    assert at.session_state["active_page"] == "analyze"
    assert at.session_state["demo_mode"] is False

    # Navigate through all five sidebar routes and confirm zero exceptions.
    for key in ("compare", "history", "models", "about", "analyze"):
        button = next(btn for btn in at.sidebar.button if btn.key == f"nav_{key}")
        button.click().run()
        assert not at.exception
        assert at.session_state["active_page"] == key

    # Toggle DEMO Preview on and verify state updates cleanly.
    demo_toggle = at.sidebar.toggle[0]
    demo_toggle.set_value(True).run()
    assert not at.exception
    assert at.session_state["demo_mode"] is True
