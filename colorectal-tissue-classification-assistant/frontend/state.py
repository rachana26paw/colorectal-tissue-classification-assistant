"""Session state, safe dynamic registry discovery, and FastAPI health probe."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import streamlit as st

from frontend.config import (
    NAV_KEYS,
    PROVISIONAL_CONFIDENCE_THRESHOLD,
)
from frontend.services.api_client import ApiClientError, ColoVisionApiClient
from src.registry.model_registry import DEFAULT_REGISTRY_ROOT, list_models

DEFAULT_API_URL = os.environ.get("COLOVISION_API_URL", "http://127.0.0.1:8000")


def init_session_state() -> None:
    """Initialize required Streamlit session state keys with safe defaults."""
    if "active_page" not in st.session_state or st.session_state["active_page"] not in NAV_KEYS:
        st.session_state["active_page"] = "analyze"
    if "demo_mode" not in st.session_state:
        st.session_state["demo_mode"] = False
    if "confidence_threshold" not in st.session_state:
        st.session_state["confidence_threshold"] = PROVISIONAL_CONFIDENCE_THRESHOLD


def set_active_page(page_key: str) -> None:
    """Switch active route safely."""
    if page_key in NAV_KEYS:
        st.session_state["active_page"] = page_key


def get_active_page() -> str:
    return str(st.session_state.get("active_page", "analyze"))


def is_demo_mode() -> bool:
    return bool(st.session_state.get("demo_mode", False))


def get_confidence_threshold() -> float:
    return float(st.session_state.get("confidence_threshold", PROVISIONAL_CONFIDENCE_THRESHOLD))


def discover_registered_models(registry_root: str | Path = DEFAULT_REGISTRY_ROOT) -> list[dict[str, Any]]:
    """Dynamically list registered model versions without crashing on missing or corrupt folders."""
    try:
        return list_models(registry_root)
    except Exception:
        return []


@st.cache_data(ttl=5, show_spinner=False)
def fetch_api_health(api_url: str = DEFAULT_API_URL) -> dict[str, Any] | None:
    """Query FastAPI GET /health; returns parsed health dict or None if offline."""
    try:
        return ColoVisionApiClient(base_url=api_url, health_timeout=0.45).health()
    except ApiClientError:
        return None


def check_api_online(api_url: str = DEFAULT_API_URL) -> bool:
    """Return True if the FastAPI backend health endpoint responds cleanly."""
    payload = fetch_api_health(api_url)
    return bool(payload and payload.get("status") == "ok")
