"""Reusable loader for ColoVision's curated nine-class tissue knowledge base."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Fixed nine-class order matching PROJECT.md Section 3.1 and src/data/dataset.py.
CLASS_NAMES: tuple[str, ...] = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")

DEFAULT_KNOWLEDGE_PATH = Path(__file__).resolve().parent / "tissue_knowledge.json"


@dataclass(frozen=True)
class TissueKnowledgeEntry:
    code: str
    name: str
    definition: str
    main_cells: str
    microscopic_appearance: str
    function: str
    relevance_to_colon: str
    disease_associations: str
    sources: tuple[str, ...]
    verified_by: str
    is_fallback: bool = False

    @property
    def is_verified(self) -> bool:
        marker = self.verified_by.strip().upper()
        return bool(marker) and not marker.startswith("PENDING") and not self.is_fallback

    @property
    def verification_label(self) -> str:
        if self.is_fallback:
            return "Unavailable"
        if self.is_verified:
            return f"Verified by {self.verified_by.strip()}"
        return "Pending human verification"

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "name": self.name,
            "definition": self.definition,
            "main_cells": self.main_cells,
            "microscopic_appearance": self.microscopic_appearance,
            "function": self.function,
            "relevance_to_colon": self.relevance_to_colon,
            "disease_associations": self.disease_associations,
            "sources": list(self.sources),
            "verified_by": self.verified_by,
            "is_verified": self.is_verified,
            "is_fallback": self.is_fallback,
        }


def _fallback_entry(class_code: str, reason: str = "Knowledge entry unavailable.") -> TissueKnowledgeEntry:
    code = str(class_code or "UNKNOWN").strip().upper() or "UNKNOWN"
    return TissueKnowledgeEntry(
        code=code,
        name=f"{code} (Unavailable)",
        definition=reason,
        main_cells="Unavailable",
        microscopic_appearance="Unavailable",
        function="Unavailable",
        relevance_to_colon="Unavailable",
        disease_associations="Unavailable",
        sources=(),
        verified_by="",
        is_fallback=True,
    )


def _parse_entry(code: str, raw: Any) -> TissueKnowledgeEntry | None:
    if not isinstance(raw, dict):
        return None
    name = str(raw.get("name", "")).strip()
    definition = str(raw.get("definition", "")).strip()
    if not name or not definition:
        return None
    raw_sources = raw.get("sources", [])
    sources = tuple(str(item).strip() for item in raw_sources if str(item).strip()) if isinstance(raw_sources, list) else ()
    return TissueKnowledgeEntry(
        code=str(raw.get("code", code)).strip().upper() or code,
        name=name,
        definition=definition,
        main_cells=str(raw.get("main_cells", "")).strip() or "Unavailable",
        microscopic_appearance=str(raw.get("microscopic_appearance", "")).strip() or "Unavailable",
        function=str(raw.get("function", "")).strip() or "Unavailable",
        relevance_to_colon=str(raw.get("relevance_to_colon", "")).strip() or "Unavailable",
        disease_associations=str(raw.get("disease_associations", "")).strip() or "Unavailable",
        sources=sources,
        verified_by=str(raw.get("verified_by", "")).strip(),
        is_fallback=False,
    )


def load_knowledge_base(path: str | Path | None = None) -> dict[str, TissueKnowledgeEntry]:
    """Load and validate all tissue knowledge entries; returns empty dict on I/O or JSON error."""
    target = Path(path) if path is not None else DEFAULT_KNOWLEDGE_PATH
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return {}

    raw_classes = payload.get("classes", payload) if isinstance(payload, dict) else {}
    if not isinstance(raw_classes, dict):
        return {}

    entries: dict[str, TissueKnowledgeEntry] = {}
    for key, value in raw_classes.items():
        code = str(key).strip().upper()
        if code not in CLASS_NAMES:
            continue
        parsed = _parse_entry(code, value)
        if parsed is not None:
            entries[code] = parsed
    return entries


def get_tissue_knowledge(
    class_code: str,
    path: str | Path | None = None,
) -> TissueKnowledgeEntry:
    """Look up a tissue category by code with graceful fallback for missing or invalid entries."""
    normalized = str(class_code or "").strip().upper()
    if not normalized:
        return _fallback_entry("UNKNOWN", "No tissue class code provided.")
    entries = load_knowledge_base(path)
    if normalized in entries:
        return entries[normalized]
    if normalized not in CLASS_NAMES:
        return _fallback_entry(normalized, f"Class code '{normalized}' is not in the fixed nine-class ColoVision taxonomy.")
    return _fallback_entry(normalized, f"Curated knowledge entry for '{normalized}' is missing or invalid.")


def list_tissue_knowledge(path: str | Path | None = None) -> list[TissueKnowledgeEntry]:
    """Return entries for all nine fixed classes in canonical order (using fallbacks if any are missing)."""
    entries = load_knowledge_base(path)
    return [
        entries.get(code) or _fallback_entry(code, f"Curated knowledge entry for '{code}' is missing or invalid.")
        for code in CLASS_NAMES
    ]
