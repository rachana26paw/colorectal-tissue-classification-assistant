"""Loader for the tissue knowledge file (PROJECT.md Section 10)."""

import json
from pathlib import Path
from typing import Any


def load_knowledge(knowledge_path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load tissue_knowledge.json and return a dict keyed by class code."""
    if knowledge_path is None:
        knowledge_path = Path(__file__).resolve().parent / "tissue_knowledge.json"
    knowledge_path = Path(knowledge_path)
    if not knowledge_path.is_file():
        raise FileNotFoundError(f"Knowledge file not found: {knowledge_path}")
    data = json.loads(knowledge_path.read_text(encoding="utf-8"))
    return {entry["code"]: entry for entry in data.values()}


def get_knowledge(class_code: str, knowledge_path: str | Path | None = None) -> dict[str, Any] | None:
    """Get the knowledge entry for a single class code."""
    knowledge = load_knowledge(knowledge_path)
    return knowledge.get(class_code)


def get_all_knowledge(knowledge_path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Return all knowledge entries keyed by class code."""
    return load_knowledge(knowledge_path)