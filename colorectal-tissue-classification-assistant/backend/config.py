"""Configuration settings for the ColoVision FastAPI backend."""

from __future__ import annotations

from dotenv import load_dotenv

load_dotenv()

import os
from dataclasses import dataclass
from pathlib import Path

from frontend.config import MAX_UPLOAD_MB, PROVISIONAL_CONFIDENCE_THRESHOLD
from src.knowledge.loader import DEFAULT_KNOWLEDGE_PATH
from src.registry.model_registry import DEFAULT_REGISTRY_ROOT
from src.registry.run_history import DEFAULT_HISTORY_DB

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENTS_ROOT = PROJECT_ROOT / "experiments"
DEFAULT_EMBEDDINGS_DIR = PROJECT_ROOT / "embeddings"


@dataclass(frozen=True)
class BackendSettings:
    registry_root: Path = DEFAULT_REGISTRY_ROOT
    experiments_root: Path = DEFAULT_EXPERIMENTS_ROOT
    embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR
    history_db: Path = DEFAULT_HISTORY_DB
    knowledge_path: Path = DEFAULT_KNOWLEDGE_PATH
    max_upload_mb: int = MAX_UPLOAD_MB
    default_confidence_threshold: float = PROVISIONAL_CONFIDENCE_THRESHOLD
    tf_worker_url: str | None = None
    cors_origins: tuple[str, ...] = (
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    )

    @classmethod
    def from_env(cls) -> "BackendSettings":
        raw_origins = os.environ.get("COLOVISION_CORS_ORIGINS", "")
        origins = (
            tuple(o.strip() for o in raw_origins.split(",") if o.strip())
            if raw_origins.strip()
            else cls.cors_origins
        )
        return cls(
            registry_root=Path(os.environ.get("COLOVISION_REGISTRY_ROOT", str(DEFAULT_REGISTRY_ROOT))),
            experiments_root=Path(os.environ.get("COLOVISION_EXPERIMENTS_ROOT", str(DEFAULT_EXPERIMENTS_ROOT))),
            embeddings_dir=Path(os.environ.get("COLOVISION_EMBEDDINGS_DIR", str(DEFAULT_EMBEDDINGS_DIR))),
            history_db=Path(os.environ.get("COLOVISION_HISTORY_DB", str(DEFAULT_HISTORY_DB))),
            knowledge_path=Path(os.environ.get("COLOVISION_KNOWLEDGE_PATH", str(DEFAULT_KNOWLEDGE_PATH))),
            max_upload_mb=int(os.environ.get("COLOVISION_MAX_UPLOAD_MB", str(MAX_UPLOAD_MB))),
            default_confidence_threshold=float(
                os.environ.get("COLOVISION_CONFIDENCE_THRESHOLD", str(PROVISIONAL_CONFIDENCE_THRESHOLD))
            ),
            tf_worker_url=os.environ.get("COLOVISION_TF_WORKER_URL") or None,
            cors_origins=origins,
        )
