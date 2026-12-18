"""Persistent privacy-first SQLite analysis run history (PROJECT.md Section 9.3)."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from src.knowledge.loader import TissueKnowledgeEntry
from src.report.templates import (
    AnalysisReportData,
    ImageSummary,
    ModelSummary,
    UnusualPatternSummary,
    VisualExplanationsSummary,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HISTORY_DB = PROJECT_ROOT / "experiments" / "runs" / "history.db"


class RunHistoryError(RuntimeError):
    """Raised when SQLite run history cannot be initialized, queried, or modified."""


@dataclass(frozen=True)
class SavedRunRecord:
    run_id: str
    timestamp_utc: str
    image_sha256: str
    image_filename: str
    image_width: int
    image_height: int
    stored_image_path: str | None
    model_name: str | None
    model_version: str | None
    assessment_status: str
    predicted_class: str | None
    confidence: float | None
    probabilities: dict[str, float] | None
    anomaly_status: str
    anomaly_flagged: bool | None
    flagged_patch_count: int | None
    inference_time_ms: float | None
    report_markdown: str
    report_json: dict[str, Any]
    is_demo_preview: bool


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    timestamp_utc TEXT NOT NULL,
    image_sha256 TEXT NOT NULL,
    image_filename TEXT NOT NULL,
    image_width INTEGER NOT NULL,
    image_height INTEGER NOT NULL,
    stored_image_path TEXT,
    model_name TEXT,
    model_version TEXT,
    assessment_status TEXT NOT NULL,
    predicted_class TEXT,
    confidence REAL,
    probabilities_json TEXT,
    anomaly_status TEXT NOT NULL,
    anomaly_flagged INTEGER,
    flagged_patch_count INTEGER,
    inference_time_ms REAL,
    report_markdown TEXT NOT NULL,
    report_json TEXT NOT NULL,
    is_demo_preview INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_runs_timestamp ON runs(timestamp_utc DESC);
CREATE INDEX IF NOT EXISTS idx_runs_hash ON runs(image_sha256);
"""


def _connect(db_path: Path) -> sqlite3.Connection:
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.executescript(_SCHEMA_SQL)
        return conn
    except (sqlite3.Error, OSError) as exc:
        raise RunHistoryError(f"Could not open run history database: {exc}") from exc


def _row_to_record(row: sqlite3.Row) -> SavedRunRecord:
    probs_raw = row["probabilities_json"]
    try:
        probs = json.loads(probs_raw) if probs_raw else None
    except Exception:
        probs = None
    try:
        report_payload = json.loads(row["report_json"]) if row["report_json"] else {}
    except Exception:
        report_payload = {}
    flagged_val = row["anomaly_flagged"]
    return SavedRunRecord(
        run_id=str(row["run_id"]),
        timestamp_utc=str(row["timestamp_utc"]),
        image_sha256=str(row["image_sha256"]),
        image_filename=str(row["image_filename"]),
        image_width=int(row["image_width"]),
        image_height=int(row["image_height"]),
        stored_image_path=str(row["stored_image_path"]) if row["stored_image_path"] else None,
        model_name=str(row["model_name"]) if row["model_name"] else None,
        model_version=str(row["model_version"]) if row["model_version"] else None,
        assessment_status=str(row["assessment_status"]),
        predicted_class=str(row["predicted_class"]) if row["predicted_class"] else None,
        confidence=float(row["confidence"]) if row["confidence"] is not None else None,
        probabilities=probs if isinstance(probs, dict) else None,
        anomaly_status=str(row["anomaly_status"]),
        anomaly_flagged=(bool(flagged_val) if flagged_val is not None else None),
        flagged_patch_count=(int(row["flagged_patch_count"]) if row["flagged_patch_count"] is not None else None),
        inference_time_ms=(float(row["inference_time_ms"]) if row["inference_time_ms"] is not None else None),
        report_markdown=str(row["report_markdown"]),
        report_json=report_payload if isinstance(report_payload, dict) else {},
        is_demo_preview=bool(row["is_demo_preview"]),
    )


def save_run(
    report: AnalysisReportData,
    report_markdown: str,
    *,
    db_path: str | Path = DEFAULT_HISTORY_DB,
    store_image_consent: bool = False,
    image_rgb: Image.Image | None = None,
) -> tuple[str, bool]:
    """Save a run record to SQLite.

    By default stores only the SHA-256 image hash (never the raw image).
    Returns (run_id, created) where created=False if run_id already existed (idempotent).
    """
    target_db = Path(db_path)
    stored_image_path: str | None = None

    if store_image_consent and image_rgb is not None:
        try:
            images_dir = target_db.parent / "images"
            images_dir.mkdir(parents=True, exist_ok=True)
            img_file = images_dir / f"{report.analysis_id}.png"
            image_rgb.convert("RGB").save(img_file, format="PNG")
            stored_image_path = str(img_file)
        except OSError as exc:
            raise RunHistoryError(f"Could not save consented image copy: {exc}") from exc

    conn = _connect(target_db)
    try:
        with conn:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO runs (
                    run_id, timestamp_utc, image_sha256, image_filename,
                    image_width, image_height, stored_image_path,
                    model_name, model_version, assessment_status,
                    predicted_class, confidence, probabilities_json,
                    anomaly_status, anomaly_flagged, flagged_patch_count,
                    inference_time_ms, report_markdown, report_json, is_demo_preview
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.analysis_id,
                    report.timestamp_utc,
                    report.image.sha256,
                    report.image.filename,
                    int(report.image.width),
                    int(report.image.height),
                    stored_image_path,
                    report.model.model_name,
                    report.model.model_version,
                    report.assessment_status,
                    report.predicted_class_code,
                    report.confidence,
                    json.dumps(report.probabilities) if report.probabilities is not None else None,
                    report.unusual_patterns.status,
                    (1 if report.unusual_patterns.is_flagged else 0)
                    if report.unusual_patterns.is_flagged is not None
                    else None,
                    report.unusual_patterns.flagged_patch_count,
                    report.inference_time_ms,
                    report_markdown,
                    json.dumps(report.to_dict()),
                    1 if report.is_demo_preview else 0,
                ),
            )
            created = cursor.rowcount > 0
            return report.analysis_id, created
    except sqlite3.Error as exc:
        raise RunHistoryError(f"Failed to save run record: {exc}") from exc
    finally:
        conn.close()


def list_runs(
    *,
    db_path: str | Path = DEFAULT_HISTORY_DB,
    search: str = "",
    model_filter: str = "",
    class_filter: str = "",
    status_filter: str = "",
    limit: int = 200,
) -> list[SavedRunRecord]:
    """List saved runs ordered newest-first with optional search and filters."""
    target_db = Path(db_path)
    if not target_db.is_file():
        return []
    conn = _connect(target_db)
    try:
        clauses: list[str] = []
        params: list[Any] = []

        q = search.strip().lower()
        if q:
            like = f"%{q}%"
            clauses.append(
                "(LOWER(run_id) LIKE ? OR LOWER(image_sha256) LIKE ? OR "
                "LOWER(image_filename) LIKE ? OR LOWER(COALESCE(predicted_class, '')) LIKE ? OR "
                "LOWER(COALESCE(model_name, '')) LIKE ?)"
            )
            params.extend([like, like, like, like, like])

        if model_filter and model_filter != "All models":
            clauses.append("LOWER(COALESCE(model_name, '')) LIKE ?")
            params.append(f"%{model_filter.strip().lower()}%")

        if class_filter and class_filter != "All classes":
            clauses.append("UPPER(COALESCE(predicted_class, '')) = ?")
            params.append(class_filter.strip().upper())

        if status_filter and status_filter != "All statuses":
            clauses.append("assessment_status = ?")
            params.append(status_filter.strip())

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM runs {where} ORDER BY timestamp_utc DESC LIMIT ?"
        params.append(max(1, int(limit)))
        rows = conn.execute(sql, params).fetchall()
        return [_row_to_record(row) for row in rows]
    except sqlite3.Error as exc:
        raise RunHistoryError(f"Failed to query run history: {exc}") from exc
    finally:
        conn.close()


def get_run(run_id: str, *, db_path: str | Path = DEFAULT_HISTORY_DB) -> SavedRunRecord | None:
    """Fetch a single saved run by run_id."""
    target_db = Path(db_path)
    if not target_db.is_file():
        return None
    conn = _connect(target_db)
    try:
        row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return _row_to_record(row) if row is not None else None
    except sqlite3.Error as exc:
        raise RunHistoryError(f"Failed to load run '{run_id}': {exc}") from exc
    finally:
        conn.close()


def delete_run(run_id: str, *, db_path: str | Path = DEFAULT_HISTORY_DB) -> bool:
    """Delete a run record (and any consented stored image copy). Returns True if deleted."""
    target_db = Path(db_path)
    if not target_db.is_file():
        return False
    conn = _connect(target_db)
    try:
        row = conn.execute("SELECT stored_image_path FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return False
        stored_path = row["stored_image_path"]
        with conn:
            cursor = conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
        if stored_path:
            try:
                Path(stored_path).unlink(missing_ok=True)
            except OSError:
                pass
        return cursor.rowcount > 0
    except sqlite3.Error as exc:
        raise RunHistoryError(f"Failed to delete run '{run_id}': {exc}") from exc
    finally:
        conn.close()


def count_runs(*, db_path: str | Path = DEFAULT_HISTORY_DB) -> int:
    """Return total saved runs count without failing if the database does not exist yet."""
    target_db = Path(db_path)
    if not target_db.is_file():
        return 0
    conn = _connect(target_db)
    try:
        row = conn.execute("SELECT COUNT(*) AS n FROM runs").fetchone()
        return int(row["n"]) if row else 0
    except sqlite3.Error as exc:
        raise RunHistoryError(f"Failed to count runs: {exc}") from exc
    finally:
        conn.close()


def export_runs_csv(records: list[SavedRunRecord]) -> str:
    """Export filtered run metadata (without raw images) as CSV text."""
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
        writer.writerow(
            [
                rec.run_id,
                rec.timestamp_utc,
                rec.model_name or "",
                rec.model_version or "",
                rec.assessment_status,
                rec.predicted_class or "",
                f"{rec.confidence:.6f}" if rec.confidence is not None else "",
                rec.anomaly_status,
                "" if rec.anomaly_flagged is None else str(rec.anomaly_flagged),
                "" if rec.flagged_patch_count is None else str(rec.flagged_patch_count),
                f"{rec.inference_time_ms:.2f}" if rec.inference_time_ms is not None else "",
                rec.image_filename,
                rec.image_sha256,
                str(rec.is_demo_preview),
            ]
        )
    return buf.getvalue()


def reconstruct_report_data(record: SavedRunRecord) -> AnalysisReportData:
    """Rebuild an AnalysisReportData instance from a saved SQLite record for PDF re-export."""
    payload = record.report_json or {}
    img_raw = payload.get("image", {}) if isinstance(payload.get("image"), dict) else {}
    mdl_raw = payload.get("model", {}) if isinstance(payload.get("model"), dict) else {}
    pred_raw = payload.get("prediction", {}) if isinstance(payload.get("prediction"), dict) else {}
    up_raw = payload.get("unusual_patterns", {}) if isinstance(payload.get("unusual_patterns"), dict) else {}
    exp_raw = payload.get("explanations", {}) if isinstance(payload.get("explanations"), dict) else {}
    kb_raw = payload.get("knowledge")

    knowledge: TissueKnowledgeEntry | None = None
    if isinstance(kb_raw, dict) and kb_raw.get("code") and kb_raw.get("name"):
        knowledge = TissueKnowledgeEntry(
            code=str(kb_raw["code"]),
            name=str(kb_raw["name"]),
            definition=str(kb_raw.get("definition", "Unavailable")),
            main_cells=str(kb_raw.get("main_cells", "Unavailable")),
            microscopic_appearance=str(kb_raw.get("microscopic_appearance", "Unavailable")),
            function=str(kb_raw.get("function", "Unavailable")),
            relevance_to_colon=str(kb_raw.get("relevance_to_colon", "Unavailable")),
            disease_associations=str(kb_raw.get("disease_associations", "Unavailable")),
            sources=tuple(str(s) for s in kb_raw.get("sources", []) if s),
            verified_by=str(kb_raw.get("verified_by", "")),
            is_fallback=bool(kb_raw.get("is_fallback", False)),
        )

    return AnalysisReportData(
        analysis_id=record.run_id,
        timestamp_utc=record.timestamp_utc,
        image=ImageSummary(
            filename=str(img_raw.get("filename", record.image_filename)),
            width=int(img_raw.get("width", record.image_width)),
            height=int(img_raw.get("height", record.image_height)),
            original_mode=str(img_raw.get("original_mode", "RGB")),
            converted_to_rgb=bool(img_raw.get("converted_to_rgb", False)),
            file_size_bytes=int(img_raw.get("file_size_bytes", 0)),
            sha256=str(img_raw.get("sha256", record.image_sha256)),
            analysis_mode=str(img_raw.get("analysis_mode", "single_patch_224")),
            patch_count=int(img_raw.get("patch_count", 0)),
            grid_rows=int(img_raw.get("grid_rows", 0)),
            grid_cols=int(img_raw.get("grid_cols", 0)),
            quality_warnings=tuple(str(w) for w in img_raw.get("quality_warnings", [])),
        ),
        model=ModelSummary(
            model_name=mdl_raw.get("model_name", record.model_name),
            model_version=mdl_raw.get("model_version", record.model_version),
            model_type=mdl_raw.get("model_type"),
            available=bool(mdl_raw.get("available", record.predicted_class is not None)),
            unavailable_reason=mdl_raw.get("unavailable_reason"),
        ),
        assessment_status=record.assessment_status,
        unable_to_assess_reasons=tuple(str(r) for r in payload.get("unable_to_assess_reasons", [])),
        predicted_class_code=pred_raw.get("predicted_class_code", record.predicted_class),
        predicted_class_name=pred_raw.get("predicted_class_name"),
        confidence=pred_raw.get("confidence", record.confidence),
        confidence_threshold=float(pred_raw.get("confidence_threshold", 0.60)),
        threshold_calibrated=bool(pred_raw.get("threshold_calibrated", False)),
        probabilities=pred_raw.get("probabilities", record.probabilities),
        inference_time_ms=pred_raw.get("inference_time_ms", record.inference_time_ms),
        unusual_patterns=UnusualPatternSummary(
            status=str(up_raw.get("status", record.anomaly_status)),
            score=up_raw.get("score"),
            threshold=up_raw.get("threshold"),
            is_flagged=up_raw.get("is_flagged", record.anomaly_flagged),
            flagged_patch_count=up_raw.get("flagged_patch_count", record.flagged_patch_count),
            total_patches=up_raw.get("total_patches"),
            unavailable_reason=up_raw.get("unavailable_reason"),
        ),
        explanations=VisualExplanationsSummary(
            patch_grid_available=bool(exp_raw.get("patch_grid_available", False)),
            patch_grid_note=str(exp_raw.get("patch_grid_note", "Unavailable")),
            gradcam_available=bool(exp_raw.get("gradcam_available", False)),
            gradcam_note=str(exp_raw.get("gradcam_note", "Unavailable")),
            anomaly_heatmap_available=bool(exp_raw.get("anomaly_heatmap_available", False)),
            anomaly_heatmap_note=str(exp_raw.get("anomaly_heatmap_note", "Unavailable")),
            similar_patches_available=bool(exp_raw.get("similar_patches_available", False)),
            similar_patches_note=str(exp_raw.get("similar_patches_note", "Unavailable")),
            similar_patch_paths=tuple(str(p) for p in exp_raw.get("similar_patch_paths", [])),
        ),
        knowledge=knowledge,
        is_demo_preview=record.is_demo_preview,
    )
