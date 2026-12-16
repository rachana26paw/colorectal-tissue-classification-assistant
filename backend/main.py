"""ColoVision FastAPI application and HTTP endpoints."""

from __future__ import annotations

import json
import re
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.config import BackendSettings
from backend.schemas import (
    AnalyzeResponse,
    CompareResponse,
    DeleteRunResponse,
    HealthResponse,
    KnowledgeListResponse,
    ModelsResponse,
    RunDetailSchema,
    RunListResponse,
    TissueKnowledgeSchema,
)
from backend.services import (
    ApiValidationError,
    build_run_pdf,
    execute_analyze,
    execute_compare,
    get_all_knowledge,
    get_health,
    get_knowledge_entry,
    get_models_catalog,
    get_run_detail,
    get_runs_list,
    remove_run,
)
from src.registry.run_history import RunHistoryError

_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")


def _validate_run_id(run_id: str) -> str:
    if not _SAFE_RUN_ID_RE.fullmatch(run_id):
        raise HTTPException(status_code=400, detail="Invalid run_id format.")
    return run_id


def _parse_model_ids_field(raw: str | None) -> list[str] | None:
    if raw is None or not raw.strip():
        return None
    stripped = raw.strip()
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            if not isinstance(parsed, list) or not all(isinstance(x, str) for x in parsed):
                raise ValueError("model_ids must be a JSON array of strings.")
            return parsed
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid model_ids JSON: {exc}") from exc
    return [part.strip() for part in stripped.split(",") if part.strip()]


def create_app(settings: BackendSettings | None = None) -> FastAPI:
    cfg = settings or BackendSettings.from_env()

    api = FastAPI(
        title="ColoVision API",
        description=(
            "Colorectal histopathology research & education prototype API. "
            "Not a diagnostic tool."
        ),
        version="0.5.0",
    )

    api.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @api.exception_handler(ApiValidationError)
    async def _handle_validation_error(_request, exc: ApiValidationError):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    @api.exception_handler(RunHistoryError)
    async def _handle_db_error(_request, _exc: RunHistoryError):
        return JSONResponse(
            status_code=503,
            content={"detail": "Run history database is unavailable."},
        )

    @api.get("/health", response_model=HealthResponse, tags=["System"])
    async def health_endpoint() -> HealthResponse:
        return await run_in_threadpool(get_health, cfg)

    @api.get("/models", response_model=ModelsResponse, tags=["Models"])
    async def models_endpoint() -> ModelsResponse:
        return await run_in_threadpool(get_models_catalog, cfg)

    @api.post("/analyze", response_model=AnalyzeResponse, tags=["Inference"])
    async def analyze_endpoint(
        file: Annotated[UploadFile, File(description="Colorectal H&E image (PNG, JPG, or TIF)")],
        model_name: Annotated[str | None, Form()] = None,
        model_version: Annotated[str | None, Form()] = None,
        confidence_threshold: Annotated[float | None, Form()] = None,
        save_run: Annotated[bool, Form()] = False,
        store_image_consent: Annotated[bool, Form()] = False,
        demo_mode: Annotated[bool, Form()] = False,
    ) -> AnalyzeResponse:
        raw_bytes = await file.read()
        cutoff = cfg.default_confidence_threshold if confidence_threshold is None else confidence_threshold
        return await run_in_threadpool(
            execute_analyze,
            filename=file.filename or "specimen.png",
            raw_bytes=raw_bytes,
            model_name=model_name or None,
            model_version=model_version or None,
            confidence_threshold=cutoff,
            save_to_history=save_run,
            store_image_consent=store_image_consent,
            demo_mode=demo_mode,
            settings=cfg,
        )

    @api.post("/compare", response_model=CompareResponse, tags=["Inference"])
    async def compare_endpoint(
        file: Annotated[UploadFile, File(description="Colorectal H&E image (PNG, JPG, or TIF)")],
        model_ids: Annotated[str | None, Form(description="JSON array or comma-separated list of model/version IDs")] = None,
        confidence_threshold: Annotated[float | None, Form()] = None,
        demo_mode: Annotated[bool, Form()] = False,
    ) -> CompareResponse:
        raw_bytes = await file.read()
        parsed_ids = _parse_model_ids_field(model_ids)
        cutoff = cfg.default_confidence_threshold if confidence_threshold is None else confidence_threshold
        return await run_in_threadpool(
            execute_compare,
            filename=file.filename or "specimen.png",
            raw_bytes=raw_bytes,
            model_ids=parsed_ids,
            confidence_threshold=cutoff,
            demo_mode=demo_mode,
            settings=cfg,
        )

    @api.get("/runs", response_model=RunListResponse, tags=["History"])
    async def list_runs_endpoint(
        search: Annotated[str, Query(max_length=120)] = "",
        model: Annotated[str, Query(max_length=120)] = "",
        tissue_class: Annotated[str, Query(max_length=16)] = "",
        status: Annotated[str, Query(max_length=32)] = "",
        limit: Annotated[int, Query(ge=1, le=500)] = 200,
    ) -> RunListResponse:
        return await run_in_threadpool(
            get_runs_list,
            search=search,
            model=model,
            tissue_class=tissue_class,
            status=status,
            limit=limit,
            settings=cfg,
        )

    @api.get("/runs/{run_id}", response_model=RunDetailSchema, tags=["History"])
    async def get_run_endpoint(run_id: str) -> RunDetailSchema:
        safe_id = _validate_run_id(run_id)
        return await run_in_threadpool(get_run_detail, safe_id, cfg)

    @api.delete("/runs/{run_id}", response_model=DeleteRunResponse, tags=["History"])
    async def delete_run_endpoint(run_id: str) -> DeleteRunResponse:
        safe_id = _validate_run_id(run_id)
        deleted = await run_in_threadpool(remove_run, safe_id, cfg)
        return DeleteRunResponse(deleted=deleted, run_id=safe_id)

    @api.get("/runs/{run_id}/pdf", tags=["History"])
    async def run_pdf_endpoint(run_id: str) -> Response:
        safe_id = _validate_run_id(run_id)
        pdf_bytes = await run_in_threadpool(build_run_pdf, safe_id, cfg)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="colovision_{safe_id}.pdf"'},
        )

    @api.get("/knowledge", response_model=KnowledgeListResponse, tags=["Knowledge"])
    async def list_knowledge_endpoint() -> KnowledgeListResponse:
        return await run_in_threadpool(get_all_knowledge, cfg)

    @api.get("/knowledge/{code}", response_model=TissueKnowledgeSchema, tags=["Knowledge"])
    async def get_knowledge_endpoint(code: str) -> TissueKnowledgeSchema:
        return await run_in_threadpool(get_knowledge_entry, code, cfg)

    return api


app = create_app()
