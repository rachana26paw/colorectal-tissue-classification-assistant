"""HTTP API client connecting the ColoVision Streamlit frontend to the FastAPI backend."""

from __future__ import annotations

import base64
from io import BytesIO
import json
import os
from typing import Any

import httpx
from PIL import Image

DEFAULT_API_BASE_URL = os.environ.get("COLOVISION_API_URL", "http://127.0.0.1:8000")


class ApiClientError(RuntimeError):
    """Structured error raised on HTTP or transport failure."""

    def __init__(self, detail: str, status_code: int | None = None, *, is_connection_error: bool = False) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code
        self.is_connection_error = is_connection_error


def decode_png_b64(encoded: str | None) -> Image.Image | None:
    """Decode a base64 PNG string from API responses into a PIL Image."""
    if not encoded:
        return None
    try:
        raw = base64.b64decode(encoded)
        with Image.open(BytesIO(raw)) as img:
            img.load()
            return img.convert("RGB").copy()
    except Exception:
        return None


class ColoVisionApiClient:
    """Thin typed httpx client for all ColoVision FastAPI endpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        health_timeout: float = 0.5,
        read_timeout: float = 10.0,
        inference_timeout: float = 45.0,
        transport: httpx.BaseTransport | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = (base_url or os.environ.get("COLOVISION_API_URL") or DEFAULT_API_BASE_URL).rstrip("/")
        self.health_timeout = health_timeout
        self.read_timeout = read_timeout
        self.inference_timeout = inference_timeout
        self._transport = transport
        self._http_client = http_client

    def _send(
        self,
        method: str,
        path: str,
        *,
        timeout: float,
        params: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
    ) -> httpx.Response:
        if self._http_client is not None:
            return self._http_client.request(method, path, params=params, data=data, files=files)
        kwargs: dict[str, Any] = {
            "base_url": self.base_url,
            "timeout": httpx.Timeout(connect=min(2.0, timeout), read=timeout, write=timeout, pool=timeout),
        }
        if self._transport is not None:
            kwargs["transport"] = self._transport
        with httpx.Client(**kwargs) as client:
            return client.request(method, path, params=params, data=data, files=files)

    @staticmethod
    def _extract_error(response: httpx.Response) -> str:
        try:
            payload = response.json()
            if isinstance(payload, dict) and "detail" in payload:
                return str(payload["detail"])
        except Exception:
            pass
        return f"API request failed with HTTP {response.status_code}."

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        timeout: float,
        params: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            response = self._send(method, path, timeout=timeout, params=params, data=data, files=files)
        except httpx.HTTPError as exc:
            raise ApiClientError(
                f"Backend API unreachable: {type(exc).__name__}",
                status_code=None,
                is_connection_error=True,
            ) from exc

        if response.status_code >= 400:
            raise ApiClientError(self._extract_error(response), status_code=response.status_code)
        try:
            parsed = response.json()
        except Exception as exc:
            raise ApiClientError("Backend API returned invalid JSON.", status_code=response.status_code) from exc
        if not isinstance(parsed, dict):
            raise ApiClientError("Unexpected API response shape.", status_code=response.status_code)
        return parsed

    def _request_bytes(self, method: str, path: str, *, timeout: float) -> bytes:
        try:
            response = self._send(method, path, timeout=timeout)
        except httpx.HTTPError as exc:
            raise ApiClientError(
                f"Backend API unreachable: {type(exc).__name__}",
                status_code=None,
                is_connection_error=True,
            ) from exc

        if response.status_code >= 400:
            raise ApiClientError(self._extract_error(response), status_code=response.status_code)
        return response.content

    def health(self) -> dict[str, Any]:
        return self._request_json("GET", "/health", timeout=self.health_timeout)

    def get_models(self) -> dict[str, Any]:
        return self._request_json("GET", "/models", timeout=self.read_timeout)

    def analyze(
        self,
        filename: str,
        raw_bytes: bytes,
        *,
        model_name: str | None = None,
        model_version: str | None = None,
        confidence_threshold: float = 0.60,
        save_run: bool = False,
        store_image_consent: bool = False,
        demo_mode: bool = False,
    ) -> dict[str, Any]:
        form: dict[str, Any] = {
            "confidence_threshold": str(confidence_threshold),
            "save_run": "true" if save_run else "false",
            "store_image_consent": "true" if store_image_consent else "false",
            "demo_mode": "true" if demo_mode else "false",
        }
        if model_name:
            form["model_name"] = model_name
        if model_version:
            form["model_version"] = model_version
        return self._request_json(
            "POST",
            "/analyze",
            timeout=self.inference_timeout,
            data=form,
            files={"file": (filename, raw_bytes, "application/octet-stream")},
        )

    def compare(
        self,
        filename: str,
        raw_bytes: bytes,
        *,
        model_ids: list[str] | None = None,
        confidence_threshold: float = 0.60,
        demo_mode: bool = False,
    ) -> dict[str, Any]:
        form: dict[str, Any] = {
            "confidence_threshold": str(confidence_threshold),
            "demo_mode": "true" if demo_mode else "false",
        }
        if model_ids:
            form["model_ids"] = json.dumps(model_ids)
        return self._request_json(
            "POST",
            "/compare",
            timeout=self.inference_timeout,
            data=form,
            files={"file": (filename, raw_bytes, "application/octet-stream")},
        )

    def list_runs(
        self,
        *,
        search: str = "",
        model: str = "",
        tissue_class: str = "",
        status: str = "",
        limit: int = 200,
    ) -> dict[str, Any]:
        params = {
            "search": search,
            "model": "" if model == "All models" else model,
            "tissue_class": "" if tissue_class == "All classes" else tissue_class,
            "status": "" if status == "All statuses" else status,
            "limit": limit,
        }
        return self._request_json("GET", "/runs", timeout=self.read_timeout, params=params)

    def get_run(self, run_id: str) -> dict[str, Any]:
        return self._request_json("GET", f"/runs/{run_id}", timeout=self.read_timeout)

    def delete_run(self, run_id: str) -> dict[str, Any]:
        return self._request_json("DELETE", f"/runs/{run_id}", timeout=self.read_timeout)

    def download_run_pdf(self, run_id: str) -> bytes:
        return self._request_bytes("GET", f"/runs/{run_id}/pdf", timeout=self.read_timeout)

    def get_knowledge(self, code: str) -> dict[str, Any]:
        return self._request_json("GET", f"/knowledge/{code.strip().upper()}", timeout=self.read_timeout)

    def list_knowledge(self) -> dict[str, Any]:
        return self._request_json("GET", "/knowledge", timeout=self.read_timeout)


def get_api_client() -> ColoVisionApiClient:
    return ColoVisionApiClient()
