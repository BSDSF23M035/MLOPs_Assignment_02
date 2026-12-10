"""Shared FastAPI helpers: health payload and Prometheus endpoint."""
from __future__ import annotations

from fastapi import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .config import SERVICE_VERSION


def metrics_response() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


def health_payload(service: str, components: dict | None = None, ok: bool = True) -> dict:
    return {
        "status": "ok" if ok else "degraded",
        "service": service,
        "version": SERVICE_VERSION,
        "components": components or {},
    }
