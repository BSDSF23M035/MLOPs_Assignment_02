"""FastAPI middleware for metrics, request ids and structured access logs."""
from __future__ import annotations

import logging
import time
import uuid

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

from .logging import request_id_var
from .metrics import ERRORS, REQUEST_LATENCY, REQUESTS

logger = logging.getLogger("access")


class ObservabilityMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, service: str) -> None:
        super().__init__(app)
        self.service = service

    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        token = request_id_var.set(request_id)
        start = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        except Exception as exc:  # noqa: BLE001 - re-raised after metrics
            ERRORS.labels(service=self.service, error_type=type(exc).__name__).inc()
            logger.exception(
                "unhandled request error",
                extra={"path": request.url.path, "method": request.method, "error_type": type(exc).__name__},
            )
            raise
        finally:
            elapsed = time.perf_counter() - start
            route = request.scope.get("route")
            endpoint = getattr(route, "path", request.url.path)
            REQUESTS.labels(service=self.service, endpoint=endpoint, status=str(status_code)).inc()
            REQUEST_LATENCY.labels(service=self.service, endpoint=endpoint).observe(elapsed)
            logger.info(
                "request completed",
                extra={
                    "path": request.url.path,
                    "method": request.method,
                    "status_code": status_code,
                    "latency_ms": round(elapsed * 1000, 2),
                },
            )
            request_id_var.reset(token)
