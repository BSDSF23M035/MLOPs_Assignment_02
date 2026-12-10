"""Async HTTP client with timeouts, bounded retries and request-id propagation."""
from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

from .logging import request_id_var

logger = logging.getLogger("service-client")

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class ServiceError(RuntimeError):
    def __init__(self, service: str, status: int, detail: str) -> None:
        super().__init__(f"{service} failed with HTTP {status}: {detail}")
        self.service = service
        self.status = status
        self.detail = detail


class ServiceClient:
    """Small wrapper around httpx.AsyncClient for internal service calls.

    Retries only idempotent requests (GET/POST lookups) on connection errors,
    timeouts and retryable status codes. The caller controls the retry budget.
    """

    def __init__(
        self,
        timeout_seconds: float = 30.0,
        max_connections: int = 200,
        max_keepalive: int = 50,
    ) -> None:
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=5.0),
            limits=httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=max_keepalive,
            ),
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def request_json(
        self,
        method: str,
        url: str,
        *,
        service: str = "upstream",
        json: dict[str, Any] | None = None,
        files: Any = None,
        data: Any = None,
        timeout: float | None = None,
        retries: int = 2,
        retry_backoff: float = 0.25,
    ) -> dict[str, Any]:
        headers = {"X-Request-ID": request_id_var.get()}
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            try:
                response = await self._client.request(
                    method,
                    url,
                    json=json,
                    files=files,
                    data=data,
                    headers=headers,
                    timeout=timeout,
                )
                if response.status_code in RETRYABLE_STATUS and attempt < retries:
                    wait = retry_backoff * (2**attempt)
                    logger.warning(
                        "upstream retryable response",
                        extra={
                            "event": "upstream_retry",
                            "attempt": attempt + 1,
                            "status_code": response.status_code,
                            "stage": service,
                        },
                    )
                    await asyncio.sleep(wait)
                    continue
                if response.status_code >= 400:
                    raise ServiceError(service, response.status_code, response.text[:500])
                return response.json()
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt < retries:
                    wait = retry_backoff * (2**attempt)
                    logger.warning(
                        "upstream connection error; retrying",
                        extra={
                            "event": "upstream_retry",
                            "attempt": attempt + 1,
                            "error_type": type(exc).__name__,
                            "stage": service,
                        },
                    )
                    await asyncio.sleep(wait)
                    continue
                raise ServiceError(service, 503, f"{type(exc).__name__}: {exc}") from exc
        raise ServiceError(service, 503, str(last_error) if last_error else "unknown error")
