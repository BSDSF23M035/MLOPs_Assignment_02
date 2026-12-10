"""Small standard-library client shared by the operational scripts.

No third-party dependency is required, so the scripts also run on a clean
laptop that only has Python installed.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ApiError(RuntimeError):
    def __init__(self, status: int, body: str, path: str) -> None:
        super().__init__(f"HTTP {status} for {path}: {body[:300]}")
        self.status = status
        self.body = body


def request_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | list[Any] | None = None,
    timeout: float = 60.0,
) -> tuple[int, dict[str, Any]]:
    url = base_url.rstrip("/") + path
    body = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = Request(url, data=body, headers=headers, method=method)
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", "replace")
            return response.status, (json.loads(raw) if raw else {})
    except HTTPError as exc:
        raise ApiError(exc.code, exc.read().decode("utf-8", "replace"), path) from exc
    except URLError as exc:
        raise ApiError(0, str(exc), path) from exc


def request_text(base_url: str, method: str, path: str, timeout: float = 30.0) -> str:
    url = base_url.rstrip("/") + path
    request = Request(url, method=method, headers={"Accept": "text/plain"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.read().decode("utf-8", "replace")
    except HTTPError as exc:
        raise ApiError(exc.code, exc.read().decode("utf-8", "replace"), path) from exc
    except URLError as exc:
        raise ApiError(0, str(exc), path) from exc


def wait_for_health(base_url: str, timeout: float = 300.0, label: str = "api") -> dict[str, Any]:
    deadline = time.time() + timeout
    last_error = "unknown"
    while time.time() < deadline:
        try:
            _, payload = request_json(base_url, "GET", "/health", timeout=10)
            if payload.get("status") == "ok":
                return payload
            last_error = json.dumps(payload.get("components", {}))[:400]
        except ApiError as exc:
            last_error = str(exc)
        time.sleep(4)
    raise SystemExit(f"{label} did not become healthy within {timeout:.0f}s: {last_error}")


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(pct / 100 * len(ordered)) - 1))
    return ordered[index]


def load_questions(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    questions = payload.get("questions", payload)
    return [item["question"] if isinstance(item, dict) else str(item) for item in questions]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
