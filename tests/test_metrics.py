from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prometheus_client import generate_latest

from services.common import metrics  # noqa: E402


def test_metric_names_are_stable() -> None:
    metrics.REQUESTS.labels(service="test", endpoint="/", status="200").inc()
    metrics.STAGE_LATENCY.labels(stage="test").observe(0.1)
    metrics.ERRORS.labels(service="test", error_type="none").inc()
    body = generate_latest().decode()
    for name in (
        "rag_requests_total",
        "rag_request_duration_seconds",
        "rag_stage_latency_seconds",
        "rag_errors_total",
        "rag_tokens_total",
        "rag_llm_cost_usd_total",
        "rag_ingested_chunks_total",
        "rag_cache_events_total",
        "rag_abstentions_total",
        "rag_index_version",
    ):
        assert name in body
