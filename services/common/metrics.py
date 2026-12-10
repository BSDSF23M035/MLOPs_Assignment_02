"""Prometheus metrics shared by every service.

Each service exposes the full registry on /metrics; unused series stay at zero,
which keeps the Grafana dashboards independent of scrape target names.
"""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

LATENCY_BUCKETS = (
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    20.0,
    30.0,
    60.0,
)

REQUESTS = Counter(
    "rag_requests_total",
    "HTTP requests processed",
    ["service", "endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "rag_request_duration_seconds",
    "HTTP request latency",
    ["service", "endpoint"],
    buckets=LATENCY_BUCKETS,
)
STAGE_LATENCY = Histogram(
    "rag_stage_latency_seconds",
    "Latency per RAG stage (embedding, retrieval, generation, ingestion)",
    ["stage"],
    buckets=LATENCY_BUCKETS,
)
ERRORS = Counter(
    "rag_errors_total",
    "Errors by service and error type",
    ["service", "error_type"],
)
TOKENS = Counter(
    "rag_tokens_total",
    "LLM tokens consumed",
    ["service", "direction"],
)
LLM_COST = Counter(
    "rag_llm_cost_usd_total",
    "Estimated LLM API cost in USD",
    ["model"],
)
RETRIEVED_CHUNKS = Counter(
    "rag_retrieved_chunks_total",
    "Chunks returned by retrieval",
)
INGESTED_CHUNKS = Counter(
    "rag_ingested_chunks_total",
    "Chunks indexed into Qdrant",
    ["collection"],
)
INGEST_FAILURES = Counter(
    "rag_ingestion_failures_total",
    "Failed ingestion jobs",
)
CACHE_EVENTS = Counter(
    "rag_cache_events_total",
    "Cache hits/misses/errors",
    ["event"],
)
ABSTENTIONS = Counter(
    "rag_abstentions_total",
    "Queries answered with an abstention",
    ["reason"],
)
EMBEDDING_BATCH = Histogram(
    "rag_embedding_batch_size",
    "Number of texts per embedding request",
    buckets=(1, 2, 4, 8, 16, 32, 64, 128),
)
SERVICE_INFO = Gauge(
    "rag_service_info",
    "Service build information",
    ["service", "version"],
)
QDRANT_POINTS = Gauge(
    "rag_qdrant_points",
    "Number of indexed vectors in the active collection",
)
INDEX_VERSION = Gauge(
    "rag_index_version",
    "Monotonic index version used for cache invalidation",
)


def init_service_info(service: str, version: str) -> None:
    SERVICE_INFO.labels(service=service, version=version).set(1)
