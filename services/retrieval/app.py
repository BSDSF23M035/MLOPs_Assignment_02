"""Retrieval service: vector search against Qdrant with replica round-robin."""
from __future__ import annotations

import itertools
import math
import re
import time
from collections import Counter
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qmodels

from services.common.config import SERVICE_VERSION, env_float, env_int, env_str
from services.common.health import health_payload, metrics_response
from services.common.logging import setup_logging
from services.common.metrics import RETRIEVED_CHUNKS, STAGE_LATENCY, init_service_info
from services.common.middleware import ObservabilityMiddleware
from services.common.schemas import SearchHit, SearchRequest, SearchResponse

SERVICE = "retrieval"
logger = setup_logging(SERVICE, env_str("LOG_LEVEL", "INFO"))

COLLECTION = env_str("COLLECTION_NAME", "insurance_policies")
QDRANT_URLS = [url.strip() for url in env_str("QDRANT_URLS", env_str("QDRANT_URL", "http://qdrant:6333")).split(",") if url.strip()]
QDRANT_API_KEY = env_str("QDRANT_API_KEY", "") or None
QDRANT_TIMEOUT = env_int("QDRANT_TIMEOUT_SECONDS", 20)
POLICY_BOOST = env_float("POLICY_BOOST", 0.08)
LEXICAL_WEIGHT = env_float("LEXICAL_WEIGHT", 0.20)
OVERSAMPLE = env_int("RETRIEVAL_OVERSAMPLE", 4)

# Soft policy hints improve precision when a question names a policy. The
# candidates are oversampled and re-ranked rather than hard-filtered so that
# cross-policy questions (for example a travel injury that also triggers the
# personal accident cover) still see every relevant document.
POLICY_PATTERNS = {
    "motor": re.compile(r"\bmotor\b"),
    "home": re.compile(
        r"\bhome (?:insurance|policy|policies)\b|\bhousehold\b|\bburglary\b|\bhome,\s*motor\b"
    ),
    "personal_accident": re.compile(r"\bpersonal accident\b"),
    "domestic_travel": re.compile(
        r"\bdomestic\b(?:\s*air)?\s*(?:travel|trip|policy|policies)\b"
    ),
    "international_travel": re.compile(
        r"\binternational\b(?:\s*air)?\s*(?:travel|trip|policy|policies)\b|\babroad\b"
    ),
}
TRAVEL_PATTERN = re.compile(r"\btravel polic(?:y|ies)\b")
TOKEN_RE = re.compile(r"[a-z0-9]{3,}")
RANK_STOPWORDS = {
    "about", "and", "any", "are", "can", "cover", "covered", "does", "for",
    "from", "has", "have", "how", "insurance", "into", "its", "may", "must",
    "not", "policy", "policies", "shall", "should", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "under", "was",
    "were", "what", "when", "where", "which", "who", "why", "will", "with",
    "would", "you", "your",
}

state: dict = {"clients": [], "cursor": itertools.count()}


def _rank_tokens(text: str) -> set[str]:
    """Cheap stemming keeps flood/flooding and insurer/insurance comparable."""
    return {
        token[:5]
        for token in TOKEN_RE.findall(text.lower())
        if token not in RANK_STOPWORDS
    }


def _lexical_scores(question: str, points: list) -> dict[int, float]:
    """IDF-weighted query coverage, used as a small lexical re-ranking signal."""
    query = _rank_tokens(question)
    if not query:
        return {}
    documents = [_rank_tokens((point.payload or {}).get("text", "")) for point in points]
    frequency = Counter(token for document in documents for token in document)
    idf = {
        token: math.log((len(documents) + 1) / (frequency[token] + 1)) + 1.0
        for token in query
    }
    total = sum(idf.values()) or 1.0
    return {
        index: sum(idf[token] for token in query & document) / total
        for index, document in enumerate(documents)
    }


def _policy_hints(question: str | None) -> set[str]:
    if not question:
        return set()
    lowered = question.lower()
    hints = {policy for policy, pattern in POLICY_PATTERNS.items() if pattern.search(lowered)}
    if TRAVEL_PATTERN.search(lowered):
        hints.update({"domestic_travel", "international_travel"})
    return hints


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_service_info(SERVICE, SERVICE_VERSION)
    state["clients"] = [
        AsyncQdrantClient(url=url, api_key=QDRANT_API_KEY, timeout=QDRANT_TIMEOUT)
        for url in QDRANT_URLS
    ]
    logger.info("retrieval clients ready", extra={"collection": COLLECTION})
    yield
    for client in state["clients"]:
        await client.close()


app = FastAPI(
    title="RAGOps Retrieval Service",
    version=SERVICE_VERSION,
    description="Dense vector search over indexed insurance policy chunks.",
    lifespan=lifespan,
)
app.add_middleware(ObservabilityMiddleware, service=SERVICE)


def _next_client() -> AsyncQdrantClient:
    clients = state["clients"]
    return clients[next(state["cursor"]) % len(clients)]


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.get("/health")
async def health():
    components: dict = {"collection": COLLECTION, "qdrant_urls": QDRANT_URLS}
    ok = True
    try:
        client = _next_client()
        exists = await client.collection_exists(COLLECTION)
        components["collection_exists"] = exists
        ok = exists
    except Exception as exc:  # noqa: BLE001
        components["error"] = f"{type(exc).__name__}: {exc}"
        ok = False
    return health_payload(SERVICE, components, ok=ok)


@app.get("/metrics")
async def metrics():
    return metrics_response()


@app.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    collection = request.collection or COLLECTION
    query_filter = None
    if request.doc_ids:
        query_filter = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="doc_id",
                    match=qmodels.MatchAny(any=request.doc_ids),
                )
            ]
        )

    hints = _policy_hints(request.question)
    limit = min(100, max(request.top_k, request.top_k * OVERSAMPLE))
    started = time.perf_counter()
    try:
        client = _next_client()
        response = await client.query_points(
            collection_name=collection,
            query=request.vector,
            limit=limit,
            query_filter=query_filter,
            score_threshold=request.score_threshold,
            with_payload=True,
            with_vectors=False,
        )
        points = response.points
        lexical = _lexical_scores(request.question, points) if request.question else {}

        def rank(index_and_point: tuple[int, object]) -> float:
            index, point = index_and_point
            score = float(point.score)
            if (point.payload or {}).get("policy_type") in hints:
                score += POLICY_BOOST
            return score + LEXICAL_WEIGHT * lexical.get(index, 0.0)

        points = [point for _, point in sorted(enumerate(points), key=rank, reverse=True)]
        points = points[: request.top_k]
    except Exception as exc:  # noqa: BLE001
        logger.exception(
            "retrieval failed",
            extra={"error_type": type(exc).__name__, "collection": collection},
        )
        raise HTTPException(status_code=503, detail=f"vector search failed: {type(exc).__name__}") from exc

    hits: list[SearchHit] = []
    for point in points:
        payload = point.payload or {}
        text = payload.get("text", "")
        if not text:
            continue
        hits.append(
            SearchHit(
                id=str(point.id),
                score=float(point.score),
                text=text,
                doc_id=str(payload.get("doc_id", "")),
                title=str(payload.get("title", "Unknown document")),
                page=payload.get("page"),
                section=payload.get("section"),
                policy_type=payload.get("policy_type"),
                collection=collection,
            )
        )

    elapsed_ms = (time.perf_counter() - started) * 1000
    STAGE_LATENCY.labels(stage="retrieval").observe(elapsed_ms / 1000)
    RETRIEVED_CHUNKS.inc(len(hits))
    logger.info(
        "retrieval completed",
        extra={
            "stage": "retrieval",
            "latency_ms": round(elapsed_ms, 2),
            "retrieved_chunks": len(hits),
            "collection": collection,
            "top_k": request.top_k,
            "policy_hints": sorted(hints),
            "retrieved_doc_ids": sorted({hit.doc_id for hit in hits}),
        },
    )
    return SearchResponse(results=hits, latency_ms=round(elapsed_ms, 2), collection=collection)
