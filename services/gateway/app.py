"""API gateway: orchestrates embedding -> retrieval -> generation.

Adds request ids, end-to-end timing, Redis response cache, bounded
concurrency (backpressure) and graceful upstream failure handling.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
from contextlib import asynccontextmanager

import redis.asyncio as redis
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from services.common.config import SERVICE_VERSION, env_int, env_str
from services.common.health import health_payload, metrics_response
from services.common.http import ServiceClient, ServiceError
from services.common.logging import request_id_var, setup_logging
from services.common.metrics import (
    CACHE_EVENTS,
    ERRORS,
    STAGE_LATENCY,
    init_service_info,
)
from services.common.middleware import ObservabilityMiddleware
from services.common.schemas import (
    ContextItem,
    DocumentInfo,
    IngestRequest,
    IngestResponse,
    JobStatus,
    QueryRequest,
    QueryResponse,
    SourceRef,
    Timings,
)

SERVICE = "gateway"
logger = setup_logging(SERVICE, env_str("LOG_LEVEL", "INFO"))

EMBEDDING_URL = env_str("EMBEDDING_URL", "http://lb:8081/embedding").rstrip("/")
RETRIEVAL_URL = env_str("RETRIEVAL_URL", "http://lb:8081/retrieval").rstrip("/")
GENERATION_URL = env_str("GENERATION_URL", "http://lb:8081/generation").rstrip("/")
INGESTION_URL = env_str("INGESTION_URL", "http://lb:8081/ingestion").rstrip("/")
REDIS_URL = env_str("REDIS_URL", "redis://redis:6379/0")
COLLECTION = env_str("COLLECTION_NAME", "insurance_policies")
DEFAULT_TOP_K = env_int("TOP_K", 5)
CACHE_TTL = env_int("CACHE_TTL_SECONDS", 3600)
MAX_CONCURRENT_QUERIES = env_int("MAX_CONCURRENT_QUERIES", 64)
BACKPRESSURE_WAIT_SECONDS = env_int("BACKPRESSURE_WAIT_SECONDS", 5)
EMBEDDING_TIMEOUT = env_int("EMBEDDING_TIMEOUT_SECONDS", 60)
RETRIEVAL_TIMEOUT = env_int("RETRIEVAL_TIMEOUT_SECONDS", 30)
GENERATION_TIMEOUT = env_int("GENERATION_TIMEOUT_SECONDS", 120)

state: dict = {"client": None, "redis": None, "semaphore": None}


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_service_info(SERVICE, SERVICE_VERSION)
    state["client"] = ServiceClient(timeout_seconds=60.0, max_connections=300)
    state["semaphore"] = asyncio.Semaphore(MAX_CONCURRENT_QUERIES)
    try:
        state["redis"] = redis.from_url(
            REDIS_URL,
            decode_responses=True,
            socket_connect_timeout=1.0,
            socket_timeout=1.0,
        )
        await asyncio.wait_for(state["redis"].ping(), timeout=3)
        logger.info("redis cache connected")
    except Exception as exc:  # noqa: BLE001
        state["redis"] = None
        logger.warning("redis unavailable; cache disabled", extra={"error_type": type(exc).__name__})
    yield
    await state["client"].close()
    if state["redis"] is not None:
        await state["redis"].aclose()


app = FastAPI(
    title="RAGOps API Gateway",
    version=SERVICE_VERSION,
    description=(
        "Scalable insurance policy RAG system. Ask grounded questions over UBL "
        "policy wordings with source citations."
    ),
    lifespan=lifespan,
)
app.add_middleware(ObservabilityMiddleware, service=SERVICE)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {
        "service": "RAGOps API Gateway",
        "version": SERVICE_VERSION,
        "docs": "/docs",
        "endpoints": ["/v1/query", "/v1/ingest", "/v1/documents", "/v1/jobs", "/health", "/metrics"],
    }


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


async def _check(name: str, url: str, client: ServiceClient) -> tuple[str, dict]:
    try:
        response = await client.request_json(
            "GET", f"{url}/health", service=name, timeout=4.0, retries=0
        )
        return name, response
    except Exception as exc:  # noqa: BLE001
        return name, {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}


@app.get("/health")
async def health():
    client: ServiceClient = state["client"]
    checks = await asyncio.gather(
        _check("embedding", EMBEDDING_URL, client),
        _check("retrieval", RETRIEVAL_URL, client),
        _check("generation", GENERATION_URL, client),
        _check("ingestion", INGESTION_URL, client),
    )
    components = {name: payload for name, payload in checks}
    components["redis"] = {"status": "ok" if state["redis"] is not None else "unavailable"}
    core_ok = all(
        components[name].get("status") == "ok" for name in ("embedding", "retrieval", "generation")
    )
    return health_payload(SERVICE, components, ok=core_ok)


@app.get("/metrics")
async def metrics():
    return metrics_response()


async def _index_version() -> int:
    if state["redis"] is None:
        return 0
    try:
        value = await state["redis"].get("rag:index_version")
        return int(value) if value is not None else 0
    except Exception:  # noqa: BLE001
        return 0


def _cache_key(request: QueryRequest, top_k: int, collection: str, version: int) -> str:
    body = json.dumps(
        {
            "q": request.question.strip().lower(),
            "top_k": top_k,
            "collection": collection,
            "doc_ids": sorted(request.doc_ids or []),
            "version": version,
        },
        sort_keys=True,
    )
    return "rag:cache:" + hashlib.sha256(body.encode("utf-8")).hexdigest()[:40]


async def _cache_get(key: str) -> dict | None:
    if state["redis"] is None:
        return None
    try:
        value = await state["redis"].get(key)
        if value:
            CACHE_EVENTS.labels(event="hit").inc()
            return json.loads(value)
        CACHE_EVENTS.labels(event="miss").inc()
    except Exception as exc:  # noqa: BLE001
        CACHE_EVENTS.labels(event="error").inc()
        logger.warning("cache get failed", extra={"error_type": type(exc).__name__})
    return None


async def _cache_set(key: str, payload: dict) -> None:
    if state["redis"] is None:
        return
    try:
        await state["redis"].setex(key, CACHE_TTL, json.dumps(payload))
    except Exception as exc:  # noqa: BLE001
        CACHE_EVENTS.labels(event="error").inc()
        logger.warning("cache set failed", extra={"error_type": type(exc).__name__})


@app.post("/v1/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    semaphore: asyncio.Semaphore = state["semaphore"]
    try:
        await asyncio.wait_for(semaphore.acquire(), timeout=BACKPRESSURE_WAIT_SECONDS)
    except TimeoutError as exc:
        raise HTTPException(status_code=503, detail="server busy; retry shortly") from exc

    started = time.perf_counter()
    try:
        collection = request.collection or COLLECTION
        top_k = request.top_k or DEFAULT_TOP_K
        version = await _index_version()
        cache_key = _cache_key(request, top_k, collection, version)

        if request.use_cache:
            cached = await _cache_get(cache_key)
            if cached:
                cached["cached"] = True
                cached["request_id"] = request_id_var.get()
                return QueryResponse(**cached)

        client: ServiceClient = state["client"]
        try:
            embedding = await client.request_json(
                "POST",
                f"{EMBEDDING_URL}/embed",
                service="embedding",
                json={"texts": [request.question], "text_type": "query"},
                timeout=float(EMBEDDING_TIMEOUT),
                retries=2,
            )
        except ServiceError as exc:
            ERRORS.labels(service=SERVICE, error_type="embedding_unavailable").inc()
            raise HTTPException(status_code=503, detail="embedding service unavailable") from exc

        try:
            search = await client.request_json(
                "POST",
                f"{RETRIEVAL_URL}/search",
                service="retrieval",
                json={
                    "vector": embedding["embeddings"][0],
                    "top_k": top_k,
                    "collection": collection,
                    "doc_ids": request.doc_ids,
                    "question": request.question,
                },
                timeout=float(RETRIEVAL_TIMEOUT),
                retries=2,
            )
        except ServiceError as exc:
            ERRORS.labels(service=SERVICE, error_type="retrieval_unavailable").inc()
            raise HTTPException(status_code=503, detail="retrieval service unavailable") from exc

        hits = search.get("results", [])
        contexts = [
            ContextItem(
                text=hit["text"],
                doc_id=hit["doc_id"],
                title=hit["title"],
                page=hit.get("page"),
                section=hit.get("section"),
                score=float(hit.get("score", 0.0)),
            )
            for hit in hits
        ]

        try:
            generated = await client.request_json(
                "POST",
                f"{GENERATION_URL}/generate",
                service="generation",
                json={"question": request.question, "contexts": [context.model_dump() for context in contexts]},
                timeout=float(GENERATION_TIMEOUT),
                retries=0,
            )
        except ServiceError as exc:
            ERRORS.labels(service=SERVICE, error_type="generation_unavailable").inc()
            raise HTTPException(status_code=503, detail="generation service unavailable") from exc

        cited_indices = {citation["index"] for citation in generated.get("citations", [])}
        sources = [
            SourceRef(
                index=index,
                doc_id=hit["doc_id"],
                title=hit["title"],
                page=hit.get("page"),
                section=hit.get("section"),
                score=float(hit.get("score", 0.0)),
                cited=(index in cited_indices),
                text=hit.get("text"),
            )
            for index, hit in enumerate(hits, start=1)
        ]

        total_ms = (time.perf_counter() - started) * 1000
        STAGE_LATENCY.labels(stage="pipeline").observe(total_ms / 1000)
        response = QueryResponse(
            request_id=request_id_var.get(),
            question=request.question,
            answer=generated["answer"],
            abstained=bool(generated.get("abstained")),
            sources=sources,
            timings=Timings(
                embedding_ms=float(embedding.get("latency_ms", 0.0)),
                retrieval_ms=float(search.get("latency_ms", 0.0)),
                generation_ms=float(generated.get("latency_ms", 0.0)),
                total_ms=round(total_ms, 2),
            ),
            model=generated.get("model", "unknown"),
            cached=False,
            usage=generated.get("usage", {}),
        )

        if request.use_cache:
            await _cache_set(cache_key, response.model_dump())

        logger.info(
            "query completed",
            extra={
                "latency_ms": round(total_ms, 2),
                "top_k": top_k,
                "collection": collection,
                "retrieved_chunks": len(hits),
                "retrieved_doc_ids": sorted({hit["doc_id"] for hit in hits}),
                "cached": False,
                "model": response.model,
                "tokens_input": response.usage.get("input_tokens", 0),
                "tokens_output": response.usage.get("output_tokens", 0),
            },
        )
        return response
    finally:
        semaphore.release()


# ---------------------------------------------------------------------------
# Control-plane proxies (ingestion / job status / documents)
# ---------------------------------------------------------------------------
@app.post("/v1/ingest", response_model=IngestResponse, status_code=202)
async def ingest(request: IngestRequest):
    try:
        return await state["client"].request_json(
            "POST",
            f"{INGESTION_URL}/ingest",
            service="ingestion",
            json=request.model_dump(),
            timeout=30.0,
            retries=0,
        )
    except ServiceError as exc:
        raise HTTPException(status_code=exc.status if exc.status >= 400 else 503, detail=exc.detail) from exc


@app.post("/v1/ingest/upload", response_model=IngestResponse, status_code=202)
async def upload(
    file: UploadFile = File(...),
    collection: str | None = Query(default=None),
    chunk_size: int = Query(default=0),
    chunk_overlap_percent: float = Query(default=-1.0),
    force: bool = Query(default=False),
):
    content = await file.read()
    params = []
    if collection:
        params.append(f"collection={collection}")
    params.append(f"chunk_size={chunk_size}")
    params.append(f"chunk_overlap_percent={chunk_overlap_percent}")
    params.append(f"force={str(force).lower()}")
    url = f"{INGESTION_URL}/ingest/upload?" + "&".join(params)
    try:
        return await state["client"].request_json(
            "POST",
            url,
            service="ingestion",
            files={"file": (file.filename or "upload.pdf", content, file.content_type or "application/pdf")},
            timeout=60.0,
            retries=0,
        )
    except ServiceError as exc:
        raise HTTPException(status_code=exc.status if exc.status >= 400 else 503, detail=exc.detail) from exc


@app.get("/v1/jobs/{job_id}", response_model=JobStatus)
async def job(job_id: str):
    try:
        return await state["client"].request_json(
            "GET", f"{INGESTION_URL}/jobs/{job_id}", service="ingestion", timeout=15.0, retries=1
        )
    except ServiceError as exc:
        raise HTTPException(status_code=exc.status if exc.status >= 400 else 503, detail=exc.detail) from exc


@app.get("/v1/jobs", response_model=list[JobStatus])
async def jobs(limit: int = 20):
    try:
        return await state["client"].request_json(
            "GET", f"{INGESTION_URL}/jobs?limit={limit}", service="ingestion", timeout=15.0, retries=1
        )
    except ServiceError as exc:
        raise HTTPException(status_code=exc.status if exc.status >= 400 else 503, detail=exc.detail) from exc


@app.get("/v1/documents", response_model=list[DocumentInfo])
async def documents(collection: str | None = None):
    url = f"{INGESTION_URL}/documents"
    if collection:
        url += f"?collection={collection}"
    try:
        return await state["client"].request_json(
            "GET", url, service="ingestion", timeout=20.0, retries=1
        )
    except ServiceError as exc:
        raise HTTPException(status_code=exc.status if exc.status >= 400 else 503, detail=exc.detail) from exc


@app.delete("/v1/documents/{doc_id}")
async def delete_document(doc_id: str, collection: str | None = None):
    url = f"{INGESTION_URL}/documents/{doc_id}"
    if collection:
        url += f"?collection={collection}"
    try:
        return await state["client"].request_json(
            "DELETE", url, service="ingestion", timeout=30.0, retries=1
        )
    except ServiceError as exc:
        raise HTTPException(status_code=exc.status if exc.status >= 400 else 503, detail=exc.detail) from exc
