"""Offline ingestion pipeline: parse -> chunk -> embed -> index into Qdrant.

The service is stateless apart from Redis (job state, locks, index version) and
the shared PDF/text volumes, so it can be scaled horizontally. Each job runs in
the replica that received it; multiple replicas process different documents in
parallel.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import redis.asyncio as redis
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qmodels

from services.common.config import (
    SERVICE_VERSION,
    env_bool,
    env_float,
    env_int,
    env_str,
)
from services.common.health import health_payload, metrics_response
from services.common.http import ServiceClient
from services.common.logging import setup_logging
from services.common.metrics import (
    INDEX_VERSION,
    INGEST_FAILURES,
    INGESTED_CHUNKS,
    QDRANT_POINTS,
    STAGE_LATENCY,
    init_service_info,
)
from services.common.middleware import ObservabilityMiddleware
from services.common.schemas import (
    DocumentInfo,
    IngestRequest,
    IngestResponse,
    JobStatus,
)
from services.common.text import (
    chunk_text,
    clean_text,
    content_hash,
    detect_section,
    doc_id_from_hash,
    file_sha256,
    parse_page_sidecar,
    point_id,
)

SERVICE = "ingestion"
logger = setup_logging(SERVICE, env_str("LOG_LEVEL", "INFO"))

QDRANT_URLS = [
    url.strip()
    for url in env_str("QDRANT_URLS", env_str("QDRANT_URL", "http://qdrant:6333")).split(",")
    if url.strip()
]
QDRANT_API_KEY = env_str("QDRANT_API_KEY", "") or None
COLLECTION = env_str("COLLECTION_NAME", "insurance_policies")
REGISTRY_COLLECTION = env_str("REGISTRY_COLLECTION", "rag_documents")
EMBEDDING_URL = env_str("EMBEDDING_URL", "http://lb:8081/embedding").rstrip("/")
EMBEDDING_DIM = env_int("EMBEDDING_DIM", 384)
REDIS_URL = env_str("REDIS_URL", "redis://redis:6379/0")
POLICY_DIR = Path(env_str("POLICY_DIR", "/data/policies"))
TEXT_DIR = Path(env_str("TEXT_DIR", "/data/text"))
UPLOAD_DIR = Path(env_str("UPLOAD_DIR", "/data/uploads"))
CHUNK_SIZE = env_int("CHUNK_SIZE", 512)
CHUNK_OVERLAP_PERCENT = env_float("CHUNK_OVERLAP_PERCENT", 10.0)
SHARD_NUMBER = env_int("QDRANT_SHARD_NUMBER", 2)
REPLICATION_FACTOR = env_int("QDRANT_REPLICATION_FACTOR", 1)
WRITE_CONSISTENCY = env_int("QDRANT_WRITE_CONSISTENCY_FACTOR", 1)
MAX_CHUNKS_PER_BATCH = env_int("MAX_CHUNKS_PER_BATCH", 64)
MAX_CONCURRENT_JOBS = env_int("MAX_CONCURRENT_JOBS", 2)
ENABLE_OCR = env_bool("ENABLE_OCR", False)
OCR_DPI = env_int("OCR_DPI", 200)
JOB_TTL_SECONDS = env_int("JOB_TTL_SECONDS", 7 * 24 * 3600)

TITLE_MAP = {
    "Motor-Insurance-Policy-Wording": "Motor Insurance Policy Wording (Private Car)",
    "Home-Insurance-Policy-Wording": "Home Insurance Policy Wording",
    "Personal-Accident-Insurance-Policy-Wording": "Personal Accident Insurance Policy Wording",
    "Domestic-Air-Travel-Policy-Wording": "Domestic Air Travel Policy Wording",
    "International-Air-Travel-Policy-Wording": "International Air Travel Policy Wording",
}
POLICY_TYPE_MAP = {
    "Motor": "motor",
    "Home": "home",
    "Personal": "personal_accident",
    "Domestic": "domestic_travel",
    "International": "international_travel",
}

state: dict = {
    "qdrant": [],
    "cursor": 0,
    "redis": None,
    "jobs": {},
    "service_client": None,
    "semaphore": None,
    "ocr": None,
}


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def friendly_title(path: Path) -> str:
    return TITLE_MAP.get(path.stem, path.stem.replace("-", " ").replace("_", " ").title())


def policy_type(path: Path) -> str:
    for prefix, value in POLICY_TYPE_MAP.items():
        if path.stem.startswith(prefix):
            return value
    return "other"


def _next_qdrant() -> AsyncQdrantClient:
    clients = state["qdrant"]
    client = clients[state["cursor"] % len(clients)]
    state["cursor"] += 1
    return client


async def _redis_call(coro):
    """Run a Redis coroutine, returning None when Redis is unavailable."""
    try:
        return await coro
    except Exception as exc:  # noqa: BLE001
        logger.warning("redis operation failed", extra={"error_type": type(exc).__name__})
        return None


# ---------------------------------------------------------------------------
# Job store
# ---------------------------------------------------------------------------
def _job_key(job_id: str) -> str:
    return f"rag:job:{job_id}"


async def create_job(job: dict) -> None:
    state["jobs"][job["job_id"]] = job
    redis_client = state["redis"]
    if redis_client is not None:
        payload = {key: json.dumps(value) if isinstance(value, list | dict) else str(value) for key, value in job.items()}
        await _redis_call(redis_client.hset(_job_key(job["job_id"]), mapping=payload))
        await _redis_call(redis_client.expire(_job_key(job["job_id"]), JOB_TTL_SECONDS))
        await _redis_call(redis_client.zadd("rag:jobs", {job["job_id"]: time.time()}))
        await _redis_call(redis_client.expire("rag:jobs", JOB_TTL_SECONDS))


async def update_job(job_id: str, **fields: Any) -> dict:
    job = state["jobs"].get(job_id, {"job_id": job_id})
    job.update(fields)
    job["updated_at"] = now_iso()
    state["jobs"][job_id] = job

    redis_client = state["redis"]
    if redis_client is not None:
        payload = {key: json.dumps(value) if isinstance(value, list | dict) else str(value) for key, value in fields.items()}
        payload["updated_at"] = job["updated_at"]
        await _redis_call(redis_client.hset(_job_key(job_id), mapping=payload))
        await _redis_call(redis_client.expire(_job_key(job_id), JOB_TTL_SECONDS))
    return job


def _deserialize_job(data: dict) -> dict:
    result = dict(data)
    for field in ("documents", "errors"):
        if isinstance(result.get(field), str):
            try:
                result[field] = json.loads(result[field])
            except json.JSONDecodeError:
                result[field] = []
    for field in ("processed", "total", "chunks", "skipped", "failed"):
        try:
            result[field] = int(result.get(field, 0) or 0)
        except (TypeError, ValueError):
            result[field] = 0
    return result


async def get_job(job_id: str) -> dict | None:
    redis_client = state["redis"]
    if redis_client is not None:
        data = await _redis_call(redis_client.hgetall(_job_key(job_id)))
        if data:
            return _deserialize_job(data)
    return state["jobs"].get(job_id)


async def list_jobs(limit: int = 20) -> list[dict]:
    redis_client = state["redis"]
    if redis_client is not None:
        ids = await _redis_call(redis_client.zrevrange("rag:jobs", 0, limit - 1))
        if ids:
            jobs = []
            for job_id in ids:
                job = await get_job(job_id)
                if job:
                    jobs.append(job)
            return jobs
    return sorted(state["jobs"].values(), key=lambda item: item.get("created_at", ""), reverse=True)[:limit]


# ---------------------------------------------------------------------------
# Qdrant setup / registry
# ---------------------------------------------------------------------------
async def ensure_collection(collection: str) -> None:
    """Create a collection (and its payload indexes) if it does not exist.

    Called at startup for the default collections and on demand for experiment
    or evaluation collections selected through the ingestion API.
    """
    client = _next_qdrant()
    if await client.collection_exists(collection):
        return
    if collection == REGISTRY_COLLECTION:
        vectors = qmodels.VectorParams(size=1, distance=qmodels.Distance.DOT)
    else:
        vectors = qmodels.VectorParams(size=EMBEDDING_DIM, distance=qmodels.Distance.COSINE)
    kwargs: dict[str, Any] = {"vectors_config": vectors}
    if collection != REGISTRY_COLLECTION:
        kwargs.update(
            shard_number=SHARD_NUMBER,
            replication_factor=REPLICATION_FACTOR,
            write_consistency_factor=WRITE_CONSISTENCY,
        )
    try:
        await client.create_collection(collection, **kwargs)
    except Exception as exc:  # noqa: BLE001 - concurrent replica may have won the race
        if "already exists" not in str(exc).lower():
            raise
    logger.info(
        "created qdrant collection",
        extra={"collection": collection, "event": "collection_created"},
    )
    fields = (
        (("doc_id", qmodels.PayloadSchemaType.KEYWORD),)
        if collection == REGISTRY_COLLECTION
        else (
            ("doc_id", qmodels.PayloadSchemaType.KEYWORD),
            ("content_hash", qmodels.PayloadSchemaType.KEYWORD),
            ("policy_type", qmodels.PayloadSchemaType.KEYWORD),
            ("page", qmodels.PayloadSchemaType.INTEGER),
        )
    )
    for field_name, schema in fields:
        try:
            await client.create_payload_index(collection, field_name=field_name, field_schema=schema)
        except Exception:  # index already exists
            pass


async def ensure_qdrant() -> None:
    for collection in (COLLECTION, REGISTRY_COLLECTION):
        await ensure_collection(collection)


def registry_point_id(doc_id: str) -> str:
    return point_id(doc_id, 0, "registry")


async def get_registry_entry(doc_id: str) -> dict | None:
    client = _next_qdrant()
    points = await client.retrieve(
        collection_name=REGISTRY_COLLECTION,
        ids=[registry_point_id(doc_id)],
        with_payload=True,
        with_vectors=False,
    )
    if not points:
        return None
    return dict(points[0].payload or {})


async def upsert_registry(entry: dict) -> None:
    client = _next_qdrant()
    await client.upsert(
        collection_name=REGISTRY_COLLECTION,
        points=[
            qmodels.PointStruct(
                id=registry_point_id(entry["doc_id"]),
                vector=[0.0],
                payload=entry,
            )
        ],
        wait=True,
    )


async def delete_document(doc_id: str, collection: str) -> int:
    client = _next_qdrant()
    count_before = await client.count(collection_name=collection, exact=True)
    await client.delete(
        collection_name=collection,
        points_selector=qmodels.FilterSelector(
            filter=qmodels.Filter(
                must=[qmodels.FieldCondition(key="doc_id", match=qmodels.MatchValue(value=doc_id))]
            )
        ),
        wait=True,
    )
    await client.delete(
        collection_name=REGISTRY_COLLECTION,
        points_selector=[registry_point_id(doc_id)],
        wait=True,
    )
    count_after = await client.count(collection_name=collection, exact=True)
    await bump_index_version()
    return max(0, count_before.count - count_after.count)


async def bump_index_version() -> int:
    redis_client = state["redis"]
    version = 0
    if redis_client is not None:
        value = await _redis_call(redis_client.incr("rag:index_version"))
        if value is not None:
            version = int(value)
            await _redis_call(redis_client.expire("rag:index_version", 30 * 24 * 3600))
    INDEX_VERSION.set(version)
    return version


async def current_index_version() -> int:
    redis_client = state["redis"]
    if redis_client is not None:
        value = await _redis_call(redis_client.get("rag:index_version"))
        if value is not None:
            return int(value)
    return 0


# ---------------------------------------------------------------------------
# Parsing / OCR
# ---------------------------------------------------------------------------
def _ocr_page(path: Path, page_index: int) -> str:
    """Optional OCR fallback for scanned PDFs (requires rapidocr + pymupdf)."""
    try:
        import pymupdf
        from rapidocr_onnxruntime import RapidOCR
    except Exception as exc:  # noqa: BLE001
        logger.error("OCR requested but dependencies are unavailable", extra={"error_type": type(exc).__name__})
        return ""
    if state["ocr"] is None:
        state["ocr"] = RapidOCR()
    try:
        document = pymupdf.open(path)
        pixmap = document[page_index].get_pixmap(dpi=OCR_DPI, colorspace=pymupdf.csGRAY)
        result, _ = state["ocr"](pixmap.tobytes("png"))
        document.close()
        if not result:
            return ""
        return "\n".join(line[1] for line in result)
    except Exception as exc:  # noqa: BLE001
        logger.error("OCR failed", extra={"error_type": type(exc).__name__})
        return ""


def load_pages(path: Path) -> tuple[list[tuple[int, str]], str]:
    """Return (page_number, text) pairs, preferring committed text sidecars."""
    sidecar = TEXT_DIR / f"{path.stem}.txt"
    if sidecar.exists():
        return parse_page_sidecar(sidecar.read_text(encoding="utf-8")), "sidecar"

    if path.suffix.lower() == ".txt":
        return parse_page_sidecar(path.read_text(encoding="utf-8")), "text"

    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: list[tuple[int, str]] = []
    for index, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if not text.strip() and ENABLE_OCR:
            text = _ocr_page(path, index)
        pages.append((index + 1, text))
    return pages, "pdf"


# ---------------------------------------------------------------------------
# Ingestion core
# ---------------------------------------------------------------------------
async def embed_texts(texts: list[str]) -> list[list[float]]:
    client: ServiceClient = state["service_client"]
    response = await client.request_json(
        "POST",
        f"{EMBEDDING_URL}/embed",
        service="embedding",
        json={"texts": texts, "text_type": "document"},
        timeout=180.0,
        retries=3,
    )
    embeddings = response.get("embeddings", [])
    if len(embeddings) != len(texts):
        raise RuntimeError(f"embedding count mismatch: {len(embeddings)} != {len(texts)}")
    return embeddings


async def ingest_document(
    job: dict,
    path: Path,
    collection: str,
    chunk_size: int,
    overlap_percent: float,
    force: bool,
) -> dict:
    started = time.perf_counter()
    file_hash = file_sha256(path)
    doc_id = doc_id_from_hash(file_hash)
    title = friendly_title(path)

    redis_client = state["redis"]
    lock_key = f"rag:lock:{collection}:{doc_id}"
    lock_value = job["job_id"]
    acquired = True
    if redis_client is not None:
        acquired = bool(await _redis_call(redis_client.set(lock_key, lock_value, nx=True, ex=3600)))

    if not acquired:
        logger.info("document is already being ingested", extra={"doc_id": doc_id, "collection": collection})
        return {"status": "skipped", "doc_id": doc_id, "title": title, "chunks": 0, "reason": "concurrent ingestion"}

    try:
        existing = await get_registry_entry(doc_id)
        if existing and existing.get("file_hash") == file_hash and not force:
            logger.info("duplicate document skipped", extra={"doc_id": doc_id, "collection": collection})
            return {"status": "duplicate", "doc_id": doc_id, "title": title, "chunks": 0}

        if existing:
            await delete_document(doc_id, collection)

        pages, parser = load_pages(path)
        chunk_records: list[dict] = []
        for page_number, page_text in pages:
            page_text = clean_text(page_text)
            if len(page_text) < 20:
                continue
            section = detect_section(page_text)
            for chunk in chunk_text(page_text, chunk_size=chunk_size, overlap_percent=overlap_percent):
                chunk_hash = content_hash(chunk["text"])
                chunk_records.append(
                    {
                        "text": chunk["text"],
                        "tokens": chunk["token_count"],
                        "page": page_number,
                        "section": section,
                        "hash": chunk_hash,
                        "chunk_index": len(chunk_records),
                    }
                )

        if not chunk_records:
            raise ValueError(
                "no extractable text (the PDF may be scanned; enable OCR or provide a text sidecar)"
            )

        logger.info(
            "parsed document",
            extra={
                "doc_id": doc_id,
                "title": title,
                "chunks": len(chunk_records),
                "collection": collection,
                "event": f"parser={parser}",
            },
        )

        indexed = 0
        for start in range(0, len(chunk_records), MAX_CHUNKS_PER_BATCH):
            batch = chunk_records[start : start + MAX_CHUNKS_PER_BATCH]
            # Prefix the document title so near-identical policy wordings (for
            # example domestic vs international travel) remain distinguishable.
            embeddings = await embed_texts([f"{title}\n{record['text']}" for record in batch])
            points = []
            for record, vector in zip(batch, embeddings, strict=False):
                points.append(
                    qmodels.PointStruct(
                        id=point_id(doc_id, record["chunk_index"], record["hash"]),
                        vector=vector,
                        payload={
                            "doc_id": doc_id,
                            "title": title,
                            "page": record["page"],
                            "section": record["section"],
                            "policy_type": policy_type(path),
                            "chunk_index": record["chunk_index"],
                            "content_hash": record["hash"],
                            "token_count": record["tokens"],
                            "text": record["text"],
                            "source_file": path.name,
                            "collection": collection,
                            "ingested_at": now_iso(),
                        },
                    )
                )
            client = _next_qdrant()
            await client.upsert(collection_name=collection, points=points, wait=True)
            indexed += len(points)
            INGESTED_CHUNKS.labels(collection=collection).inc(len(points))
            await update_job(
                job["job_id"],
                processed=int(job.get("processed", 0)),
                chunks=indexed,
            )

        entry = {
            "doc_id": doc_id,
            "title": title,
            "file_hash": file_hash,
            "collection": collection,
            "pages": len(pages),
            "chunks": len(chunk_records),
            "ingested_at": now_iso(),
            "chunk_size": chunk_size,
            "chunk_overlap_percent": overlap_percent,
            "status": "indexed",
            "source_file": path.name,
        }
        await upsert_registry(entry)
        elapsed = time.perf_counter() - started
        STAGE_LATENCY.labels(stage="ingestion").observe(elapsed)

        try:
            client = _next_qdrant()
            count = await client.count(collection_name=collection, exact=True)
            QDRANT_POINTS.set(count.count)
        except Exception:  # noqa: BLE001
            pass

        logger.info(
            "document indexed",
            extra={
                "doc_id": doc_id,
                "title": title,
                "chunks": len(chunk_records),
                "collection": collection,
                "latency_ms": round(elapsed * 1000, 2),
            },
        )
        return {
            "status": "indexed",
            "doc_id": doc_id,
            "title": title,
            "chunks": len(chunk_records),
            "pages": len(pages),
            "parser": parser,
        }
    finally:
        if redis_client is not None:
            try:
                value = await redis_client.get(lock_key)
                if value == lock_value:
                    await redis_client.delete(lock_key)
            except Exception:  # noqa: BLE001
                pass


async def run_job(
    job: dict,
    paths: list[Path],
    collection: str,
    chunk_size: int,
    overlap_percent: float,
    force: bool,
) -> None:
    semaphore: asyncio.Semaphore = state["semaphore"]
    async with semaphore:
        await update_job(
            job["job_id"],
            status="running",
            total=len(paths),
            documents=[path.name for path in paths],
        )
        indexed = 0
        skipped = 0
        failed = 0
        chunks = 0
        errors: list[str] = []

        for index, path in enumerate(paths, start=1):
            try:
                result = await ingest_document(
                    job, path, collection, chunk_size, overlap_percent, force
                )
                if result["status"] == "indexed":
                    indexed += 1
                    chunks += int(result.get("chunks", 0))
                else:
                    skipped += 1
            except Exception as exc:  # noqa: BLE001
                failed += 1
                INGEST_FAILURES.inc()
                message = f"{path.name}: {type(exc).__name__}: {exc}"
                errors.append(message[:500])
                logger.exception(
                    "document ingestion failed",
                    extra={"error_type": type(exc).__name__, "doc_id": path.name},
                )
            await update_job(
                job["job_id"],
                processed=index,
                chunks=chunks,
                skipped=skipped,
                failed=failed,
                errors=errors,
            )

        await bump_index_version()
        if failed and not indexed:
            status = "failed"
        elif failed:
            status = "partial"
        else:
            status = "completed"
        job.update(chunks=chunks, skipped=skipped, failed=failed, errors=errors)
        await update_job(
            job["job_id"],
            status=status,
            chunks=chunks,
            skipped=skipped,
            failed=failed,
            errors=errors,
        )
        logger.info(
            "ingestion job finished",
            extra={
                "job_id": job["job_id"],
                "chunks": chunks,
                "collection": collection,
                "event": f"indexed={indexed} skipped={skipped} failed={failed}",
            },
        )


def resolve_paths(requested: list[str] | None) -> list[Path]:
    if not requested:
        paths = sorted(POLICY_DIR.glob("*.pdf"))
        if not paths:
            raise HTTPException(status_code=404, detail=f"no PDFs found in {POLICY_DIR}")
        return paths

    allowed_roots = [POLICY_DIR.resolve(), UPLOAD_DIR.resolve()]
    resolved: list[Path] = []
    for raw in requested:
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = (POLICY_DIR / candidate).resolve()
        else:
            candidate = candidate.resolve()
        if not any(candidate == root or root in candidate.parents for root in allowed_roots):
            raise HTTPException(status_code=400, detail=f"path outside allowed directories: {raw}")
        if not candidate.exists() or not candidate.is_file():
            raise HTTPException(status_code=404, detail=f"file not found: {raw}")
        if candidate.suffix.lower() not in {".pdf", ".txt"}:
            raise HTTPException(status_code=415, detail=f"unsupported file type: {candidate.suffix}")
        resolved.append(candidate)
    return resolved


def validate_collection(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", name):
        raise HTTPException(status_code=400, detail="invalid collection name")
    return name


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_service_info(SERVICE, SERVICE_VERSION)
    state["semaphore"] = asyncio.Semaphore(MAX_CONCURRENT_JOBS)
    state["service_client"] = ServiceClient(timeout_seconds=180.0, max_connections=50)
    state["qdrant"] = [
        AsyncQdrantClient(url=url, api_key=QDRANT_API_KEY, timeout=60) for url in QDRANT_URLS
    ]
    try:
        state["redis"] = redis.from_url(REDIS_URL, decode_responses=True)
        await asyncio.wait_for(state["redis"].ping(), timeout=5)
        logger.info("redis connected", extra={"event": "redis_connected"})
    except Exception as exc:  # noqa: BLE001
        state["redis"] = None
        logger.warning("redis unavailable; using in-memory job state", extra={"error_type": type(exc).__name__})

    await ensure_qdrant()
    await bump_index_version()
    logger.info(
        "ingestion service ready",
        extra={"collection": COLLECTION, "chunk_size": CHUNK_SIZE, "event": "ready"},
    )
    yield
    if state["service_client"]:
        await state["service_client"].close()
    for client in state["qdrant"]:
        await client.close()
    if state["redis"] is not None:
        await state["redis"].aclose()


app = FastAPI(
    title="RAGOps Ingestion Service",
    version=SERVICE_VERSION,
    description="Offline ingestion pipeline with deduplication, incremental indexing and OCR fallback.",
    lifespan=lifespan,
)
app.add_middleware(ObservabilityMiddleware, service=SERVICE)


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.get("/health")
async def health():
    components: dict[str, Any] = {"collection": COLLECTION, "redis": state["redis"] is not None}
    ok = True
    try:
        client = _next_qdrant()
        components["qdrant"] = await client.collection_exists(COLLECTION)
        components["registry"] = await client.collection_exists(REGISTRY_COLLECTION)
        ok = bool(components["qdrant"] and components["registry"])
    except Exception as exc:  # noqa: BLE001
        components["qdrant_error"] = f"{type(exc).__name__}: {exc}"
        ok = False
    try:
        response = await state["service_client"].request_json(
            "GET", f"{EMBEDDING_URL}/health", service="embedding", timeout=3.0, retries=0
        )
        components["embedding"] = response.get("components", {})
        ok = ok and response.get("status") == "ok"
    except Exception as exc:  # noqa: BLE001
        components["embedding_error"] = f"{type(exc).__name__}: {exc}"
        ok = False
    return health_payload(SERVICE, components, ok=ok)


@app.get("/metrics")
async def metrics():
    return metrics_response()


@app.post("/ingest", response_model=IngestResponse, status_code=202)
async def start_ingestion(request: IngestRequest, background_tasks: BackgroundTasks):
    paths = resolve_paths(request.paths)
    collection = validate_collection(request.collection or COLLECTION)
    await ensure_collection(collection)
    chunk_size = request.chunk_size or CHUNK_SIZE
    overlap = (
        request.chunk_overlap_percent
        if request.chunk_overlap_percent >= 0
        else CHUNK_OVERLAP_PERCENT
    )
    job = {
        "job_id": uuid.uuid4().hex[:16],
        "status": "queued",
        "collection": collection,
        "documents": [path.name for path in paths],
        "processed": 0,
        "total": len(paths),
        "chunks": 0,
        "skipped": 0,
        "failed": 0,
        "errors": [],
        "created_at": now_iso(),
        "updated_at": now_iso(),
    }
    await create_job(job)
    background_tasks.add_task(
        run_job, job, paths, collection, chunk_size, overlap, request.force or request.reindex
    )
    logger.info(
        "ingestion job queued",
        extra={"job_id": job["job_id"], "collection": collection, "chunks": 0},
    )
    return IngestResponse(
        job_id=job["job_id"],
        status="queued",
        collection=collection,
        documents=job["documents"],
    )


@app.post("/ingest/upload", response_model=IngestResponse, status_code=202)
async def upload_and_ingest(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    collection: str | None = None,
    chunk_size: int = 0,
    chunk_overlap_percent: float = -1.0,
    force: bool = False,
):
    filename = Path(file.filename or "").name
    if not filename:
        raise HTTPException(status_code=400, detail="missing filename")
    if Path(filename).suffix.lower() not in {".pdf", ".txt"}:
        raise HTTPException(status_code=415, detail="only PDF and TXT files are accepted")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    destination = (UPLOAD_DIR / filename).resolve()
    if UPLOAD_DIR.resolve() not in destination.parents:
        raise HTTPException(status_code=400, detail="invalid filename")
    content = await file.read()
    if len(content) > 100 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="file exceeds 100 MB")
    destination.write_bytes(content)

    resolved_collection = validate_collection(collection or COLLECTION)
    job = {
        "job_id": uuid.uuid4().hex[:16],
        "status": "queued",
        "collection": resolved_collection,
        "documents": [destination.name],
        "processed": 0,
        "total": 1,
        "chunks": 0,
        "skipped": 0,
        "failed": 0,
        "errors": [],
        "created_at": now_iso(),
        "updated_at": now_iso(),
    }
    await create_job(job)
    background_tasks.add_task(
        run_job,
        job,
        [destination],
        resolved_collection,
        chunk_size or CHUNK_SIZE,
        chunk_overlap_percent if chunk_overlap_percent >= 0 else CHUNK_OVERLAP_PERCENT,
        force,
    )
    return IngestResponse(
        job_id=job["job_id"],
        status="queued",
        collection=resolved_collection,
        documents=job["documents"],
    )


@app.get("/jobs/{job_id}", response_model=JobStatus)
async def job_status(job_id: str):
    job = await get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job not found")
    return JobStatus(**job)


@app.get("/jobs", response_model=list[JobStatus])
async def jobs(limit: int = 20):
    return [JobStatus(**job) for job in await list_jobs(limit=min(max(limit, 1), 100))]


@app.get("/documents", response_model=list[DocumentInfo])
async def documents(collection: str | None = None):
    client = _next_qdrant()
    points, _ = await client.scroll(
        collection_name=REGISTRY_COLLECTION,
        limit=1000,
        with_payload=True,
        with_vectors=False,
    )
    result = []
    for point in points:
        payload = point.payload or {}
        if collection and payload.get("collection") != collection:
            continue
        try:
            result.append(DocumentInfo(**payload))
        except Exception:  # noqa: BLE001
            continue
    return result


@app.delete("/documents/{doc_id}")
async def remove_document(doc_id: str, collection: str | None = None):
    if not re.fullmatch(r"[a-f0-9]{8,64}", doc_id):
        raise HTTPException(status_code=400, detail="invalid document id")
    deleted = await delete_document(doc_id, validate_collection(collection or COLLECTION))
    return {"doc_id": doc_id, "deleted_chunks": deleted}
