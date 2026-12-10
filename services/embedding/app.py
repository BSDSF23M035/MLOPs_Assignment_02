"""Embedding service: open-source sentence embedding model behind REST.

Uses fastembed (ONNX) so the container stays small and CPU-only. Query and
document embeddings use the model's recommended prefixes, which is essential
for BGE-style retrieval models.
"""
from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastembed import TextEmbedding

from services.common.config import SERVICE_VERSION, env_int, env_str
from services.common.health import health_payload, metrics_response
from services.common.logging import setup_logging
from services.common.metrics import EMBEDDING_BATCH, STAGE_LATENCY, init_service_info
from services.common.middleware import ObservabilityMiddleware
from services.common.schemas import EmbedRequest, EmbedResponse

SERVICE = "embedding"
logger = setup_logging(SERVICE, env_str("LOG_LEVEL", "INFO"))

MODEL_NAME = env_str("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
CACHE_DIR = env_str("FASTEMBED_CACHE_PATH", "/models")
BATCH_SIZE = env_int("EMBEDDING_BATCH_SIZE", 32)
MAX_CONCURRENCY = env_int("EMBEDDING_MAX_CONCURRENCY", 1)
THREADS = env_int("EMBEDDING_THREADS", 1)
# BGE models are trained with an asymmetric query instruction. fastembed 0.4.2
# does not add it automatically, so the service applies it for query vectors.
QUERY_PREFIX = env_str(
    "EMBEDDING_QUERY_PREFIX",
    "Represent this sentence for searching relevant passages: ",
)

state: dict = {"model": None, "dim": 0, "ready": False}
_model_lock = asyncio.Lock()


def _load_model() -> TextEmbedding:
    # One thread per replica keeps a scaled deployment from oversubscribing the
    # host CPU; the model is small enough that per-query latency stays low.
    return TextEmbedding(model_name=MODEL_NAME, cache_dir=CACHE_DIR, threads=THREADS)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_service_info(SERVICE, SERVICE_VERSION)
    logger.info("loading embedding model", extra={"model": MODEL_NAME})
    started = time.perf_counter()
    model = await asyncio.to_thread(_load_model)
    probe = await asyncio.to_thread(lambda: list(model.embed(["dimension probe"]))[0].tolist())
    state.update(model=model, dim=len(probe), ready=True)
    logger.info(
        "embedding model ready",
        extra={"model": MODEL_NAME, "latency_ms": round((time.perf_counter() - started) * 1000, 2)},
    )
    yield
    state.update(model=None, ready=False)


app = FastAPI(
    title="RAGOps Embedding Service",
    version=SERVICE_VERSION,
    description="Open-source embedding model (BGE small) with query/document prefixes.",
    lifespan=lifespan,
)
app.add_middleware(ObservabilityMiddleware, service=SERVICE)


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.get("/health")
async def health():
    ok = bool(state["ready"])
    return health_payload(
        SERVICE,
        {"model": MODEL_NAME, "model_loaded": ok, "dim": state["dim"]},
        ok=ok,
    )


@app.get("/metrics")
async def metrics():
    return metrics_response()


@app.post("/embed", response_model=EmbedResponse)
async def embed(request: EmbedRequest):
    if not state["ready"]:
        raise HTTPException(status_code=503, detail="embedding model is still loading")
    if len(request.texts) > 128:
        raise HTTPException(status_code=422, detail="maximum 128 texts per request")

    started = time.perf_counter()

    def encode() -> list[list[float]]:
        model: TextEmbedding = state["model"]
        if request.text_type == "query":
            texts = [f"{QUERY_PREFIX}{text}" for text in request.texts]
        else:
            texts = request.texts
        vectors = list(model.embed(texts, batch_size=BATCH_SIZE))
        return [vector.tolist() for vector in vectors]

    try:
        async with _model_lock:
            embeddings = await asyncio.to_thread(encode)
    except Exception as exc:  # noqa: BLE001
        logger.exception("embedding failed", extra={"error_type": type(exc).__name__})
        raise HTTPException(status_code=500, detail="embedding failed") from exc

    elapsed_ms = (time.perf_counter() - started) * 1000
    STAGE_LATENCY.labels(stage="embedding").observe(elapsed_ms / 1000)
    EMBEDDING_BATCH.observe(len(request.texts))
    logger.info(
        "embedded texts",
        extra={"stage": "embedding", "latency_ms": round(elapsed_ms, 2), "chunks": len(request.texts)},
    )
    return EmbedResponse(
        embeddings=embeddings,
        model=MODEL_NAME,
        dim=state["dim"],
        latency_ms=round(elapsed_ms, 2),
    )
