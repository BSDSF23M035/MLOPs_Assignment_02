"""Pydantic request/response contracts shared across services."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=128)
    text_type: Literal["query", "document"] = "document"


class EmbedResponse(BaseModel):
    embeddings: list[list[float]]
    model: str
    dim: int
    latency_ms: float


class SearchRequest(BaseModel):
    vector: list[float]
    top_k: int = Field(default=5, ge=1, le=50)
    collection: str | None = None
    doc_ids: list[str] | None = None
    score_threshold: float | None = None
    question: str | None = None


class SearchHit(BaseModel):
    id: str
    score: float
    text: str
    doc_id: str
    title: str
    page: int | None = None
    section: str | None = None
    policy_type: str | None = None
    collection: str


class SearchResponse(BaseModel):
    results: list[SearchHit]
    latency_ms: float
    collection: str


class ContextItem(BaseModel):
    text: str
    doc_id: str
    title: str
    page: int | None = None
    section: str | None = None
    score: float = 0.0


class GenerateRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    contexts: list[ContextItem] = Field(default_factory=list)
    model: str | None = None


class Citation(BaseModel):
    index: int
    doc_id: str
    title: str
    page: int | None = None
    section: str | None = None
    score: float = 0.0


class GenerateResponse(BaseModel):
    answer: str
    abstained: bool
    citations: list[Citation]
    model: str
    usage: dict[str, int]
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    top_k: int = Field(default=0, ge=0, le=20)
    collection: str | None = None
    doc_ids: list[str] | None = None
    use_cache: bool = True


class SourceRef(BaseModel):
    index: int
    doc_id: str
    title: str
    page: int | None = None
    section: str | None = None
    score: float = 0.0
    cited: bool = False
    text: str | None = None


class Timings(BaseModel):
    embedding_ms: float = 0.0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0


class QueryResponse(BaseModel):
    request_id: str
    question: str
    answer: str
    abstained: bool
    sources: list[SourceRef]
    timings: Timings
    model: str
    cached: bool = False
    usage: dict[str, int] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    paths: list[str] | None = None
    collection: str | None = None
    chunk_size: int = Field(default=0, ge=0, le=2048)
    chunk_overlap_percent: float = Field(default=-1.0, ge=-1.0, le=50.0)
    force: bool = False
    reindex: bool = False


class IngestResponse(BaseModel):
    job_id: str
    status: str
    collection: str
    documents: list[str]


class JobStatus(BaseModel):
    job_id: str
    status: str
    collection: str
    documents: list[str] = Field(default_factory=list)
    processed: int = 0
    total: int = 0
    chunks: int = 0
    skipped: int = 0
    failed: int = 0
    errors: list[str] = Field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""


class DocumentInfo(BaseModel):
    doc_id: str
    title: str
    file_hash: str
    collection: str
    pages: int = 0
    chunks: int = 0
    ingested_at: str
    chunk_size: int = 0
    chunk_overlap_percent: float = 0.0
    status: str = "indexed"


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    components: dict[str, Any] = Field(default_factory=dict)
