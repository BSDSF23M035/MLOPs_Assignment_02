# API Reference

Base URL for the demo stack: `http://localhost:8080` (nginx → gateway replicas).
Interactive OpenAPI: `GET /docs`, `GET /redoc`, `GET /openapi.json`.

All responses are JSON. Errors use FastAPI’s standard shape:

```json
{"detail": "human readable message"}
```

`X-Request-ID` is accepted from callers and always returned. If absent, a new
16-character id is generated and propagated to every downstream service and log
line.

---

## `POST /v1/query`

Run the full RAG pipeline.

### Request

| Field | Type | Default | Notes |
|---|---|---|---|
| `question` | string | required | 2–4000 characters |
| `top_k` | int | `TOP_K` (5) | 0 means use the server default; max 20 |
| `collection` | string | `insurance_policies` | Qdrant collection |
| `doc_ids` | array[string] | null | restrict retrieval to documents |
| `use_cache` | bool | `true` | Redis response cache |

```bash
curl -s http://localhost:8080/v1/query \
  -H 'Content-Type: application/json' \
  -H 'X-Request-ID: demo-123' \
  -d '{
    "question": "What is the deductible for atmospheric disturbance under the home policy?",
    "top_k": 5
  }'
```

### Response

| Field | Type | Description |
|---|---|---|
| `request_id` | string | correlation id |
| `question` | string | echoed question |
| `answer` | string | grounded answer with `[n]` citations |
| `abstained` | bool | true when the system refused to answer |
| `sources` | array | retrieval hits; `cited` marks sources used by the answer; `text` is the chunk used for evaluation |
| `timings` | object | `embedding_ms`, `retrieval_ms`, `generation_ms`, `total_ms` |
| `model` | string | LLM model or `mock-extractive` |
| `cached` | bool | true for a Redis cache hit |
| `usage` | object | `input_tokens`, `output_tokens`, `total_tokens` |

Example:

```json
{
  "request_id": "demo-123",
  "question": "What is the deductible for atmospheric disturbance under the home policy?",
  "answer": "Each and every loss under the atmospheric disturbance clause is subject to a deductible of Rs. 25,000 [1].",
  "abstained": false,
  "sources": [
    {
      "index": 1,
      "doc_id": "c0f9b1a3d4e5f607",
      "title": "Home Insurance Policy Wording",
      "page": 14,
      "section": "ATMOSPHERIC DISTURBANCE",
      "score": 0.71,
      "cited": true,
      "text": "Each and every loss hereunder is subject to a deductible of Rs. 25,000..."
    }
  ],
  "timings": {"embedding_ms": 18.0, "retrieval_ms": 11.2, "generation_ms": 742.5, "total_ms": 772.0},
  "model": "llama-3.3-70b-versatile",
  "cached": false,
  "usage": {"input_tokens": 1840, "output_tokens": 42, "total_tokens": 1882}
}
```

### Status codes

| Status | Meaning |
|---|---|
| `200` | answer or abstention |
| `422` | invalid request body |
| `503` | a dependency is unavailable, LLM is not configured, or the server is busy |

### Abstention

The generator abstains when:

- no contexts were retrieved;
- the best retrieval score is below `ABSTAIN_THRESHOLD` (default `0.30`);
- the LLM determines the context is insufficient (it is instructed to use a
  fixed sentence, and the marker is detected server-side).

Abstention response:

```json
{
  "answer": "I cannot answer this from the available policy documents.",
  "abstained": true,
  "sources": [],
  "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
}
```

---

## `POST /v1/ingest`

Queue ingestion of PDFs already present in the container’s `data/policies`
directory, or explicit paths under `data/policies` / `data/uploads`.

```json
{
  "paths": null,
  "collection": "insurance_policies",
  "chunk_size": 512,
  "chunk_overlap_percent": 10,
  "force": false,
  "reindex": false
}
```

| Field | Notes |
|---|---|
| `paths` | null = all `data/policies/*.pdf`; relative paths resolve under `data/policies` |
| `collection` | validated `[A-Za-z0-9_-]{1,80}` |
| `chunk_size` | 0 = server default |
| `chunk_overlap_percent` | -1 = server default |
| `force` / `reindex` | re-index even when the file hash is unchanged |

Response `202`:

```json
{"job_id": "3f9c1a2b7d4e5f60", "status": "queued", "collection": "insurance_policies", "documents": ["Motor-Insurance-Policy-Wording.pdf"]}
```

---

## `POST /v1/ingest/upload`

Multipart upload of a PDF or TXT (max 100 MB).

```bash
curl -s -X POST http://localhost:8080/v1/ingest/upload \
  -F 'file=@data/policies/Motor-Insurance-Policy-Wording.pdf' \
  -F 'force=true'
```

Query parameters: `collection`, `chunk_size`, `chunk_overlap_percent`, `force`.
Returns the same `202` shape as `/v1/ingest`.

---

## `GET /v1/jobs` and `GET /v1/jobs/{job_id}`

Job state is stored in Redis when available and mirrored in process memory.

```json
{
  "job_id": "3f9c1a2b7d4e5f60",
  "status": "completed",
  "collection": "insurance_policies",
  "documents": ["Motor-Insurance-Policy-Wording.pdf"],
  "processed": 5,
  "total": 5,
  "chunks": 218,
  "skipped": 0,
  "failed": 0,
  "errors": [],
  "created_at": "2026-12-09T10:00:00+00:00",
  "updated_at": "2026-12-09T10:00:42+00:00"
}
```

`status` is one of `queued`, `running`, `completed`, `partial`, `failed`.

---

## `GET /v1/documents`

Returns the registry entries (document id, title, hash, pages, chunks, chunking
parameters, ingestion timestamp).

```bash
curl -s http://localhost:8080/v1/documents | python -m json.tool
```

Optional `collection` query parameter filters the list.

---

## `DELETE /v1/documents/{doc_id}`

Deletes every chunk for a document from the collection, removes the registry
entry, and bumps the index version so cached answers are invalidated.

```bash
curl -s -X DELETE http://localhost:8080/v1/documents/c0f9b1a3d4e5f607
```

Response:

```json
{"doc_id": "c0f9b1a3d4e5f607", "deleted_chunks": 42}
```

---

## Ops endpoints

| Endpoint | Description |
|---|---|
| `GET /healthz` | liveness, always `{"status":"ok"}` when the process is up |
| `GET /health` | dependency-aware health, `status` is `ok` or `degraded`, `components` describes each dependency |
| `GET /metrics` | Prometheus text exposition |
| `GET /` | service metadata and endpoint list |

Example `/health`:

```json
{
  "status": "ok",
  "service": "gateway",
  "version": "1.0.0",
  "components": {
    "embedding": {"status": "ok", "components": {"model_loaded": true}},
    "retrieval": {"status": "ok"},
    "generation": {"status": "ok"},
    "ingestion": {"status": "ok"},
    "redis": {"status": "ok"}
  }
}
```

Internal services (`embedding`, `retrieval`, `generation`, `ingestion`) expose
the same ops endpoints on port 8000 inside the Compose network. They are not
published directly; use nginx’s internal listener only from inside the network,
or add a temporary port mapping for debugging.
