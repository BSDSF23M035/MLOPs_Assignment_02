# Architecture

![RAGOps architecture](architecture.svg)

The system is a request/response RAG pipeline split into five independently
deployable FastAPI services. Every application service is stateless, exposes
`/healthz`, `/health` and `/metrics`, and can be scaled with
`docker compose up -d --scale <service>=N` without a configuration change.

## 1. Components

| Layer | Component | Technology | Responsibility |
|---|---|---|---|
| Edge | `lb` | nginx 1.28 | Public listener `:80` (host `:8080`) balances gateway replicas. Internal listener `:8081` balances each backend service. Docker DNS `resolve` keeps upstreams current as replicas appear/disappear. |
| API | `gateway` | FastAPI | Validation, request IDs, Redis cache, backpressure, orchestration, control-plane proxying, response assembly with citations. |
| ML | `embedding` | fastembed + ONNX Runtime | `BAAI/bge-small-en-v1.5`, 384 dimensions, CPU inference. Applies the BGE query instruction for query vectors. |
| Search | `retrieval` | qdrant-client | Dense search, replica round-robin, payload filters, policy-hint and IDF lexical re-ranking. |
| LLM | `generation` | httpx + Groq | Grounded prompt, citations, bounded retries, deterministic mock mode, abstention, token/cost metrics. |
| Data | `ingestion` | PyMuPDF + tiktoken | PDF/text parsing, page tagging, chunking, SHA-256 dedupe, batch embedding, Qdrant upsert, document registry, job state. |
| Storage | `qdrant` | Qdrant 1.12 | Vector store with 2 shards and configurable replication. Payload indexes on `doc_id`, `policy_type`, `page`. |
| Cache | `redis` | Redis 7 | Response cache, ingestion jobs, dedupe locks, index version. Optional at runtime. |
| Observability | `prometheus`, `grafana`, `loki`, `promtail`, `cadvisor`, `docker-stats` | Prometheus 3, Grafana 11, Loki 3 | Metrics, dashboards, alerts, JSON log aggregation and per-container CPU/memory (cAdvisor cannot see per-container cgroups on Docker Desktop). |
| Testing | `locust`, `evaluation` | Locust 2.32, Ragas 0.2 | Load generation and 50-question evaluation, both behind Compose profiles. |

## 2. Query path

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant L as nginx :80
    participant G as gateway
    participant R as Redis
    participant E as embedding
    participant V as retrieval
    participant Q as Qdrant
    participant N as generation
    participant X as Groq

    C->>L: POST /v1/query
    L->>G: round-robin (X-Request-ID)
    G->>R: GET rag:cache:<hash>
    alt cache hit
        R-->>G: cached answer
    else cache miss
        G->>E: POST /embed (text_type=query)
        E-->>G: 384-d vector
        G->>V: POST /search (vector + question)
        V->>Q: query_points limit=top_k*4
        Q-->>V: candidates
        V-->>G: re-ranked top-k
        G->>N: POST /generate (question + contexts)
        N->>X: chat/completions
        X-->>N: answer
        N-->>G: answer, citations, usage
        G->>R: SETEX answer (TTL, index version)
    end
    G-->>L: answer + sources + timings
    L-->>C: 200 JSON
```

Important properties:

- **Cache correctness.** The key hashes the normalised question, `top_k`,
  collection, document filters and the Redis `rag:index_version`. Ingestion and
  deletion bump that version, so stale answers are impossible after re-indexing.
- **Backpressure.** A semaphore limits in-flight queries to
  `MAX_CONCURRENT_QUERIES`. If a request cannot acquire a slot within
  `BACKPRESSURE_WAIT_SECONDS`, the gateway returns a clean `503 server busy`
  instead of queueing unboundedly.
- **Failure isolation.** Each downstream call has its own timeout and two
  retries with exponential backoff. A failed dependency produces a typed `503`
  with a request ID, never a hung request or a stack trace.
- **Abstention.** Generation refuses to answer when there are no contexts, the
  best cosine score is below `ABSTAIN_THRESHOLD`, or the LLM emits the fixed
  abstention marker. Mock mode additionally uses an IDF-weighted lexical
  overlap check so out-of-domain questions abstain offline.

## 3. Ingestion path

```mermaid
flowchart LR
    A[POST /v1/ingest] --> B[create Redis job]
    B --> C{text sidecar?}
    C -->|yes| D[page-tagged text/data]
    C -->|no| E[PyMuPDF text extraction]
    E -->|empty| F[optional OCR]
    D --> G[clean + sentence-aware chunking\n512 tokens, 10% overlap]
    F --> G
    G --> H[SHA-256 document/chunk hashes]
    H --> I[dedupe registry + Redis lock]
    I --> J[batch embed: title + text]
    J --> K[Qdrant upsert with page/section payload]
    K --> L[registry entry + bump index version]
    L --> M[job complete]
```

- The five source documents are committed under `data/policies`; the three
  scanned PDFs (home, motor, personal accident) also have page-tagged OCR
  sidecars under `data/text`, so runtime containers need no OCR dependency.
- Chunk ids are deterministic (`sha256(doc_id:chunk_index:content_hash)`), which
  makes re-ingestion idempotent. `force`/`reindex` deliberately rebuilds.
- The registry is a second Qdrant collection keyed by document id. It stores the
  source hash, title, pages, chunk count and chunking parameters.

### Data model

Each Qdrant point contains:

| Payload field | Purpose |
|---|---|
| `doc_id` | stable 16-hex document id = first 16 chars of the file SHA-256 |
| `title` | friendly policy title for citations |
| `page` | 1-based source page |
| `section` | first detected heading on the page |
| `policy_type` | `motor`, `home`, `personal_accident`, `domestic_travel`, `international_travel` |
| `chunk_index`, `content_hash`, `token_count` | deterministic id and dedupe |
| `text` | chunk text used by generation and Ragas |
| `source_file`, `collection`, `ingested_at` | provenance |

## 4. Scaling model

| Service | Bottleneck | Scale lever | State |
|---|---|---|---|
| `gateway` | connection handling, JSON, Redis | replicas behind nginx | none (Redis external) |
| `embedding` | ONNX CPU inference | replicas; each loads the model once | model cache volume |
| `retrieval` | Qdrant round-trip, re-rank | replicas + Qdrant shards | none |
| `generation` | LLM latency/rate limit | replicas + provider quota | none |
| `ingestion` | parsing + embedding batches | replicas; dedupe locks prevent duplicate work | Redis job registry |
| `qdrant` | vector search RAM/CPU | shards + replication + cluster | persistent volume |

The nginx upstreams use Docker's embedded DNS with `valid=5s`, so scaling a
Compose service changes the resolved IP list without reloading nginx. The
gateway resolves `lb:8081` once per call through Docker DNS, which in turn
balances over the current replicas.

Measured results for 1/2/4 retrieval replicas are in
[`REPORT.md`](../REPORT.md) and `loadtest/results/scaling_retrieval_*.md`.

## 5. Qdrant sharding and replication

The collection is created lazily with:

```json
{
  "shard_number": 2,
  "replication_factor": 1,
  "write_consistency_factor": 1
}
```

With a single node, two shards demonstrate logical partitioning but both live
on the same peer. The measured baseline splits 97 points 49 / 48 across the two
shards. Replication requires a multi-peer cluster; a three-node override is
provided in `infra/qdrant/cluster-compose.yml` and a non-disruptive standalone
demo in `infra/qdrant/cluster-demo-compose.yml`, both documented in
[`qdrant_scaling.md`](qdrant_scaling.md). In the demo, the collection uses
replication factor 2 and the same 2 shards, so each shard has a primary and a
replica on different peers; `scripts/qdrant_cluster_demo.py` records shard
placement and verifies reads after a peer is stopped.

## 6. Observability

Prometheus uses Docker DNS service discovery, so every replica of every service
is scraped automatically:

```yaml
- job_name: gateway
  dns_sd_configs:
    - names: [gateway]
      type: A
      port: 8000
```

Metrics are namespaced `rag_*`: request counts/latency, per-stage latency,
tokens, estimated cost, cache events, abstentions, ingested chunks, indexed
points and index version. The `docker-stats` sidecar reads the Docker Engine
API and exports `rag_container_cpu_percent` and `rag_container_memory_bytes`
because cAdvisor on Docker Desktop only reports the root cgroup.

Grafana is provisioned with Prometheus and Loki datasources and the
`RAGOps - RAG System Overview` dashboard: throughput, error ratio, p50/p95/p99,
stage latency, tokens/cost, cache hit ratio, ingestion rate, Qdrant points,
container CPU/memory and a Loki log panel.

Logs are single-line JSON on stdout with `timestamp`, `level`, `service`,
`request_id`, `path`, `status_code`, `latency_ms` and stage-specific fields.
Promtail discovers Docker containers through the socket and ships to Loki.

Alert rules (`infra/prometheus/alerts.yml`):

| Alert | Condition | Severity |
|---|---|---|
| `ServiceDown` | `up == 0` for 2 min | critical |
| `HighErrorRate` | 5xx ratio > 5% for 5 min | critical |
| `HighP95Latency` | gateway p95 > 10 s for 5 min | warning |
| `HighLLMLatency` | generation p95 > 20 s for 5 min | warning |
| `EmbeddingServiceSlow` | embedding p95 > 5 s for 5 min | warning |
| `IngestionFailures` | any failure in 10 min | warning |
| `GatewayNoTraffic` | no queries for 15 min | warning |
| `IngestionStalled` | no ingestion traffic for 30 min | info |

## 7. Reliability and failure modes

| Failure | Behaviour |
|---|---|
| One gateway replica dies | nginx `max_fails=3` removes it for 10 s; other replicas serve. |
| One retrieval/embedding replica dies | Internal nginx retries the next upstream (`proxy_next_upstream`). |
| Redis down | Gateway logs a warning, disables caching, and continues. Jobs fall back to in-memory state. |
| Qdrant down | Retrieval returns `503`; gateway returns `503 retrieval service unavailable` with a request ID. |
| Groq 429/5xx/timeout | Generation retries with exponential backoff then returns `503`; no partial answer is cached. |
| LLM key missing | Startup stays healthy in `groq` mode but generation returns `503`; use `LLM_MODE=mock` for offline demos. |
| Invalid input | Pydantic returns `422` with field details. |
| Load spike | Semaphore returns `503 server busy; retry shortly`; Prometheus alerts on the error ratio. |

Fault-injection scenarios are automated in `scripts/fault_injection.py` and
write evidence to `loadtest/results/fault_injection_*.json`.

## 8. Security

- Secrets come from environment variables; `.env` is git-ignored and
  `.env.example` contains placeholders only.
- Uploads accept PDF/TXT only, sanitise filenames and confine reads to the
  `data/policies` and `data/uploads` allow-list.
- Internal services are not published on the host; only nginx, Grafana,
  Prometheus, Qdrant and cAdvisor expose demo ports.
- Production hardening (not part of the assignment demo): TLS at nginx, API
  authentication, Redis AUTH, Qdrant API key, network policies, non-root
  containers and image scanning.
