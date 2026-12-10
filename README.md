# RAGOps: Scalable Insurance Policy Q&A

A production-style Retrieval-Augmented Generation (RAG) system over the official
**UBL Insurers** policy wordings. The stack is built for the MLOps / RAGOps
assignment: independently scalable services, a vector database with sharding and
replication settings, caching, structured logs, Prometheus metrics, Grafana
dashboards, alert rules, load tests, fault injection, and a 50-question Ragas
evaluation.

> **LLM:** Groq's OpenAI-compatible API (`llama-3.3-70b-versatile`) by default.
> The stack also runs end-to-end with `LLM_MODE=mock` when no API key is
> available; mock mode exercises every other component (embeddings, retrieval,
> ingestion, cache, monitoring, load balancing).

---

## 1. What it does

Ask natural-language questions such as:

- *“Does motor insurance cover damage caused by flooding?”*
- *“Compare the maximum trip duration and insured age for domestic and international air travel.”*
- *“What happens if the insured already has another insurance covering the same benefits?”*

The gateway embeds the question, retrieves the most relevant policy chunks from
Qdrant, asks the LLM to answer using only those chunks, and returns the answer
with citations (document, page, section, relevance score). Questions that are
not answerable from the documents return a standard abstention instead of a
hallucination.

### Services

| Service | Responsibility | Scale unit |
|---|---|---|
| `gateway` | Public API, orchestration, Redis cache, backpressure, control-plane proxy | replicas behind nginx |
| `embedding` | `BAAI/bge-small-en-v1.5` via fastembed (ONNX, CPU) | replicas behind nginx |
| `retrieval` | Dense search in Qdrant, metadata filters | replicas behind nginx |
| `generation` | Groq client, grounded prompt, citations, retries, abstention, token/cost metrics | replicas behind nginx |
| `ingestion` | PDF/sidecar parsing, token-aware chunking, dedupe, embedding, Qdrant upsert, job state | replicas behind nginx |
| `lb` | nginx public entrypoint + internal dynamic service mesh | one |
| `qdrant` | Vector database, 2 shards by default | cluster-capable |
| `redis` | Response cache, job registry, dedupe locks, index version | one |
| `prometheus`, `grafana`, `loki`, `promtail`, `cadvisor` | Metrics, dashboards, alerts, logs, container metrics | one each |
| `locust`, `evaluation` | Optional load-test and evaluation profiles | one each |

---

## 2. Architecture

```mermaid
flowchart LR
    User([Client]) --> LB[nginx load balancer<br/>:8080]
    LB --> GW[gateway replicas]
    GW -->|query embedding| ELB[internal nginx :8081]
    ELB --> EM[embedding replicas]
    GW -->|vector search| ELB
    ELB --> RT[retrieval replicas]
    GW -->|grounded prompt| ELB
    ELB --> GN[generation replicas]
    GW -->|ingest / jobs| ELB
    ELB --> IN[ingestion replicas]
    EM --> QD[(Qdrant<br/>2 shards, replication configurable)]
    RT --> QD
    IN --> QD
    IN --> EM
    GW <--> RD[(Redis cache / jobs)]
    GN --> GROQ[[Groq API]]
    PROM[Prometheus] -. scrape /metrics .-> GW & EM & RT & GN & IN & QD
    PROM --> GRAF[Grafana]
    PROM --> ALERTS[Alert rules]
    LOKI[Loki] --> GRAF
    PTAIL[Promtail] --> LOKI
    CAD[cAdvisor] --> PROM
```

A larger diagram with the deployment and observability views is in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), and a standalone
[`docs/architecture.svg`](docs/architecture.svg) is included for the report.

### Request path

1. `POST /v1/query` reaches nginx on `localhost:8080`.
2. nginx selects a `gateway` replica using Docker DNS service discovery.
3. Gateway checks the Redis response cache (key includes collection, top-k, doc
   filters and the Redis-backed index version).
4. On a miss: gateway → embedding (`text_type=query`) → retrieval → generation.
5. Generation returns citations and token usage; gateway enriches sources with
   the `cited` flag and returns timings.
6. The answer is cached for `CACHE_TTL_SECONDS`; every stage exports metrics.

### Ingestion path

1. `POST /v1/ingest` (or `/v1/ingest/upload`) creates a job in Redis.
2. Ingestion reads `data/text/<name>.txt` page sidecars when present (the three
   scanned PDFs are OCR’d offline and committed as text), otherwise extracts PDF
   text or falls back to optional OCR at runtime.
3. Text is cleaned, split into token-bounded sentence-aligned chunks (512
   tokens, 10% overlap), hashed for dedupe, embedded in batches, and upserted to
   Qdrant with page/section metadata.
4. A document registry collection stores file hashes and chunk counts; the Redis
   `rag:index_version` value is incremented so gateway caches are invalidated.
5. Jobs are visible at `/v1/jobs` and `/v1/jobs/{id}`.

---

## 3. Quick start

### Prerequisites

- Docker Desktop / Docker Engine with Compose v2
- Python 3.11+ for the helper scripts (standard library only)
- Optional: a free Groq API key from <https://console.groq.com/keys>

### Start

```bash
cp .env.example .env
# Option A: run without an API key
#   set LLM_MODE=mock in .env
# Option B: real answers
#   set LLM_MODE=groq and LLM_API_KEY=gsk_...
docker compose up --build -d
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
# edit .env, then:
docker compose up --build -d
```

The first build downloads Python wheels and the embedding model (about 130 MB).
The embedding container has a generous `start_period` because it loads the model
at startup. Check status with:

```bash
docker compose ps
curl http://localhost:8080/health
```

### Index the policies

```bash
python scripts/ingest.py
```

The five PDFs are already in `data/policies` and their page-tagged text
sidecars are in `data/text`. Ingestion normally takes under a minute. Verify:

```bash
curl http://localhost:8080/v1/documents
python scripts/smoke_test.py
```

### Ask a question

```bash
curl -s http://localhost:8080/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question":"Does motor insurance cover flood damage?","top_k":5}' | python -m json.tool
```

```json
{
  "request_id": "6f1c...",
  "answer": "Yes. Flood is expressly covered ... [1]",
  "abstained": false,
  "sources": [
    {"index": 1, "title": "Motor Insurance Policy Wording (Private Car)", "page": 1, "score": 0.71, "cited": true}
  ],
  "timings": {"embedding_ms": 18.2, "retrieval_ms": 12.4, "generation_ms": 850.1, "total_ms": 881.0},
  "model": "llama-3.3-70b-versatile"
}
```

### Service URLs

| URL | Purpose |
|---|---|
| <http://localhost:8080> | Public API through nginx |
| <http://localhost:8080/docs> | Swagger / OpenAPI UI |
| <http://localhost:8080/redoc> | ReDoc |
| <http://localhost:8080/health> | Aggregate dependency health |
| <http://localhost:8080/metrics> | Gateway Prometheus metrics |
| <http://localhost:3000> | Grafana (`admin` / `admin` by default) |
| <http://localhost:9090> | Prometheus |
| <http://localhost:9090/alerts> | Firing / pending alerts |
| <http://localhost:6333/dashboard> | Qdrant dashboard |
| <http://localhost:8081> | cAdvisor |
| <http://localhost:9101/metrics> | Per-container CPU/memory exporter (Docker Desktop) |
| <http://localhost:8082/healthz> | Internal service mesh (loopback only, for evaluation) |

Grafana provisions the **RAGOps - RAG System Overview** dashboard automatically
(`infra/grafana/dashboards/ragops.json`). The dashboard includes throughput,
error ratio, p50/p95/p99 latency, per-stage latency, tokens, estimated cost,
cache events, ingestion throughput, indexed vectors, CPU/memory and Loki logs.

---

## 4. API

Full examples: [`docs/API.md`](docs/API.md). OpenAPI is served at `/openapi.json`.

| Method | Path | Description |
|---|---|---|
| `POST` | `/v1/query` | Grounded answer with citations |
| `POST` | `/v1/ingest` | Ingest PDFs from `data/policies` |
| `POST` | `/v1/ingest/upload` | Upload and ingest a PDF/TXT |
| `GET` | `/v1/jobs` | Recent ingestion jobs |
| `GET` | `/v1/jobs/{job_id}` | Job progress |
| `GET` | `/v1/documents` | Indexed document registry |
| `DELETE` | `/v1/documents/{doc_id}` | Remove a document |
| `GET` | `/health`, `/healthz`, `/metrics` | Ops endpoints |

`POST /v1/query` body:

```json
{
  "question": "string (2-4000 chars)",
  "top_k": 5,
  "collection": "insurance_policies",
  "doc_ids": ["optional", "document ids"],
  "use_cache": true
}
```

The gateway validates with Pydantic and returns `422` for invalid payloads,
`503` when a dependency is unavailable (with a JSON detail), and `429`-style
backpressure as `503 server busy; retry shortly` when more than
`MAX_CONCURRENT_QUERIES` requests wait longer than `BACKPRESSURE_WAIT_SECONDS`.

---

## 5. Scaling

All application services are stateless and can be scaled independently. nginx
uses Docker DNS `resolve` upstreams, so no reload is required when replicas
appear or disappear.

```bash
# examples
docker compose up -d --scale retrieval=4
docker compose up -d --scale gateway=2
docker compose up -d --scale embedding=2
```

Run the reproducible 1 / 2 / 4 replica experiment:

```bash
python scripts/scaling_demo.py --service retrieval --replicas 1 2 4 --restore
```

It writes JSON and Markdown under `loadtest/results/` (`scaling_retrieval_*.md`)
and appends to `benchmarks.csv`. The report in [`REPORT.md`](REPORT.md) discusses
the measured speedup and the bottleneck analysis.

### Qdrant sharding and replication

The collection is created with `QDRANT_SHARD_NUMBER=2`,
`QDRANT_REPLICATION_FACTOR=1` and `QDRANT_WRITE_CONSISTENCY_FACTOR=1`. These are
env-configurable. A three-node cluster override is provided for a replication
demo:

```bash
docker compose -f docker-compose.yml -f infra/qdrant/cluster-compose.yml up -d
python scripts/ingest.py --collection insurance_policies_cluster --force
curl http://localhost:6333/collections/insurance_policies_cluster
```

See [`docs/qdrant_scaling.md`](docs/qdrant_scaling.md) for the cluster topology,
how to verify shard placement and replication, and single-node limitations.

A **standalone** three-node replication demo is also included. It uses ports
6343–6345 and its own volumes, so it never touches the live
`insurance_policies` collection:

```bash
docker compose -f infra/qdrant/cluster-demo-compose.yml up -d
python scripts/qdrant_cluster_demo.py          # writes evidence, then cleans up
python scripts/qdrant_cluster_demo.py --keep   # leave the cluster running for inspection
```

The demo creates a 2-shard / replication-factor-2 collection, loads real policy
chunks through the embedding service, records per-peer shard placement and point
counts, stops one peer, and verifies that reads still succeed from the surviving
replicas. Evidence is written to `loadtest/results/qdrant_cluster_demo_*.md`.

---

## 6. Reliability

- **Health checks:** every service has `/healthz` (liveness) and `/health`
  (dependency-aware); Docker health checks and Compose dependencies are used.
- **Retries:** internal calls use bounded exponential backoff (`ServiceClient`);
  the Groq client retries 429/5xx and transport errors up to
  `LLM_MAX_RETRIES`, then returns a clean `503`.
- **Timeouts:** every hop has an explicit timeout; the gateway uses per-stage
  timeouts and a global backpressure semaphore.
- **Graceful failure:** Redis is optional at runtime (cache and job registry
  degrade to in-memory); one failed retrieval/embedding replica is routed around
  by nginx; an unavailable generation service returns `503`, not a hang.
- **Idempotent ingestion:** SHA-256 document ids and Redis locks prevent
  duplicate concurrent indexing; `force`/`reindex` supports intentional rebuilds.
- **Cache correctness:** the cache key includes the Redis index version, which is
  bumped after ingestion/deletion.
- **Secrets:** injected through environment variables; `.env` is git-ignored and
  `.env.example` contains placeholders only.

Fault-injection suite:

```bash
python scripts/fault_injection.py
```

It pauses a retrieval replica, stops an embedding replica, stops Redis, stops
Qdrant, and stops generation, checking that the system degrades gracefully and
that every container is restored afterwards. Results are written to
`loadtest/results/fault_injection_*.json` and summarised in
[`REPORT.md`](REPORT.md).

---

## 7. Observability

Metrics are exposed by every Python service and scraped via Prometheus DNS
service discovery, so scaled replicas are picked up automatically. Key series:

| Metric | Meaning |
|---|---|
| `rag_requests_total{service,endpoint,status}` | request counts and status |
| `rag_request_duration_seconds` | end-to-end latency histogram |
| `rag_stage_latency_seconds{stage}` | embedding / retrieval / generation / ingestion |
| `rag_tokens_total{direction}` | LLM input/output tokens |
| `rag_llm_cost_usd_total` | estimated Groq cost |
| `rag_cache_events_total{event}` | hit / miss / error |
| `rag_abstentions_total{reason}` | abstention reasons |
| `rag_ingested_chunks_total` | indexing throughput |
| `rag_qdrant_points`, `rag_index_version` | index state |
| `rag_container_cpu_percent`, `rag_container_memory_bytes` | per-container CPU/memory from the Docker stats exporter |

Docker Desktop does not expose per-container cgroups to cAdvisor, so the
`docker-stats` exporter reads the Docker Engine API (read-only socket) and
publishes `rag_container_*` metrics for the Grafana CPU/memory panels.

**Alerts** (`infra/prometheus/alerts.yml`, visible at `/alerts`):

1. `ServiceDown` — a core service is unscrapable for 2 minutes (critical).
2. `HighErrorRate` — 5xx ratio above 5% for 5 minutes (critical).
3. `HighP95Latency` — gateway p95 above 10 s for 5 minutes.
4. `HighLLMLatency` — generation p95 above 20 s for 5 minutes.
5. `EmbeddingServiceSlow` — embedding p95 above 5 s for 5 minutes.
6. `IngestionFailures` — any ingestion failure in 10 minutes.
7. `GatewayNoTraffic` — no queries in 15 minutes.
8. `IngestionStalled` — ingestion service has no requests for 30 minutes.

**Logs:** every service writes JSON to stdout with `timestamp`, `level`,
`service`, `request_id`, `path`, `latency_ms`, `doc_id`, token counts, etc.
Promtail discovers containers through the Docker socket and ships them to Loki;
Grafana has Loki as a provisioned datasource with log panels on the dashboard.

---

## 8. Evaluation

The dataset [`eval/eval_dataset.json`](eval/eval_dataset.json) contains 50
questions with reference answers and source documents/pages:

| Category | Count |
|---|---:|
| Simple factual | 15 |
| Complex / conditional | 10 |
| Cross-document | 10 |
| Exclusions / limitations | 5 |
| Unanswerable | 5 |
| Irrelevant | 5 |

Run Ragas (requires a Groq key, because Ragas uses an LLM judge):

```bash
# .env: LLM_MODE=groq and LLM_API_KEY=gsk_...
docker compose --profile eval run --rm evaluation \
  python services/evaluation/evaluate.py --sleep 1
```

Without a key, run the deterministic local embedding/token metrics:

```bash
docker compose --profile eval run --rm evaluation \
  python services/evaluation/evaluate.py --engine local
```

Results are written to `eval/results/eval_<timestamp>.json` and `.md` with:

- faithfulness, answer relevancy, context precision, context recall, answer
  correctness (Ragas);
- abstention accuracy overall and per category;
- mean/p50/p95/p99 latency and error count.

The evaluator automatically falls back to local metrics if Ragas cannot run, so
an offline CI run still produces a report. See [`REPORT.md`](REPORT.md) for the
latest numbers.

### Parameter experiments

`scripts/experiments.py` sweeps chunk size (256/512/1024), overlap (0/10/20%)
and top-k (3/5/10). Each chunking configuration is ingested into its own Qdrant
collection and evaluated on all 50 questions:

```bash
python scripts/experiments.py --reingest
```

Results are written to `eval/results/experiments.csv` and `experiments.md`, with
the raw per-run reports under `eval/results/eval_exp-*.json`. The evaluator also
accepts `--collection <name>` and `--top-k <n>` for ad-hoc comparisons.

---

## 9. Load testing

Locust workload: [`loadtest/locustfile.py`](loadtest/locustfile.py). A headless
profile is included:

```bash
docker compose --profile loadtest up locust        # 10 users, spawn 2/s, 2 min
# or with the interactive UI:
docker compose run --rm -p 8089:8089 --entrypoint locust locust \
  -f /mnt/locust/locustfile.py --host http://gateway:8000
```

For a dependency-free benchmark that also runs on the host:

```bash
python scripts/benchmark.py --requests 100 --concurrency 8 --label baseline
python scripts/benchmark.py --requests 100 --concurrency 8 --label cached --cache
```

Both write results to `loadtest/results/`; `benchmarks.csv` accumulates a
comparable history.

The full assignment matrix (1/2/4 embedding replicas × 1/10/25/50/100 users) is
automated by:

```bash
python scripts/loadtest_matrix.py
```

It writes `loadtest/results/loadtest_matrix.csv` and `.md`, with the raw Locust
CSV and logs alongside, and records per-container CPU/memory from Prometheus.
Comparative charts are generated with:

```bash
python scripts/plot_loadtest.py
```

The measured matrix, per-run Locust CSVs and `loadtest_matrix_{throughput,p95,errors,cpu}.png`
are committed under `loadtest/results/`. [`REPORT.md`](REPORT.md) §7 analyses
throughput, latency, error rates, resource use and the four-core host ceiling.

---

## 10. Repository layout

```
.
├── data/
│   ├── policies/                 # 5 UBL PDFs
│   └── text/                     # page-tagged OCR/text sidecars
├── eval/
│   ├── eval_dataset.json         # 50 questions + references
│   └── results/                  # generated evaluation reports
├── infra/
│   ├── grafana/                  # datasources, dashboard provider, dashboard JSON
│   ├── loki/                     # Loki config
│   ├── nginx/                    # public + internal load balancer
│   ├── prometheus/               # scrape config + alert rules
│   ├── promtail/                 # Docker log shipping
│   ├── docker-stats/             # per-container CPU/memory exporter
│   └── qdrant/                   # optional cluster compose file
├── loadtest/                     # Locust workload, questions, results
├── scripts/                      # download, OCR, ingest, smoke, benchmark, scaling, fault
├── services/
│   ├── common/                   # config, logging, metrics, schemas, text, HTTP client
│   ├── embedding/                # FastAPI + fastembed
│   ├── retrieval/                # FastAPI + Qdrant
│   ├── generation/               # FastAPI + Groq client
│   ├── ingestion/                # FastAPI ingestion worker
│   ├── gateway/                  # FastAPI orchestration gateway
│   └── evaluation/               # Ragas / local evaluator
├── tests/                        # unit tests
├── docker-compose.yml
├── REPORT.md
└── README.md
```

---

## 11. Configuration

All settings are environment variables; see [`.env.example`](.env.example).
Important ones:

| Variable | Default | Description |
|---|---|---|
| `LLM_MODE` | `groq` | `groq`, `openai`-compatible, or `mock` |
| `LLM_API_KEY` | empty | Groq key; never commit `.env` |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Groq model |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | fastembed model |
| `EMBEDDING_THREADS` | `1` | ONNX threads per replica |
| `EMBEDDING_QUERY_PREFIX` | BGE instruction | query-side prefix |
| `CHUNK_SIZE` / `CHUNK_OVERLAP_PERCENT` | `512` / `10` | chunking |
| `TOP_K` | `5` | retrieval depth |
| `RETRIEVAL_OVERSAMPLE` | `4` | candidates before re-ranking |
| `POLICY_BOOST` / `LEXICAL_WEIGHT` | `0.08` / `0.20` | retrieval re-ranking weights |
| `ABSTAIN_THRESHOLD` | `0.30` | minimum top cosine score |
| `MOCK_MIN_COVERAGE` | `0.55` | mock-mode lexical abstention threshold |
| `QDRANT_SHARD_NUMBER` | `2` | collection shards |
| `QDRANT_REPLICATION_FACTOR` | `1` | cluster replicas per shard |
| `CACHE_TTL_SECONDS` | `3600` | Redis answer cache |
| `MAX_CONCURRENT_QUERIES` | `64` | gateway backpressure limit |
| `LLM_INPUT_COST_PER_1M` / `LLM_OUTPUT_COST_PER_1M` | `0.59` / `0.79` | cost accounting |

### Security notes

- `.env` is git-ignored; `.env.example` has no secrets.
- Qdrant and Redis are published on the host for the demo. In production, remove
  those port mappings, enable Redis auth/Qdrant API keys, and terminate TLS at
  nginx.
- The API has no authentication by design for the assignment; add an auth layer
  or network policy before exposing it publicly.
- Uploads are restricted to PDF/TXT, filenames are sanitised, and the ingestion
  path allow-list prevents directory traversal.

---

## 12. Development

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements/common.txt -r requirements/test.txt
pytest
ruff check services scripts tests
```

OCR/text sidecar regeneration (only needed if the source PDFs change):

```bash
pip install pypdf pymupdf rapidocr-onnxruntime onnxruntime
python scripts/ocr_pdfs.py --force
```

The sidecars are committed so the runtime containers do not need OCR
dependencies.

---

## 13. Data attribution

The five policy wordings were downloaded from UBL Insurers’ public
[Policy Wordings](https://ublinsurers.com/media/policy-wordings) page and are
used here for an educational assignment. All policy terms remain the property of
UBL Insurers Limited. This system provides information retrieval over those
documents; it is not insurance advice.

## 14. Troubleshooting

| Symptom | Fix |
|---|---|
| `embedding` unhealthy for several minutes | First run downloads the model; watch `docker compose logs -f embedding` |
| `generation` returns 503 | In mock mode this should not happen; with Groq, check `LLM_API_KEY` and rate limits |
| `/v1/documents` is empty | Run `python scripts/ingest.py` |
| Grafana panels empty | Wait for 2-3 scrapes; confirm Prometheus targets at <http://localhost:9090/targets> |
| Loki has no logs | On Docker Desktop ensure the daemon socket and containers path are shared; check `docker compose logs promtail` |
| Port 8080 in use | Change the `lb` port mapping in `docker-compose.yml` or stop the conflicting service |
| Qdrant collection missing after volume reset | Ingest again; collections are created idempotently at startup |

---

## 15. License

Code is released under the repository’s MIT license. Policy documents remain
© UBL Insurers Limited and are included only as the assignment dataset.
