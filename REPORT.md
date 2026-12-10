# Technical Report — RAGOps Insurance Policy Q&A

**Assignment 03 — Building a Scalable RAG System with RAGOps**

This report describes the design, implementation, experiments and operational
evidence for a retrieval-augmented question-answering system over five UBL
Insurers policy wordings. The system is packaged as a Docker Compose stack with
five independently scalable services, Qdrant vector search, Redis caching, and a
Prometheus/Grafana/Loki observability plane.

> **Measurement mode.** The stack was developed and measured with
> `LLM_MODE=mock`, because no Groq API key was available in the build
> environment. Mock mode exercises the full embedding → retrieval → generation
> orchestration and returns deterministic extractive answers. Quality metrics
> in this report are therefore **local deterministic metrics**, not Ragas scores
> from a real LLM. Section 6 explains exactly what changes when a Groq key is
> configured; the Ragas path is implemented and is selected automatically by
> `--engine auto` once `LLM_API_KEY` is present.

---

## 1. Executive summary

| Item | Result |
|---|---|
| Corpus | 5 UBL policy wordings, 62 pages, 97 baseline chunks |
| Services | 5 application services + Qdrant, Redis, nginx, 6 observability components |
| Public API | `http://localhost:8080` (docs at `/docs`) |
| Evaluation set | 50 questions: 15 simple, 10 complex, 10 cross-document, 5 exclusions, 5 unanswerable, 5 irrelevant |
| Abstention accuracy (mock) | **50/50 correct decisions**; 10/10 non-answerable questions abstained, 40/40 answerable answered |
| Local quality metrics (mock) | faithfulness 0.759, relevancy 0.703, precision 0.985, recall 0.979, correctness 0.406 |
| End-to-end latency (mock) | mean 0.156 s, p95 0.339 s |
| Embedding scaling (fixed concurrency 8) | 1 → 4 replicas: 4.02 → 8.88 req/s (+121%), p95 2.88 s → 1.42 s |
| Load matrix (open loop) | 50 users: 3.65 → 7.13 req/s and p95 15.0 → 7.6 s at 4 replicas; 100 users: 32.5% controlled 503s at 1 replica vs 0% at 4 |
| Qdrant replication | 3 peers, RF=2: 12/12 points and top-3 reads survived stopping one peer; the peer rejoined with 12/12 |
| Fault tolerance | retrieval replica loss 20/20 succeeded; Redis loss 8/8 succeeded; generation loss returns clean 503 |
| Observability | 11 scrape targets, 8 alert rules, 16-panel Grafana dashboard, Loki log aggregation |

The system meets the functional and operational requirements. The main
limitation is measurement: mock generation is fast and extractive, so latency
and answer-correctness numbers must not be interpreted as real Groq RAG
quality. The real-LLM path is one environment-variable change away.

## 2. Architecture

![Architecture](docs/architecture.svg)

The detailed component and sequence documentation is in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). In summary:

- **nginx `lb`** is the only public entrypoint. It balances `gateway` replicas
  on port 80 (host 8080) and balances every internal service on port 8081
  through Docker DNS. Loopback port 8082 is exposed only for local evaluation
  scripts.
- **gateway** validates requests, assigns request IDs, enforces concurrency
  backpressure, checks the Redis answer cache, orchestrates embedding →
  retrieval → generation, and assembles citations.
- **embedding** runs `BAAI/bge-small-en-v1.5` through fastembed/ONNX, 384
  dimensions, with the BGE query instruction applied to question vectors.
- **retrieval** queries Qdrant, oversamples candidates, applies a small
  policy-title boost and an IDF-weighted lexical re-rank, then returns exactly
  `top_k` sources.
- **generation** calls Groq's OpenAI-compatible endpoint with a grounded prompt,
  bounded retries, citation extraction and abstention. Mock mode is a
  deterministic extractive fallback with conservative fact checks.
- **ingestion** parses PDFs or page-tagged OCR sidecars, chunks by tokens,
  deduplicates by SHA-256, embeds title-prefixed chunks, upserts to Qdrant and
  maintains a document registry plus Redis job state.

Every stateless service exposes `/healthz`, `/health` and `/metrics`.
`docker compose up -d --scale <service>=N` changes capacity without editing
configuration because nginx resolves replicas through Docker DNS.

## 3. Dataset and ingestion

### 3.1 Source documents

| Document | Pages | Baseline chunks | Notes |
|---|---:|---:|---|
| Domestic Air Travel Policy Wording | 19 | 27 | text PDF |
| Home Insurance Policy Wording | 14 | 20 | scanned, OCR sidecar |
| International Air Travel Policy Wording | 23 | 37 | text PDF |
| Motor Insurance Policy Wording (Private Car) | 3 | 8 | scanned, OCR sidecar |
| Personal Accident Insurance Policy Wording | 3 | 5 | scanned, OCR sidecar |
| **Total** | **62** | **97** | |

The three scanned documents were OCR'd once with PyMuPDF + RapidOCR. The
resulting page-tagged text is committed under `data/text/` with
`--- page N ---` markers; runtime containers do not need OCR dependencies. The
original PDFs are in `data/policies/`. Attribution and source URLs are in the
README.

### 3.2 Chunking and deduplication

- Chunks target 512 cl100k tokens with 10% overlap and are cut on sentence
  boundaries where possible.
- Embedding input is `"<policy title>\n<chunk text>"` so near-identical travel
  policies (domestic vs international) separate in vector space. The stored
  payload keeps the raw chunk text for generation and evaluation.
- Point ids are deterministic: `sha256(doc_id:chunk_index:content_hash)`, which
  makes re-ingestion idempotent.
- The registry stores file hash, title, pages, chunk count and chunking
  parameters. A Redis lock prevents two ingestion replicas from processing the
  same document concurrently.
- Re-indexing bumps `rag:index_version`, which is part of every answer-cache
  key, so stale cached answers cannot survive a corpus change.

## 4. Evaluation methodology

### 4.1 Dataset

`eval/eval_dataset.json` contains 50 manually written questions with reference
answers and source references:

| Category | Count | Purpose |
|---|---:|---|
| Simple factual | 15 | direct lookups in one policy |
| Complex / conditional | 10 | multi-condition reasoning |
| Cross-document | 10 | compare or combine two policies |
| Exclusions and limitations | 5 | negative/limiting clauses |
| Unanswerable | 5 | domain-adjacent but absent information; must abstain |
| Irrelevant | 5 | out-of-domain; must abstain |
| **Total** | **50** | |

Ten questions are marked `answerable=false` (the five unanswerable plus the five
irrelevant). Correct abstention is reported separately for each category.

### 4.2 Ragas path

When `LLM_API_KEY` is set and the engine is `auto` or `ragas`, the pipeline
builds `SingleTurnSample` objects from the question, retrieved chunk text,
generated answer and reference answer, then computes:

- `Faithfulness`
- `AnswerRelevancy`
- `ContextPrecision`
- `ContextRecall`
- `AnswerCorrectness`

The Ragas judge and embeddings use the same Groq/OpenAI-compatible endpoint and
the project embedding service. If Ragas raises (for example, due to rate
limits), the evaluator logs the failure and falls back to local metrics instead
of aborting.

### 4.3 Deterministic local fallback

The fallback is intentionally simple and fully offline:

| Metric | Definition |
|---|---|
| faithfulness | mean cosine between answer sentences and their best retrieved context |
| answer_relevancy | cosine between the question and the answer |
| context_precision | fraction of retrieved chunks that match the expected page or are semantically close to the reference |
| context_recall | 1 if the expected document/page was retrieved, otherwise best reference-context cosine |
| answer_correctness | 0.5 × answer/reference cosine + 0.5 × token F1 |

These are **not** Ragas scores and are not directly comparable to published
Ragas numbers. They are useful for regression testing and for comparing
configurations against each other in the same offline environment.

### 4.4 Baseline results

Run: `eval/results/eval_baseline-final2_20261209T130826Z.json`
(50 questions, mock LLM, cache disabled).

| Metric | Value |
|---|---:|
| Abstention accuracy | **1.000** (50/50 decisions; 10/10 non-answerable abstained) |
| Faithfulness | 0.759 |
| Answer relevancy | 0.703 |
| Context precision | 0.985 |
| Context recall | 0.979 |
| Answer correctness | 0.406 |
| Latency mean | 0.156 s |
| Latency p95 | 0.339 s |
| Errors | 0 |

Per-category abstention was 1.0 for all six categories. The low absolute
answer-correctness value is expected for a mock extractor that quotes the first
sentences of a chunk rather than synthesising a precise answer; it is not a
measure of Groq quality.

## 5. Parameter experiments

The assignment asks for at least three investigated parameters. We swept:

- **Chunk size:** 256, 512, 1024 tokens at 10% overlap.
- **Chunk overlap:** 0%, 10%, 20% at 512 tokens.
- **Top-k:** 3, 5, 10 with the 512/10 index.

Each configuration was ingested into a separate Qdrant collection and evaluated
on all 50 questions with the local engine. Run
`python scripts/experiments.py --reingest` to reproduce; raw results are
`eval/results/eval_exp-*.json`.

| Config | Chunk | Overlap | Top-k | Chunks | Faithfulness | Relevancy | Precision | Recall | Correctness | Abstain | Mean (s) | p95 (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chunk256 | 256 | 10% | 5 | 168 | 0.7421 | 0.7153 | 0.9900 | 0.9859 | 0.4187 | 1.000 | 0.162 | 0.379 |
| chunk512 (default) | 512 | 10% | 5 | 97 | 0.7587 | 0.7026 | 0.9850 | 0.9788 | 0.4057 | 1.000 | 0.141 | 0.220 |
| chunk1024 | 1024 | 10% | 5 | 66 | 0.7666 | 0.7023 | 0.9850 | 0.9872 | 0.4066 | 1.000 | 0.134 | 0.215 |
| overlap0 | 512 | 0% | 5 | 97 | 0.7561 | 0.7007 | 0.9800 | 0.9771 | 0.4060 | 1.000 | 0.134 | 0.226 |
| overlap20 | 512 | 20% | 5 | 99 | 0.7604 | 0.7070 | 0.9950 | 0.9776 | 0.4074 | 1.000 | 0.130 | 0.200 |
| topk3 | 512 | 10% | 3 | 97 | 0.7505 | 0.7045 | 0.9917 | 0.9360 | 0.4108 | 1.000 | 0.153 | 0.290 |
| topk10 | 512 | 10% | 10 | 97 | 0.7632 | 0.6933 | 0.9800 | 1.0000 | 0.4022 | 1.000 | 0.153 | 0.253 |

All 50 questions were evaluated for every row with cache disabled. The measurements
are the deterministic local metrics defined in Section 4.3, not Ragas scores.

Interpretation of the measured trade-offs:

- **Chunk size.** Moving from 256 to 1,024 tokens raises faithfulness from
  0.742 to 0.767 and recall from 0.986 to 0.987 while shrinking the index from
  168 to 66 chunks. Latency also falls slightly (p95 0.379 s → 0.215 s) because
  fewer points are scored and fewer chunks are assembled. The gain from 512 to
  1,024 is small, and BGE-small truncates inputs at 512 tokens, so the 1,024
  configuration effectively embeds the first half of each chunk. 512 tokens is
  the safer default: it keeps whole clauses together without relying on
  truncation.
- **Overlap.** 20% overlap gives the best precision (0.995) and relevancy
  (0.707) at a cost of only two extra chunks (97 → 99). 0% overlap loses
  boundary evidence and has the lowest precision and recall. The differences
  are small on this corpus because policy clauses are short and well separated,
  but 10–20% overlap is the better robustness choice for documents whose
  answers straddle a chunk boundary.
- **Top-k.** k=3 loses recall (0.936 vs 0.979) because some reference evidence
  is never retrieved. k=10 reaches perfect recall (1.000) but lowers relevancy
  (0.693) and correctness (0.402), since the extra context distracts the
  extractive generator and dilutes the prompt. k=5 is the best balance on this
  corpus.
- **Quality ceiling.** Answer correctness stays near 0.40 for every
  configuration because the mock generator quotes the first sentences of a
  chunk instead of synthesising an answer. The configuration sweep is still
  valid for retrieval comparisons, but it cannot show LLM synthesis quality;
  that requires a Groq key and the Ragas engine.

The measured results differ from the illustrative table in the assignment in
one important way: the local metrics are dominated by retrieval (precision and
recall above 0.97 everywhere) while the extractive answer score remains low.
This is expected from the offline evaluator and is not a claim about Groq output
quality.

## 6. Real-LLM mode and Ragas

To run the real pipeline:

```bash
# .env
LLM_MODE=groq
LLM_API_KEY=gsk_...
LLM_MODEL=llama-3.3-70b-versatile
```

Then:

```bash
docker compose up -d --build generation gateway
python scripts/smoke_test.py --timeout 120
docker compose --profile eval run --rm evaluation \
  python services/evaluation/evaluate.py --engine ragas --sleep 1
```

Cost estimate at Groq's listed prices (USD 0.59 / 1M input tokens and USD 0.79 /
1M output tokens, subject to change): a typical mock trace used 2,314 input and
228 output tokens, about **USD 0.00155 per query**, or roughly USD 1.55 per
1,000 queries. Retrieval and embedding are local and add no API cost.

External rate limits are the dominant production concern. The generation client
retries 429/5xx responses with exponential backoff and returns a typed 503 when
the provider remains unavailable; it never caches a partial or error answer.

## 7. Load testing and scalability

### 7.1 Locust workload

`loadtest/locustfile.py` sends real gateway queries from a 28-question pool with
cache disabled, plus small health/documents/metrics probes. Workloads follow the
assignment: 1, 10, 25, 50 and 100 concurrent users.

The table below is the final measured run on the images built from this commit.
Each point runs 45 s after every embedding replica reports Docker-healthy, with
cache disabled and mock generation. No run is discarded: a controlled 503 from
the gateway counts as a failed request. Resource columns are Prometheus averages
over the final minute of the run, summed across replicas.

| Replicas | Users | Requests | RPS | Avg ms | P50 ms | P95 ms | P99 ms | Error rate | CPU gw % | CPU emb % | Mem emb MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 11 | 0.27 | 648 | 550 | 2,600 | 2,600 | 0.00% | 1.2 | 0.6 | 290 |
| 1 | 10 | 88 | 2.11 | 1846 | 1500 | 4,700 | 5,300 | 0.00% | 20.6 | 55.4 | 290 |
| 1 | 25 | 139 | 3.20 | 4411 | 3900 | 9,000 | 9,400 | 0.00% | 76.0 | 107.6 | 292 |
| 1 | 50 | 161 | 3.65 | 8762 | 8500 | 15,000 | 15,000 | 0.00% | 21.6 | 40.5 | 292 |
| 1 | 100 | 157 | 3.89 | 10621 | 8200 | 28,000 | 30,000 | 32.48% | 66.0 | 143.4 | 292 |
| 2 | 1 | 12 | 0.30 | 570 | 490 | 1,300 | 1,300 | 0.00% | 0.2 | 13.6 | 527 |
| 2 | 10 | 111 | 2.55 | 815 | 630 | 2,200 | 2,700 | 0.00% | 15.9 | 9.9 | 577 |
| 2 | 25 | 153 | 3.56 | 3861 | 3600 | 7,500 | 8,900 | 0.00% | 96.0 | 170.2 | 586 |
| 2 | 50 | 172 | 3.88 | 8090 | 7900 | 15,000 | 16,000 | 0.00% | 38.9 | 85.1 | 578 |
| 2 | 100 | 158 | 3.63 | 13921 | 14000 | 26,000 | 27,000 | 18.99% | 44.2 | 180.5 | 579 |
| 4 | 1 | 15 | 0.35 | 373 | 360 | 770 | 770 | 0.00% | 1.5 | 106.1 | 996 |
| 4 | 10 | 121 | 2.78 | 709 | 460 | 2,000 | 2,300 | 0.00% | 3.1 | 46.5 | 1145 |
| 4 | 25 | 236 | 5.35 | 1691 | 1400 | 4,500 | 5,500 | 0.00% | 20.7 | 169.3 | 1168 |
| 4 | 50 | 312 | 7.13 | 3664 | 3200 | 7,600 | 9,600 | 0.00% | 53.0 | 212.0 | 1146 |
| 4 | 100 | 252 | 5.61 | 9636 | 9200 | 19,000 | 23,000 | 0.00% | 83.8 | 127.5 | 1147 |

![Throughput vs concurrent users](loadtest/results/loadtest_matrix_throughput.png)

![P95 latency vs concurrent users](loadtest/results/loadtest_matrix_p95.png)

![Error rate vs concurrent users](loadtest/results/loadtest_matrix_errors.png)

![Embedding CPU vs concurrent users](loadtest/results/loadtest_matrix_cpu.png)

**Throughput and latency.** At one replica, throughput plateaus at 3.2–3.9
query req/s from 25 users upward while p95 grows from 9.0 s to 28 s: the queue
absorbs load until the gateway's 5 s backpressure wait is exceeded. Adding the
second replica improves light-load latency (p95 4.7 s → 2.2 s at 10 users) and
reduces peak-load rejections from 32.5% to 19.0%, but does not move the 50-user
throughput plateau. Four replicas do: at 25 users throughput rises 3.20 → 5.35
req/s (+67%) and p95 halves 9.0 → 4.5 s; at 50 users throughput rises 3.65 →
7.13 req/s (+95%) and p95 halves 15.0 → 7.6 s. At 100 users only the four-replica
configuration completes every one of the 252 measured requests (0% errors)
instead of returning controlled 503s, though accepted requests still take 19 s
at p95 because the offered load exceeds capacity.

**Resources and bottleneck.** Embedding memory is linear at roughly 290 MB per
replica (1.15 GB at four replicas); gateway memory stays at 60–68 MB and
retrieval at about 100 MB. CPU is dominated by ONNX inference and peaks at 212%
summed across four embedding replicas, while the gateway reaches 84% at peak.
The four-core host is the ceiling: four replicas remove the 503s but cannot make
100 users fast, because each query still needs a CPU-bound embedding pass.
Retrieval is not the bottleneck (stage p95 about 0.17 s), and mock generation
adds only about 0.07 s. Further gains require more cores, GPU inference, or a
cheaper embedding path, not more retrieval replicas.

**Measurement noise and readiness.** A 45 s run with 1–4 s randomised think time
has noticeable run-to-run variation; differences below roughly 10% (for example
2.11 vs 2.55 req/s at 10 users) are not significant. New embedding replicas need
3–17 s to load the ONNX model, so the matrix waits for Docker health before
starting Locust. Without that gate the four-replica low-load rows measured
cold-start contention and looked worse than one replica. The pilot also exposed
rare nginx-to-uvicorn keep-alive resets; all service images now set
`--timeout-keep-alive 75`, and the matrix above was rerun on the rebuilt images.

### 7.2 Replica scaling with a fixed workload

`scripts/scaling_demo.py` scales a service and runs 120 requests at concurrency
8 against the full pipeline, with cache disabled. The host has 4 CPUs.

| Service | Replicas | Throughput (req/s) | Mean (ms) | p95 (ms) | p99 (ms) | Errors |
|---|---:|---:|---:|---:|---:|---:|
| embedding | 1 | 4.02 | 1,941 | 2,876 | 2,998 | 0/120 |
| embedding | 2 | 7.27 | 1,054 | 1,828 | 2,402 | 1/120 |
| embedding | 4 | 8.88 | 887 | 1,420 | 1,588 | 0/120 |
| retrieval | 1 | 6.31 | 1,237 | 2,096 | 2,480 | 0/120 |
| retrieval | 2 | 6.62 | 1,176 | 1,637 | 1,757 | 0/120 |
| retrieval | 4 | 4.47 | 1,719 | 2,489 | 2,574 | 0/120 |

**Bottleneck analysis.** Embedding is the end-to-end bottleneck. Scaling it from
1 to 4 replicas raises throughput by 121% and cuts p95 latency by 51%, but the
returns diminish at fixed concurrency: 1 → 2 adds 81% throughput while 2 → 4
adds 22%, because the four-core host starts to saturate. Under the open-loop
matrix, four replicas are still the only configuration that clears the peak-load
backpressure threshold (Section 7.1). Retrieval is not the bottleneck: the
Prometheus stage p95 for retrieval was about 0.17 s while the embedding stage p95
was about 2.19 s during the same runs. Adding retrieval replicas therefore
cannot improve end-to-end latency and the four-replica retrieval run is slower
due to CPU contention and measurement noise. The correct scaling lever for this
workload is embedding capacity, followed by LLM concurrency in real mode.

### 7.3 Qdrant sharding and replication

The default deployment is one Qdrant peer with two logical shards (97 points
split 49/48). That proves logical partitioning but not failover.
`scripts/qdrant_cluster_demo.py` starts an isolated three-node cluster on ports
6343–6345 with its own volumes and network, so the live `insurance_policies`
collection is never touched. Measured on 2026-12-10:

- The cluster reported 3 peers and an active leader.
- The demo collection held 12 real policy chunks (384 dimensions), 2 shards and
  replication factor 2.
- Placement was shard 0 (8 points) on nodes 1 and 3, and shard 1 (4 points) on
  nodes 2 and 3. Both shards therefore had two `Active` copies on different
  peers.
- Before failover, every node returned all 12 points in a cluster-wide count and
  an identical top-3 query result.
- After stopping node 2, nodes 1 and 3 still returned **12/12 points** and the
  same top-3 results; reads continued with one peer down.
- After restarting node 2, all three peers returned **12/12 points**, and the
  cluster returned to 3 peers with an active leader.

Evidence:
`loadtest/results/qdrant_cluster_demo_20261210T065203Z.json` and `.md`. This is
the replication evidence for the assignment's "Qdrant node fails" scenario. The
single-node stop in Section 8 intentionally returns a clean 503 because no
replica exists on that deployment.

## 8. Reliability and fault tolerance

`scripts/fault_injection.py` automates the failure scenarios and restores every
container it touches; the abstention row is measured by the 50-question
evaluation instead.

| Scenario | Expected | Measured result |
|---|---|---|
| Retrieval replica paused | nginx routes to the healthy replica | **20/20 succeeded**, 18.7 s total; nginx marked the frozen upstream down after `max_fails=3` |
| Embedding replica stopped | nginx routes to the healthy replica | **10/10 succeeded**, 7.1 s; the remaining replica absorbed the traffic |
| Redis stopped | Queries continue without cache | **8/8 succeeded**, 10.4 s; gateway logged cache degradation |
| Qdrant stopped (single node) | Clean 503, no hang or stack trace | **503** `{"detail":"retrieval service unavailable"}`; recovered after restart |
| Qdrant peer stopped (3-node, RF=2) | Reads continue from surviving replicas | **12/12** points returned by both survivors and identical top-3 results; peer rejoined with **12/12** after restart (Section 7.3) |
| Generation stopped | Clean 503 | **503** `{"detail":"generation service unavailable"}`; recovered after restart |
| Invalid input | 422/typed error, ingestion stays healthy | Job `status=failed`, 1 failed document, `/health` stayed **200**, service did not crash |
| Duplicate document | No duplicate points | Job `completed`, **5 skipped**, 0 failed; registry hash check prevented re-indexing |
| Relevant context unavailable | Abstain instead of unsupported generation | **10/10** unanswerable and irrelevant questions abstained; 40/40 answerable questions answered |
| High concurrent load | Backpressure instead of unbounded queueing | Semaphore returns `503 server busy` when the queue wait exceeds `BACKPRESSURE_WAIT_SECONDS`; the Locust matrix records the resulting error rate |

The full run is stored in
`loadtest/results/fault_injection_20261210T060457Z.json` (7/7 scenarios passed).
One lesson from the first attempt is worth recording: the embedding scenario
originally stopped a replica 12 s after scaling, before the new container had
loaded its ONNX model, and 3/10 requests returned 503. Waiting for both
replicas to report Docker-healthy before injecting the fault made the test
deterministic (10/10). In production this is the same readiness requirement that
Kubernetes expresses with readiness probes; scaling a model server without one
creates a window in which the load balancer sends traffic to a cold replica.

Recovery details:

- nginx uses `proxy_next_upstream ... non_idempotent` and `max_fails=3
  fail_timeout=10s` on each internal upstream.
- The gateway has per-dependency timeouts and two retries with exponential
  backoff.
- Redis clients use a 1-second connect/read timeout, so an unavailable cache
  cannot stall a query.
- A generation error is never written to the cache.

## 9. Observability

### 9.1 Live endpoints

| Component | URL | Credentials |
|---|---|---|
| API / Swagger | http://localhost:8080/docs | none |
| Grafana | http://localhost:3000 | admin / admin |
| Prometheus | http://localhost:9090 | none |
| Qdrant dashboard | http://localhost:6333/dashboard | none |
| cAdvisor | http://localhost:8081 | none |
| Docker stats exporter | http://localhost:9101/metrics | none |
| Loki | queried through Grafana → Explore | none |

### 9.2 Metrics

Prometheus scrapes every service through Docker DNS service discovery, so new
replicas are scraped without config edits. The metric namespace is `rag_*`:

- request count and latency by service/endpoint/status
- stage latency for embedding, retrieval, generation and ingestion
- token counts, estimated cost, cache hits/misses, abstentions
- ingested chunks, indexed points, index version, ingestion failures
- per-container CPU and memory from the custom Docker stats exporter

Docker Desktop does not expose per-container cgroups to cAdvisor, so cAdvisor
only reports the root cgroup. `infra/docker-stats/exporter.py` fills that gap by
reading the Docker Engine API and exposing
`rag_container_cpu_percent{container,service}` and
`rag_container_memory_bytes{container,service}`.

### 9.3 Alerts

`infra/prometheus/alerts.yml` defines eight rules:

| Alert | Condition | Severity |
|---|---|---|
| ServiceDown | `up == 0` for 2 min | critical |
| HighErrorRate | 5xx ratio > 5% for 5 min | critical |
| HighP95Latency | gateway p95 > 10 s for 5 min | warning |
| HighLLMLatency | generation p95 > 20 s for 5 min | warning |
| EmbeddingServiceSlow | embedding p95 > 5 s for 5 min | warning |
| IngestionFailures | any failure in 10 min | warning |
| GatewayNoTraffic | no queries for 15 min | warning |
| IngestionStalled | no ingestion traffic for 30 min | info |

The Prometheus targets page showed every application, Qdrant, Grafana, Loki,
cAdvisor and the Docker stats exporter as `up` after startup.

### 9.4 Logs

All services emit single-line JSON to stdout with `timestamp`, `level`,
`service`, `request_id`, `path`, `status_code` and `latency_ms`. Promtail
discovers Docker containers through the socket and ships logs to Loki. Grafana's
dashboard includes a Loki panel filtered to `level="ERROR"`, and any request can
be traced across gateway → embedding → retrieval → generation by its request ID.

## 10. Security and cost

- Secrets are read from environment variables. `.env` is git-ignored;
  `.env.example` contains placeholders only.
- Uploads accept only PDF/TXT, sanitise filenames and confine reads to the
  `data/policies` and `data/uploads` allow-list.
- Only nginx, Grafana, Prometheus, Qdrant, cAdvisor and the stats exporter
  publish host ports; application services stay on the internal network.
- The Docker socket is mounted read-only into the stats exporter.
- Production hardening not implemented in this demo: TLS, API authentication,
  Redis AUTH, Qdrant API key, network policies, non-root containers and image
  scanning.
- LLM cost is the only per-query external cost; embedding and vector search run
  locally. See Section 6 for the estimate.

## 11. Limitations and future work

1. **No real LLM measurements in this environment.** Mock mode validates
   infrastructure but not synthesis quality. Configure a Groq key and rerun the
   Ragas evaluation for the final reported quality numbers.
2. **Single-node Qdrant for the load tests.** Two logical shards are configured,
   but replication factor 1 is the only valid setting on one peer. A separate
   three-node demo with replication factor 2 ran on the same host and verified
   that reads survive one peer stop (Section 7.3). It used isolated ports and
   volumes and is not part of the load-test numbers, which were measured on the
   default single-node deployment.
3. **Four-core host.** CPU contention limits embedding scaling: four replicas
   consume about two cores for inference and the gateway peaks at 84% at 100
   users, while p95 latency still reaches 19 s. Production should give each ONNX
   worker dedicated CPU or use GPU inference.
4. **Mock abstention rules.** The local extractor uses conservative fact checks
   for premiums, turnaround times, focal-person emails and jewellery limits.
   These are demo-only heuristics; the real LLM uses the grounded prompt and
   abstention instructions.
5. **Dashboard provisioning.** Grafana dashboards and datasources are
   provisioned as code; the default admin password must be changed for any
   shared deployment.
6. **Future work:** hybrid dense+sparse retrieval with a cross-encoder
   reranker, semantic caching, Kafka-based asynchronous ingestion, Kubernetes
   HPA, OpenTelemetry tracing, per-document versioning, and automated quality
   regression gates in CI.

## 12. Reproduction

```bash
cp .env.example .env          # choose LLM_MODE=mock or groq
docker compose up --build -d
python scripts/ingest.py --force --timeout 1800
python scripts/smoke_test.py --timeout 120

# 50-question evaluation
docker compose --profile eval run --rm evaluation \
  python services/evaluation/evaluate.py --engine local --sleep 0

# parameter experiments
.venv/Scripts/python scripts/experiments.py --reingest

# scaling and fault tolerance
python scripts/scaling_demo.py --service embedding --replicas 1 2 4 --restore
python scripts/fault_injection.py

# Locust (single run)
docker compose --profile loadtest up locust
# full 1/2/4 × 1/10/25/50/100 matrix
python scripts/loadtest_matrix.py
python scripts/plot_loadtest.py       # comparative PNG charts

# isolated three-node Qdrant replication demo (ports 6343-6345)
python scripts/qdrant_cluster_demo.py
```

On Windows/PowerShell, use `.venv\Scripts\python` and note that
`docker compose up` can print progress to stderr and return exit code 1 even
when the stack started successfully; verify with `docker compose ps` and the
health endpoint.

## 13. Conclusion

The project delivers a working RAGOps stack: containerized ingestion,
embedding, retrieval, generation and gateway services; Qdrant sharding and an
optional replication cluster; Redis caching and job state; nginx load balancing;
health checks, retries and controlled backpressure; 50-question evaluation with
Ragas and a deterministic fallback; Locust load tests and scaling experiments;
and end-to-end monitoring, alerting and centralized logging.

The experiments show that embedding capacity is the limiting factor on this
four-core host, that horizontal scaling of embedding roughly doubles throughput
from one to four replicas, and that retrieval is already fast enough. Fault
injection confirms that replica loss and Redis loss degrade gracefully and that
dependency loss produces clean, typed errors. The remaining work is to run the
same evaluation with a real Groq key to replace the mock quality numbers with
real end-to-end RAG measurements.
