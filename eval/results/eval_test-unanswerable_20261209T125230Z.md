# RAG Evaluation Report

- Timestamp: test-unanswerable_20261209T125230Z
- Engine: local
- Questions: 5 (0 answerable)
- Abstention accuracy: 1.0
- Errors: 0

## Quality metrics (answerable questions)

| Metric | Value |
|---|---:|
| Faithfulness | 0.0000 |
| Answer Relevancy | 0.0000 |
| Context Precision | 0.0000 |
| Context Recall | 0.0000 |
| Answer Correctness | 0.0000 |

## Latency

| Mean | P50 | P95 | P99 |
|---:|---:|---:|---:|
| 0.11s | 0.111s | 0.127s | 0.127s |

## Per category

| Category | Questions | Abstention accuracy | Avg latency |
|---|---:|---:|---:|
| unanswerable | 5 | 1.0 | 0.11s |

## Notes

- Ragas metrics are computed only on answerable questions; abstention accuracy is reported separately.
- Latency is the gateway end-to-end time (`timings.total_ms`).
- Cache is disabled during evaluation so latency reflects the full pipeline.
