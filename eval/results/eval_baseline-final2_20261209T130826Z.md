# RAG Evaluation Report

- Timestamp: baseline-final2_20261209T130826Z
- Engine: local
- Questions: 50 (40 answerable)
- Abstention accuracy: 1.0
- Errors: 0

## Quality metrics (answerable questions)

| Metric | Value |
|---|---:|
| Faithfulness | 0.7587 |
| Answer Relevancy | 0.7026 |
| Context Precision | 0.9850 |
| Context Recall | 0.9788 |
| Answer Correctness | 0.4057 |

## Latency

| Mean | P50 | P95 | P99 |
|---:|---:|---:|---:|
| 0.156s | 0.124s | 0.339s | 0.47s |

## Per category

| Category | Questions | Abstention accuracy | Avg latency |
|---|---:|---:|---:|
| simple_factual | 15 | 1.0 | 0.121s |
| complex_conditional | 10 | 1.0 | 0.121s |
| cross_document | 10 | 1.0 | 0.202s |
| exclusions_limitations | 5 | 1.0 | 0.2s |
| unanswerable | 5 | 1.0 | 0.112s |
| irrelevant | 5 | 1.0 | 0.244s |

## Notes

- Ragas metrics are computed only on answerable questions; abstention accuracy is reported separately.
- Latency is the gateway end-to-end time (`timings.total_ms`).
- Cache is disabled during evaluation so latency reflects the full pipeline.
