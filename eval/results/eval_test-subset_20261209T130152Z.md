# RAG Evaluation Report

- Timestamp: test-subset_20261209T130152Z
- Engine: local
- Questions: 30 (25 answerable)
- Abstention accuracy: 1.0
- Errors: 0

## Quality metrics (answerable questions)

| Metric | Value |
|---|---:|
| Faithfulness | 0.7682 |
| Answer Relevancy | 0.7043 |
| Context Precision | 0.9760 |
| Context Recall | 0.9759 |
| Answer Correctness | 0.3918 |

## Latency

| Mean | P50 | P95 | P99 |
|---:|---:|---:|---:|
| 0.109s | 0.095s | 0.184s | 0.187s |

## Per category

| Category | Questions | Abstention accuracy | Avg latency |
|---|---:|---:|---:|
| simple_factual | 15 | 1.0 | 0.105s |
| complex_conditional | 10 | 1.0 | 0.113s |
| unanswerable | 5 | 1.0 | 0.113s |

## Notes

- Ragas metrics are computed only on answerable questions; abstention accuracy is reported separately.
- Latency is the gateway end-to-end time (`timings.total_ms`).
- Cache is disabled during evaluation so latency reflects the full pipeline.
