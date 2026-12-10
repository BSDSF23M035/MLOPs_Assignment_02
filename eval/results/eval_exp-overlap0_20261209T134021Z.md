# RAG Evaluation Report

- Timestamp: exp-overlap0_20261209T134021Z
- Engine: local
- Questions: 50 (40 answerable)
- Abstention accuracy: 1.0
- Errors: 0

## Quality metrics (answerable questions)

| Metric | Value |
|---|---:|
| Faithfulness | 0.7561 |
| Answer Relevancy | 0.7007 |
| Context Precision | 0.9800 |
| Context Recall | 0.9771 |
| Answer Correctness | 0.4060 |

## Latency

| Mean | P50 | P95 | P99 |
|---:|---:|---:|---:|
| 0.134s | 0.11s | 0.226s | 0.339s |

## Per category

| Category | Questions | Abstention accuracy | Avg latency |
|---|---:|---:|---:|
| simple_factual | 15 | 1.0 | 0.117s |
| complex_conditional | 10 | 1.0 | 0.128s |
| cross_document | 10 | 1.0 | 0.13s |
| exclusions_limitations | 5 | 1.0 | 0.228s |
| unanswerable | 5 | 1.0 | 0.148s |
| irrelevant | 5 | 1.0 | 0.094s |

## Notes

- Ragas metrics are computed only on answerable questions; abstention accuracy is reported separately.
- Latency is the gateway end-to-end time (`timings.total_ms`).
- Cache is disabled during evaluation so latency reflects the full pipeline.
