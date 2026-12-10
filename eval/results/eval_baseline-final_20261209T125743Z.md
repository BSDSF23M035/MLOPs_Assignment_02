# RAG Evaluation Report

- Timestamp: baseline-final_20261209T125743Z
- Engine: local
- Questions: 50 (40 answerable)
- Abstention accuracy: 0.96
- Errors: 0

## Quality metrics (answerable questions)

| Metric | Value |
|---|---:|
| Faithfulness | 0.7506 |
| Answer Relevancy | 0.7023 |
| Context Precision | 0.9850 |
| Context Recall | 0.9788 |
| Answer Correctness | 0.4044 |

## Latency

| Mean | P50 | P95 | P99 |
|---:|---:|---:|---:|
| 0.118s | 0.109s | 0.203s | 0.242s |

## Per category

| Category | Questions | Abstention accuracy | Avg latency |
|---|---:|---:|---:|
| simple_factual | 15 | 0.9333 | 0.111s |
| complex_conditional | 10 | 0.9 | 0.132s |
| cross_document | 10 | 1.0 | 0.114s |
| exclusions_limitations | 5 | 1.0 | 0.121s |
| unanswerable | 5 | 1.0 | 0.122s |
| irrelevant | 5 | 1.0 | 0.115s |

## Notes

- Ragas metrics are computed only on answerable questions; abstention accuracy is reported separately.
- Latency is the gateway end-to-end time (`timings.total_ms`).
- Cache is disabled during evaluation so latency reflects the full pipeline.
