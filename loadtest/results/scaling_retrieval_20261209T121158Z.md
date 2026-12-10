# Scaling experiment: retrieval

- Workload: 120 requests at concurrency 8 without cache
- Baseline: 6.31 req/s, p95 2096 ms

| Replicas | Throughput (req/s) | Mean (ms) | P95 (ms) | P99 (ms) | Errors | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6.31 | 1237 | 2096 | 2480 | 0 | 1.00x |
| 2 | 6.62 | 1176 | 1637 | 1757 | 0 | 1.05x |
| 4 | 4.47 | 1719 | 2489 | 2574 | 0 | 0.71x |
