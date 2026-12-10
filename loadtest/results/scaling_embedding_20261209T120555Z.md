# Scaling experiment: embedding

- Workload: 100 requests at concurrency 8 without cache
- Baseline: 9.35 req/s, p95 1103 ms

| Replicas | Throughput (req/s) | Mean (ms) | P95 (ms) | P99 (ms) | Errors | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9.35 | 834 | 1103 | 1178 | 0 | 1.00x |
| 2 | 8.47 | 927 | 1416 | 1449 | 0 | 0.91x |
| 4 | 6.68 | 1177 | 2063 | 2610 | 0 | 0.71x |
