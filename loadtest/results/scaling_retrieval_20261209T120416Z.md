# Scaling experiment: retrieval

- Workload: 100 requests at concurrency 8 without cache
- Baseline: 8.11 req/s, p95 1862 ms

| Replicas | Throughput (req/s) | Mean (ms) | P95 (ms) | P99 (ms) | Errors | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8.11 | 966 | 1862 | 2002 | 0 | 1.00x |
| 2 | 7.64 | 1010 | 1490 | 1571 | 0 | 0.94x |
| 4 | 7.21 | 1084 | 1783 | 1925 | 0 | 0.89x |
