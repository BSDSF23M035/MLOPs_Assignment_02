# Scaling experiment: embedding

- Workload: 120 requests at concurrency 8 without cache
- Baseline: 4.02 req/s, p95 2876 ms

| Replicas | Throughput (req/s) | Mean (ms) | P95 (ms) | P99 (ms) | Errors | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.02 | 1941 | 2876 | 2998 | 0 | 1.00x |
| 2 | 7.27 | 1054 | 1828 | 2402 | 1 | 1.81x |
| 4 | 8.88 | 887 | 1420 | 1588 | 0 | 2.21x |
