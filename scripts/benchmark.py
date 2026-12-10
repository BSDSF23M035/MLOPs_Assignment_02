#!/usr/bin/env python3
"""Concurrent load generator for the RAG gateway.

This intentionally depends only on the Python standard library so it can run
from any laptop or CI runner. Each virtual user sends one query and waits for
the full embedding -> retrieval -> generation pipeline.

Examples:
    python scripts/benchmark.py --requests 100 --concurrency 8 --label warm
    python scripts/benchmark.py --requests 100 --concurrency 8 --label warm --cache
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

from ragops_client import ApiError, load_questions, percentile, request_json, wait_for_health, write_json

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUESTIONS = ROOT / "eval" / "eval_dataset.json"
DEFAULT_OUTPUT = ROOT / "loadtest" / "results"
CSV_HEADER = [
    "timestamp",
    "label",
    "concurrency",
    "requests",
    "success",
    "errors",
    "error_rate",
    "throughput_rps",
    "latency_mean_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "cache",
    "base_url",
]


def run_one(
    base_url: str,
    question: str,
    top_k: int,
    cache: bool,
    timeout: float,
    latencies: list[float],
    statuses: dict[str, int],
    errors: list[str],
    lock: threading.Lock,
) -> None:
    started = time.perf_counter()
    try:
        status, payload = request_json(
            base_url,
            "POST",
            "/v1/query",
            {"question": question, "top_k": top_k, "use_cache": cache},
            timeout=timeout,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000
        with lock:
            latencies.append(elapsed_ms)
            statuses[str(status)] = statuses.get(str(status), 0) + 1
        if not payload.get("answer"):
            with lock:
                errors.append("empty answer")
    except ApiError as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000
        with lock:
            latencies.append(elapsed_ms)
            statuses[str(exc.status)] = statuses.get(str(exc.status), 0) + 1
            errors.append(f"{exc.status}: {exc.body[:160]}")
    except Exception as exc:  # noqa: BLE001
        with lock:
            statuses["exception"] = statuses.get("exception", 0) + 1
            errors.append(f"{type(exc).__name__}: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8080")
    parser.add_argument("--requests", type=int, default=60)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--cache", action="store_true", help="enable the gateway response cache")
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--questions-file", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()

    questions = load_questions(args.questions_file)
    if not questions:
        raise SystemExit("no questions available")
    wait_for_health(args.base_url, timeout=300)

    for index in range(args.warmup):
        try:
            request_json(
                args.base_url,
                "POST",
                "/v1/query",
                {"question": questions[index % len(questions)], "use_cache": args.cache, "top_k": args.top_k},
                timeout=args.timeout,
            )
        except ApiError as exc:
            print(f"warmup request failed: {exc}")

    latencies: list[float] = []
    statuses: dict[str, int] = {}
    errors: list[str] = []
    lock = threading.Lock()
    started = time.perf_counter()

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(
                run_one,
                args.base_url,
                questions[index % len(questions)],
                args.top_k,
                args.cache,
                args.timeout,
                latencies,
                statuses,
                errors,
                lock,
            )
            for index in range(args.requests)
        ]
        for completed, future in enumerate(as_completed(futures), start=1):
            future.result()
            if completed % max(1, args.requests // 10) == 0:
                print(f"  {completed}/{args.requests} requests", flush=True)

    elapsed = time.perf_counter() - started
    success = statuses.get("200", 0)
    result = {
        "label": args.label,
        "timestamp": datetime.now(UTC).isoformat(),
        "base_url": args.base_url,
        "concurrency": args.concurrency,
        "requests": args.requests,
        "warmup": args.warmup,
        "cache": args.cache,
        "top_k": args.top_k,
        "duration_s": round(elapsed, 3),
        "success": success,
        "errors": len(errors),
        "error_rate": round(len(errors) / max(1, args.requests), 4),
        "throughput_rps": round(args.requests / max(elapsed, 1e-9), 3),
        "status_counts": statuses,
        "latency_ms": {
            "mean": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "p50": round(percentile(latencies, 50), 2),
            "p90": round(percentile(latencies, 90), 2),
            "p95": round(percentile(latencies, 95), 2),
            "p99": round(percentile(latencies, 99), 2),
            "max": round(max(latencies), 2) if latencies else 0.0,
        },
        "sample_errors": errors[:10],
    }

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    json_path = args.output_dir / f"{args.label}_{timestamp}.json"
    write_json(json_path, result)
    csv_path = args.output_dir / "benchmarks.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow(CSV_HEADER)
        writer.writerow(
            [
                result["timestamp"],
                args.label,
                args.concurrency,
                args.requests,
                success,
                len(errors),
                result["error_rate"],
                result["throughput_rps"],
                result["latency_ms"]["mean"],
                result["latency_ms"]["p50"],
                result["latency_ms"]["p95"],
                result["latency_ms"]["p99"],
                args.cache,
                args.base_url,
            ]
        )

    print(json.dumps(result, indent=2))
    print(f"wrote {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
