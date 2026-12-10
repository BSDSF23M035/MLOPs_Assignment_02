#!/usr/bin/env python3
"""Run a 1 / 2 / 4 replica scaling experiment and record the results.

The script uses the Docker CLI, so run it on the machine that hosts the stack:

    python scripts/scaling_demo.py --service retrieval --replicas 1 2 4

It scales the service, waits for the load balancer to see the replicas, runs a
fixed concurrent workload, and writes a JSON + Markdown summary under
``loadtest/results``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "loadtest" / "results"


def compose(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    command = ["docker", "compose", *args]
    print("$", " ".join(command))
    return subprocess.run(command, cwd=ROOT, check=check, text=True, capture_output=True)


def run_benchmark(service: str, replicas: int, args: argparse.Namespace) -> dict:
    label = f"scale-{service}-{replicas}"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "benchmark.py"),
        "--requests",
        str(args.requests),
        "--concurrency",
        str(args.concurrency),
        "--label",
        label,
        "--base-url",
        args.base_url,
        "--output-dir",
        str(RESULTS),
    ]
    if args.cache:
        command.append("--cache")
    print("$", " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)
    matches = sorted(RESULTS.glob(f"{label}_*.json"))
    if not matches:
        raise SystemExit(f"benchmark did not write a result for {label}")
    return json.loads(matches[-1].read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service", default="retrieval")
    parser.add_argument("--replicas", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--requests", type=int, default=80)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--base-url", default="http://localhost:8080")
    parser.add_argument("--settle-seconds", type=float, default=12.0)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--restore", action="store_true", help="scale back to one replica at the end")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    runs: list[dict] = []
    try:
        for replicas in args.replicas:
            print(f"\n=== {args.service}: {replicas} replica(s) ===")
            compose("up", "-d", "--scale", f"{args.service}={replicas}")
            time.sleep(args.settle_seconds)
            runs.append(run_benchmark(args.service, replicas, args))
    finally:
        if args.restore:
            compose("up", "-d", "--scale", f"{args.service}=1", check=False)

    baseline = runs[0] if runs else None
    summary = {
        "timestamp": datetime.now(UTC).isoformat(),
        "service": args.service,
        "requests": args.requests,
        "concurrency": args.concurrency,
        "cache": args.cache,
        "runs": runs,
    }
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    json_path = RESULTS / f"scaling_{args.service}_{timestamp}.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        f"# Scaling experiment: {args.service}",
        "",
        f"- Workload: {args.requests} requests at concurrency {args.concurrency}"
        + (" with response cache" if args.cache else " without cache"),
        f"- Baseline: {baseline['throughput_rps'] if baseline else 0:.2f} req/s, "
        f"p95 {baseline['latency_ms']['p95'] if baseline else 0:.0f} ms",
        "",
        "| Replicas | Throughput (req/s) | Mean (ms) | P95 (ms) | P99 (ms) | Errors | Speedup |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in runs:
        speedup = (run["throughput_rps"] / baseline["throughput_rps"]) if baseline and baseline["throughput_rps"] else 0
        lines.append(
            f"| {run['label'].rsplit('-', 1)[-1]} | {run['throughput_rps']:.2f} | "
            f"{run['latency_ms']['mean']:.0f} | {run['latency_ms']['p95']:.0f} | "
            f"{run['latency_ms']['p99']:.0f} | {run['errors']} | {speedup:.2f}x |"
        )
    md_path = RESULTS / f"scaling_{args.service}_{timestamp}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nwrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
