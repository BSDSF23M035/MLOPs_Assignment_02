#!/usr/bin/env python3
"""Run the load-test matrix required by the assignment.

For each replica count (default 1, 2, 4 of the embedding service) and each
number of concurrent Locust users (1, 10, 25, 50, 100), the script scales the
service, runs a headless Locust test, and records throughput, latency, error
rate and container CPU/memory from Prometheus.

Usage:
    python scripts/loadtest_matrix.py
    python scripts/loadtest_matrix.py --service embedding --replicas 1 2 4
    python scripts/loadtest_matrix.py --duration 60s --restore

Raw Locust CSV files and logs are kept under ``loadtest/results``.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "loadtest" / "results"
QUERY_NAME = "/v1/query"


def run(command: list[str], check: bool = True) -> subprocess.CompletedProcess:
    print("$", " ".join(command), flush=True)
    return subprocess.run(command, cwd=ROOT, check=check, text=True, capture_output=True)


def compose(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return run(["docker", "compose", *args], check=check)


def container_ids(service: str) -> list[str]:
    output = subprocess.run(
        ["docker", "compose", "ps", "-q", service],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    ).stdout.strip()
    return [line.strip() for line in output.splitlines() if line.strip()]


def wait_for_healthy(service: str, count: int, timeout: float = 300.0) -> None:
    """Wait for every replica to pass its Docker health check.

    A new embedding replica loads the ONNX model before it can serve. Starting
    the load generator before that point measures cold-start contention rather
    than steady-state scaling.
    """
    deadline = time.time() + timeout
    last: list[str] = []
    while time.time() < deadline:
        ids = container_ids(service)
        if len(ids) >= count:
            last = [
                subprocess.run(
                    ["docker", "inspect", "--format", "{{.State.Health.Status}}", cid],
                    check=False,
                    text=True,
                    capture_output=True,
                ).stdout.strip()
                for cid in ids
            ]
            if len(last) >= count and all(status == "healthy" for status in last):
                return
        time.sleep(3)
    raise RuntimeError(
        f"{service} did not reach {count} healthy replicas within {timeout}s "
        f"(last statuses: {last})"
    )


def scale(service: str, replicas: int) -> None:
    compose("up", "-d", "--scale", f"{service}={replicas}")
    deadline = time.time() + 120
    while time.time() < deadline:
        if len(container_ids(service)) >= replicas:
            break
        time.sleep(2)
    else:
        raise RuntimeError(f"{service} did not reach {replicas} replicas")
    wait_for_healthy(service, replicas, timeout=300 if service == "embedding" else 120)


def prometheus(expr: str) -> list[dict]:
    url = "http://localhost:9090/api/v1/query?" + urllib.parse.urlencode({"query": expr})
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            payload = json.load(response)
        return payload.get("data", {}).get("result", [])
    except Exception:  # noqa: BLE001 - metrics are informative, not fatal
        return []


def metrics_snapshot() -> dict:
    snapshot: dict = {}
    cpu = prometheus("sum by (service) (avg_over_time(rag_container_cpu_percent[1m]))")
    for item in cpu:
        service = item.get("metric", {}).get("service")
        if service:
            snapshot[f"cpu_{service}_pct"] = round(float(item["value"][1]), 2)
    memory = prometheus("sum by (service) (rag_container_memory_bytes)")
    for item in memory:
        service = item.get("metric", {}).get("service")
        if service:
            snapshot[f"mem_{service}_mb"] = round(float(item["value"][1]) / (1024 * 1024), 1)
    return snapshot


def locust_stats(csv_path: Path) -> dict:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    query = next((row for row in rows if row.get("Name") == QUERY_NAME), None)
    if query is None:
        query = next((row for row in rows if row.get("Name") == "Aggregated"), None)
    if query is None:
        raise RuntimeError(f"no aggregate row in {csv_path}")

    requests = int(float(query.get("Request Count") or 0))
    failures = int(float(query.get("Failure Count") or 0))
    return {
        "requests": requests,
        "failures": failures,
        "error_rate": round(failures / requests, 4) if requests else 0.0,
        "rps": round(float(query.get("Requests/s") or 0), 2),
        "avg_ms": round(float(query.get("Average Response Time") or 0), 1),
        "p50_ms": round(float(query.get("50%") or 0), 1),
        "p95_ms": round(float(query.get("95%") or 0), 1),
        "p99_ms": round(float(query.get("99%") or 0), 1),
        "max_ms": round(float(query.get("100%") or 0), 1),
    }


def write_matrix_csv(rows: list[dict]) -> Path:
    if not rows:
        raise SystemExit("no successful load-test runs")
    fieldnames = list(rows[0].keys())
    csv_path = RESULTS / "loadtest_matrix.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service", default="embedding")
    parser.add_argument("--replicas", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--users", nargs="+", type=int, default=[1, 10, 25, 50, 100])
    parser.add_argument("--duration", default="45s")
    parser.add_argument("--spawn-rate", type=int, default=10)
    parser.add_argument("--restore", action="store_true", default=True)
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for replicas in args.replicas:
        scale(args.service, replicas)
        for users in args.users:
            prefix = f"matrix_{args.service}_r{replicas}_u{users}"
            command = [
                "docker",
                "compose",
                "--profile",
                "loadtest",
                "run",
                "--rm",
                "--no-deps",
                "locust",
                "-f",
                "/mnt/locust/locustfile.py",
                "--host",
                "http://gateway:8000",
                "--headless",
                "-u",
                str(users),
                "-r",
                str(min(args.spawn_rate, users)),
                "-t",
                args.duration,
                "--only-summary",
                "--csv",
                f"/mnt/locust/results/{prefix}",
            ]
            print(f"\n=== {args.service} replicas={replicas} users={users} ===", flush=True)
            completed = run(command, check=False)
            (RESULTS / f"{prefix}.log").write_text(
                (completed.stdout or "") + "\n" + (completed.stderr or ""), encoding="utf-8"
            )
            stats_path = RESULTS / f"{prefix}_stats.csv"
            if not stats_path.exists():
                print(
                    f"Locust produced no stats (exit {completed.returncode}); see {prefix}.log",
                    flush=True,
                )
                continue
            # Locust exits non-zero when requests fail. A non-zero exit is not a
            # reason to discard the measurement: under peak load the gateway is
            # expected to return controlled 503 backpressure, and the error rate
            # is exactly what the assignment asks us to report.
            try:
                stats = locust_stats(stats_path)
            except Exception as exc:  # noqa: BLE001
                print(f"could not parse {stats_path.name}: {exc}", flush=True)
                continue
            row = {
                "service": args.service,
                "replicas": replicas,
                "users": users,
                **stats,
                **metrics_snapshot(),
            }
            rows.append(row)
            write_matrix_csv(rows)
            print(json.dumps(row, indent=2), flush=True)
            time.sleep(3)
        if args.restore:
            compose("up", "-d", "--scale", f"{args.service}=1", check=False)
            time.sleep(5)

    if not rows:
        raise SystemExit("no successful load-test runs")

    csv_path = write_matrix_csv(rows)

    lines = [
        "# Load-test matrix",
        "",
        f"- Service scaled: `{args.service}`",
        f"- Duration per run: {args.duration}",
        "- Locust workload: 28-question pool, cache disabled, mock LLM",
        "",
        "| Replicas | Users | Requests | RPS | Avg ms | P95 ms | P99 ms | Error rate | CPU gateway % | CPU emb % | Mem emb MB |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| {replicas} | {users} | {requests} | {rps} | {avg_ms} | {p95_ms} | {p99_ms} | "
            "{error_rate:.2%} | {cpu_gateway_pct} | {cpu_embedding_pct} | {mem_embedding_mb} |".format(
                **{
                    "cpu_gateway_pct": row.get("cpu_gateway_pct", "n/a"),
                    "cpu_embedding_pct": row.get("cpu_embedding_pct", "n/a"),
                    "mem_embedding_mb": row.get("mem_embedding_mb", "n/a"),
                    **row,
                }
            )
        )
    lines += ["", "Generated by `scripts/loadtest_matrix.py`; raw CSVs are in `loadtest/results`."]
    (RESULTS / "loadtest_matrix.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {csv_path} and {RESULTS / 'loadtest_matrix.md'}")


if __name__ == "__main__":
    main()
