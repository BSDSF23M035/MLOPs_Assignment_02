#!/usr/bin/env python3
"""Fault-injection checks for graceful degradation.

Scenarios:
  * ``replica``    - pause one of two retrieval replicas; nginx must route
                     around it and requests must keep succeeding.
  * ``embedding``  - stop one of two embedding replicas; nginx must route around
                     it and requests must keep succeeding.
  * ``redis``      - stop Redis; queries must still work with the cache
                     disabled (the gateway degrades, it does not fail).
  * ``qdrant``     - stop the single Qdrant peer; retrieval must return a clean
                     503 instead of hanging or crashing.
  * ``generation`` - stop the generation service; the gateway must return a
                     clean 503 JSON error instead of a hung request or 500.
  * ``invalid``    - upload a non-PDF; the job must fail without crashing.
  * ``duplicate``  - re-ingest without ``force``; the registry must skip it.

The script restores every container it touches, even when an assertion fails.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from ragops_client import ApiError, request_json, wait_for_health, write_json

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "loadtest" / "results"
QUESTION = "What risks are covered under the motor insurance policy?"


def compose(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    command = ["docker", "compose", *args]
    print("$", " ".join(command))
    return subprocess.run(command, cwd=ROOT, check=check, text=True, capture_output=True)


def docker(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    """Pause/unpause by container id.

    ``docker compose pause <id>`` silently no-ops on current Compose versions;
    the Docker CLI is required to freeze a specific container.
    """
    command = ["docker", *args]
    print("$", " ".join(command))
    return subprocess.run(command, check=check, text=True, capture_output=True)


def container_ids(service: str) -> list[str]:
    output = subprocess.run(
        ["docker", "compose", "ps", "-q", service],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    ).stdout.strip()
    return [line.strip() for line in output.splitlines() if line.strip()]


def wait_for_healthy(service: str, count: int, timeout: float = 300.0) -> list[str]:
    """Wait until ``count`` replicas of ``service`` report Docker-healthy.

    Scaling a CPU embedding service is not instantaneous: each new replica has
    to load the ONNX model before it can serve traffic. Stopping a peer before
    that happens makes the failover test measure startup latency instead of
    load-balancer behaviour.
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
                return ids
        time.sleep(3)
    raise RuntimeError(
        f"{service} did not reach {count} healthy replicas within {timeout}s "
        f"(last statuses: {last})"
    )


def wait_for_job(base_url: str, job_id: str, timeout: float = 180.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        _, job = request_json(base_url, "GET", f"/v1/jobs/{job_id}", timeout=30)
        if job.get("status") in {"completed", "failed", "partial"}:
            return job
        time.sleep(2)
    raise RuntimeError(f"job {job_id} did not finish within {timeout}s")


def query_once(base_url: str, cache: bool = False) -> tuple[int, dict | str]:
    try:
        status, payload = request_json(
            base_url,
            "POST",
            "/v1/query",
            {"question": QUESTION, "top_k": 5, "use_cache": cache},
            timeout=60,
        )
        return status, payload
    except ApiError as exc:
        return exc.status, exc.body


def burst(base_url: str, count: int = 20) -> dict:
    successes = 0
    failures = 0
    errors: list[str] = []
    started = time.perf_counter()
    for _ in range(count):
        status, payload = query_once(base_url)
        if status == 200 and isinstance(payload, dict) and payload.get("answer"):
            successes += 1
        else:
            failures += 1
            errors.append(f"{status}: {str(payload)[:120]}")
    return {
        "requests": count,
        "success": successes,
        "failures": failures,
        "success_rate": round(successes / max(1, count), 4),
        "duration_s": round(time.perf_counter() - started, 3),
        "sample_errors": errors[:5],
    }


def scenario_replica(base_url: str) -> dict:
    compose("up", "-d", "--scale", "retrieval=2")
    ids = wait_for_healthy("retrieval", 2, timeout=120)
    if len(ids) < 2:
        raise RuntimeError(f"expected 2 retrieval replicas, found {len(ids)}")
    victim = ids[0]
    try:
        docker("pause", victim)
        time.sleep(2)
        result = burst(base_url, 20)
        result["scenario"] = "retrieval-replica-paused"
        result["victim"] = victim[:12]
        result["passed"] = result["success_rate"] >= 0.9
        return result
    finally:
        docker("unpause", victim, check=False)
        compose("up", "-d", "--scale", "retrieval=2", check=False)


def scenario_redis(base_url: str) -> dict:
    try:
        compose("stop", "redis")
        time.sleep(2)
        result = burst(base_url, 8)
        result["scenario"] = "redis-down"
        result["passed"] = result["success_rate"] >= 0.9
        return result
    finally:
        compose("start", "redis", check=False)
        time.sleep(2)


def scenario_embedding(base_url: str) -> dict:
    compose("up", "-d", "--scale", "embedding=2")
    ids = wait_for_healthy("embedding", 2, timeout=300)
    if len(ids) < 2:
        raise RuntimeError(f"expected 2 embedding replicas, found {len(ids)}")
    victim = ids[0]
    try:
        # A crashed replica refuses connections, so nginx failover is immediate.
        docker("stop", victim)
        time.sleep(2)
        result = burst(base_url, 10)
        result["scenario"] = "embedding-replica-down"
        result["victim"] = victim[:12]
        result["passed"] = result["success_rate"] >= 0.9
        return result
    finally:
        docker("start", victim, check=False)
        compose("up", "-d", "--scale", "embedding=1", check=False)
        time.sleep(5)


def wait_for_qdrant(timeout: float = 90.0) -> None:
    import urllib.request

    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen("http://localhost:6333/readyz", timeout=3) as response:
                if response.status == 200:
                    return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(2)
    raise RuntimeError("Qdrant did not become ready")


def scenario_qdrant(base_url: str) -> dict:
    try:
        compose("stop", "qdrant")
        time.sleep(3)
        status, payload = query_once(base_url)
        result = {
            "scenario": "qdrant-down",
            "status": status,
            "payload": payload if isinstance(payload, str) else json.dumps(payload)[:500],
            # With a single node there is no replica to serve reads; a clean 503
            # is the expected graceful failure.
            "passed": status == 503,
        }
        return result
    finally:
        compose("start", "qdrant", check=False)
        wait_for_qdrant()
        time.sleep(3)


def scenario_invalid_upload(base_url: str) -> dict:
    boundary = "----ragopsfault"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="not-a-policy.pdf"\r\n'
        "Content-Type: application/pdf\r\n\r\n"
        "this is not a PDF\r\n"
        f"--{boundary}--\r\n"
    ).encode()
    request = urllib.request.Request(
        f"{base_url}/v1/ingest/upload",
        data=body,
        method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.load(response)
        job = wait_for_job(base_url, payload["job_id"])
        status, health = request_json(base_url, "GET", "/health", timeout=30)
        return {
            "scenario": "invalid-document",
            "job_status": job.get("status"),
            "failed_documents": job.get("failed"),
            "health_status": status,
            "passed": job.get("status") in {"failed", "partial"} and status == 200,
        }
    except ApiError as exc:
        return {
            "scenario": "invalid-document",
            "status": exc.status,
            "body": exc.body[:300],
            "passed": exc.status in {400, 415, 422},
        }


def scenario_duplicate(base_url: str) -> dict:
    _, payload = request_json(base_url, "POST", "/v1/ingest", {"force": False}, timeout=60)
    job = wait_for_job(base_url, payload["job_id"])
    return {
        "scenario": "duplicate-document",
        "job_status": job.get("status"),
        "skipped": job.get("skipped"),
        "failed": job.get("failed"),
        "passed": job.get("status") == "completed" and int(job.get("skipped") or 0) >= 1,
    }


def scenario_generation(base_url: str) -> dict:
    ids = container_ids("generation")
    if not ids:
        raise RuntimeError("no generation container found")
    try:
        # Stop rather than pause so the failure is an immediate connection
        # refusal; the gateway should surface a clean 503 without hanging.
        for container in ids:
            docker("stop", container)
        time.sleep(2)
        status, payload = query_once(base_url)
        result = {
            "scenario": "generation-down",
            "status": status,
            "payload": payload if isinstance(payload, str) else json.dumps(payload)[:500],
            "passed": status == 503,
        }
        return result
    finally:
        for container in ids:
            docker("start", container, check=False)
        time.sleep(3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8080")
    parser.add_argument(
        "--scenario",
        choices=[
            "all",
            "replica",
            "embedding",
            "redis",
            "qdrant",
            "generation",
            "invalid",
            "duplicate",
        ],
        default="all",
    )
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    args = parser.parse_args()

    wait_for_health(args.base_url, timeout=300)
    scenarios = {
        "replica": scenario_replica,
        "embedding": scenario_embedding,
        "redis": scenario_redis,
        "qdrant": scenario_qdrant,
        "generation": scenario_generation,
        "invalid": scenario_invalid_upload,
        "duplicate": scenario_duplicate,
    }
    selected = scenarios if args.scenario == "all" else {args.scenario: scenarios[args.scenario]}

    results = []
    for name, runner in selected.items():
        print(f"\n=== fault scenario: {name} ===")
        try:
            result = runner(args.base_url)
        except Exception as exc:  # noqa: BLE001
            result = {"scenario": name, "passed": False, "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(result, indent=2))
        results.append(result)

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    payload = {
        "timestamp": datetime.now(UTC).isoformat(),
        "base_url": args.base_url,
        "results": results,
        "passed": all(item.get("passed") for item in results),
    }
    output = args.output_dir / f"fault_injection_{timestamp}.json"
    write_json(output, payload)
    print(f"\nwrote {output}")
    if not payload["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
