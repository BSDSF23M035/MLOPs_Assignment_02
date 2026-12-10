"""Per-container CPU/memory exporter backed by the Docker Engine API.

cAdvisor needs access to the host cgroup hierarchy. On Docker Desktop that
hierarchy is not exposed to containers, so cAdvisor only reports the root
cgroup. This exporter reads the same numbers from the Docker daemon and exposes
them as Prometheus gauges:

    rag_container_cpu_percent{container,service}
    rag_container_memory_bytes{container,service}
    rag_container_memory_limit_bytes{container,service}

The Docker socket is mounted read-only. Only containers with the
``com.docker.compose.project=ragops`` label are exported.
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import time

from prometheus_client import Gauge, start_http_server

SOCKET_PATH = os.getenv("DOCKER_SOCKET", "/var/run/docker.sock")
PROJECT = os.getenv("COMPOSE_PROJECT", "ragops")
INTERVAL = float(os.getenv("POLL_INTERVAL_SECONDS", "5"))
PORT = int(os.getenv("EXPORTER_PORT", "9101"))

CPU = Gauge("rag_container_cpu_percent", "Container CPU usage in percent", ["container", "service"])
MEMORY = Gauge("rag_container_memory_bytes", "Container memory working set in bytes", ["container", "service"])
LIMIT = Gauge(
    "rag_container_memory_limit_bytes", "Container memory limit in bytes", ["container", "service"]
)
EXPORTED: set[tuple[str, str]] = set()


class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path: str, timeout: float = 5.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self.socket_path = socket_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self.socket_path)
        self.sock = sock


def docker_get(path: str) -> dict | list:
    connection = UnixHTTPConnection(SOCKET_PATH)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        body = response.read()
        if response.status >= 400:
            raise RuntimeError(f"Docker API {path} returned {response.status}: {body[:200]!r}")
        return json.loads(body)
    finally:
        connection.close()


def cpu_percent(stats: dict) -> float:
    cpu = stats.get("cpu_stats") or {}
    previous = stats.get("precpu_stats") or {}
    total = (cpu.get("cpu_usage") or {}).get("total_usage")
    previous_total = (previous.get("cpu_usage") or {}).get("total_usage")
    system = cpu.get("system_cpu_usage")
    previous_system = previous.get("system_cpu_usage")
    if not all(isinstance(value, int | float) for value in (total, previous_total, system, previous_system)):
        return 0.0
    cpu_delta = total - previous_total
    system_delta = system - previous_system
    if cpu_delta <= 0 or system_delta <= 0:
        return 0.0
    online = cpu.get("online_cpus") or len((cpu.get("cpu_usage") or {}).get("percpu_usage") or [1])
    return max(0.0, cpu_delta / system_delta * online * 100.0)


def memory_bytes(stats: dict) -> tuple[int, int]:
    memory = stats.get("memory_stats") or {}
    usage = int(memory.get("usage") or 0)
    cache = int((memory.get("stats") or {}).get("cache") or 0)
    working_set = max(0, usage - cache)
    limit = int(memory.get("limit") or 0)
    return working_set, limit


def collect() -> None:
    global EXPORTED
    containers = docker_get("/containers/json")
    current: set[tuple[str, str]] = set()
    for container in containers:
        labels = container.get("Labels") or {}
        if labels.get("com.docker.compose.project") != PROJECT:
            continue
        service = labels.get("com.docker.compose.service") or "unknown"
        name = (container.get("Names") or [container.get("Id", "")[:12]])[0].lstrip("/")
        stats = docker_get(f"/containers/{container['Id']}/stats?stream=false")
        CPU.labels(name, service).set(cpu_percent(stats))
        working_set, limit = memory_bytes(stats)
        MEMORY.labels(name, service).set(working_set)
        LIMIT.labels(name, service).set(limit)
        current.add((name, service))

    # Drop series for scaled-down replicas so panels do not keep stale lines.
    for name, service in EXPORTED - current:
        CPU.remove(name, service)
        MEMORY.remove(name, service)
        LIMIT.remove(name, service)
    EXPORTED = current


def main() -> None:
    start_http_server(PORT)
    print(json.dumps({"level": "INFO", "message": "docker stats exporter started", "port": PORT}), flush=True)
    while True:
        try:
            collect()
        except Exception as exc:  # noqa: BLE001 - keep exporter alive
            print(
                json.dumps({"level": "ERROR", "message": "stats collection failed", "error": str(exc)}),
                flush=True,
            )
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
