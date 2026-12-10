#!/usr/bin/env python3
"""Three-node Qdrant sharding and replication demonstration.

This script is deliberately independent of the main RAG stack. It starts the
standalone cluster in ``infra/qdrant/cluster-demo-compose.yml`` on ports
6343-6345, creates a 2-shard / replication-factor-2 collection, loads real
policy chunks through the running embedding service, and then stops one peer to
show that the surviving replicas still serve reads.

Usage:
    python scripts/qdrant_cluster_demo.py
    python scripts/qdrant_cluster_demo.py --keep   # leave the cluster running
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPOSE_FILE = ROOT / "infra" / "qdrant" / "cluster-demo-compose.yml"
RESULTS = ROOT / "loadtest" / "results"
PORTS = {1: 6343, 2: 6344, 3: 6345}
COLLECTION = "insurance_policies_cluster_demo"
EMBED_URL = "http://localhost:8082/embedding/embed"
QUESTION = "What risks are covered under the motor insurance policy?"


def compose(*args: str) -> subprocess.CompletedProcess:
    command = ["docker", "compose", "-f", str(COMPOSE_FILE), *args]
    print("$", " ".join(command), flush=True)
    return subprocess.run(command, cwd=ROOT, check=False, text=True, capture_output=True)


def _request(method: str, url: str, body: dict | None = None, timeout: float = 60.0) -> tuple[int, str]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def json_request(method: str, url: str, body: dict | None = None, timeout: float = 60.0) -> dict:
    status, text = _request(method, url, body, timeout)
    if status >= 400:
        raise RuntimeError(f"{method} {url} -> {status}: {text[:500]}")
    return json.loads(text)


def wait_ready(port: int, timeout: float = 180.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            status, text = _request("GET", f"http://localhost:{port}/readyz", timeout=3)
        except Exception:  # noqa: BLE001 - container may still be starting
            status, text = 0, ""
        if status == 200 and "ready" in text.lower():
            return
        time.sleep(2)
    raise RuntimeError(f"Qdrant on port {port} did not become ready")


def cluster_payload(port: int) -> dict:
    return json_request("GET", f"http://localhost:{port}/cluster").get("result", {})


def wait_for_cluster(timeout: float = 180.0) -> dict:
    deadline = time.time() + timeout
    last: dict = {}
    while time.time() < deadline:
        try:
            last = cluster_payload(PORTS[1])
            if last.get("status") == "enabled" and len(last.get("peers") or {}) >= 3:
                return last
        except Exception:  # noqa: BLE001 - cluster is forming
            pass
        time.sleep(2)
    raise RuntimeError(f"cluster did not reach 3 peers: {json.dumps(last)[:400]}")


def count_points(port: int) -> int:
    payload = json_request(
        "POST",
        f"http://localhost:{port}/collections/{COLLECTION}/points/count",
        {"exact": True},
    )
    return int(payload["result"]["count"])


def collection_cluster(port: int) -> dict:
    return json_request(
        "GET", f"http://localhost:{port}/collections/{COLLECTION}/cluster"
    ).get("result", {})


def load_chunks(limit: int = 12) -> list[dict]:
    """Collect real policy lines from every document in round-robin order.

    The sidecars contain mostly short OCR lines, so a 160-character cutoff
    yields only a handful of chunks. Sampling 80+ character lines across all
    five documents keeps the demo representative and spreads points over both
    shards.
    """
    candidates: list[list[dict]] = []
    for path in sorted((ROOT / "data" / "text").glob("*.txt")):
        page = 0
        per_file: list[dict] = []
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line.startswith("--- page ") and line.endswith(" ---"):
                try:
                    page = int(line.split()[2])
                except (IndexError, ValueError):
                    page = 0
                continue
            if len(line) < 80:
                continue
            per_file.append(
                {
                    "title": path.stem.replace("-", " "),
                    "doc_id": path.stem,
                    "page": page,
                    "text": line[:900],
                }
            )
        candidates.append(per_file)

    chunks: list[dict] = []
    index = 0
    while len(chunks) < limit and any(index < len(items) for items in candidates):
        for items in candidates:
            if index < len(items) and len(chunks) < limit:
                chunks.append(items[index])
        index += 1
    return chunks


def embed(texts: list[str], text_type: str) -> list[list[float]]:
    payload = json_request(
        "POST", EMBED_URL, {"texts": texts, "text_type": text_type}, timeout=300
    )
    return payload["embeddings"]


def create_collection(port: int, dim: int) -> None:
    json_request(
        "PUT",
        f"http://localhost:{port}/collections/{COLLECTION}",
        {
            "vectors": {"size": dim, "distance": "Cosine"},
            "shard_number": 2,
            "replication_factor": 2,
            "write_consistency_factor": 1,
            "on_disk_payload": True,
        },
    )


def upsert(port: int, points: list[dict]) -> None:
    json_request(
        "PUT",
        f"http://localhost:{port}/collections/{COLLECTION}/points?wait=true",
        {"points": points},
        timeout=120,
    )


def search(port: int, vector: list[float], limit: int = 3) -> dict:
    return json_request(
        "POST",
        f"http://localhost:{port}/collections/{COLLECTION}/points/query",
        {"query": vector, "limit": limit, "with_payload": True},
        timeout=60,
    ).get("result", {})


def retry(function, timeout: float = 45.0, interval: float = 2.0):
    """Retry a call while the cluster elects a new leader or catches up."""
    deadline = time.time() + timeout
    last: Exception | None = None
    while time.time() < deadline:
        try:
            return function()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(interval)
    raise RuntimeError(f"operation did not succeed within {timeout}s: {last}")


def placement() -> dict:
    result = {}
    for node, port in PORTS.items():
        try:
            info = collection_cluster(port)
        except Exception as exc:  # noqa: BLE001
            result[f"node{node}"] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        result[f"node{node}"] = {
            "peer_id": info.get("peer_id"),
            "shard_count": info.get("shard_count"),
            "local_shards": [
                {
                    "shard_id": shard.get("shard_id"),
                    "state": shard.get("state"),
                    "points_count": shard.get("points_count"),
                }
                for shard in info.get("local_shards", [])
            ],
            "remote_shards": len(info.get("remote_shards", [])),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep", action="store_true", help="leave the demo cluster running")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    evidence: dict = {"timestamp": datetime.now(UTC).isoformat(), "ports": PORTS}
    started = time.perf_counter()
    try:
        print("starting standalone three-node Qdrant cluster", flush=True)
        compose("up", "-d")
        for port in PORTS.values():
            wait_ready(port)
        evidence["cluster_before"] = wait_for_cluster()
        evidence["peers"] = len(evidence["cluster_before"].get("peers") or {})

        chunks = load_chunks(limit=12)
        vectors = embed([chunk["text"] for chunk in chunks], "document")
        dim = len(vectors[0])
        create_collection(PORTS[1], dim)
        points = [
            {
                "id": index + 1,
                "vector": vector,
                "payload": {
                    "title": chunk["title"],
                    "doc_id": chunk["doc_id"],
                    "page": chunk["page"],
                    "text": chunk["text"],
                },
            }
            for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
        upsert(PORTS[1], points)
        time.sleep(3)
        evidence["collection"] = {
            "name": COLLECTION,
            "vectors": len(points),
            "dim": dim,
            "shard_number": 2,
            "replication_factor": 2,
        }
        evidence["counts_before"] = {
            f"node{n}": retry(lambda p=p: count_points(p)) for n, p in PORTS.items()
        }
        evidence["placement_before"] = placement()

        query_vector = embed([QUESTION], "query")[0]
        before = retry(lambda: search(PORTS[2], query_vector))
        evidence["query_before"] = {
            "port": PORTS[2],
            "results": [
                {
                    "score": round(hit.get("score", 0.0), 4),
                    "title": hit.get("payload", {}).get("title"),
                    "page": hit.get("payload", {}).get("page"),
                }
                for hit in before.get("points", [])
            ],
        }

        print("stopping peer 2 to test replica failover", flush=True)
        compose("stop", "qdrant-demo-2")
        time.sleep(5)
        evidence["counts_after_peer_stop"] = {
            f"node{n}": retry(lambda p=p: count_points(p))
            for n, p in PORTS.items()
            if n != 2
        }
        after = retry(lambda: search(PORTS[3], query_vector))
        evidence["query_after_peer_stop"] = {
            "port": PORTS[3],
            "results": [
                {
                    "score": round(hit.get("score", 0.0), 4),
                    "title": hit.get("payload", {}).get("title"),
                    "page": hit.get("payload", {}).get("page"),
                }
                for hit in after.get("points", [])
            ],
        }

        print("restarting peer 2", flush=True)
        compose("start", "qdrant-demo-2")
        wait_ready(PORTS[2])
        evidence["cluster_after_restart"] = wait_for_cluster()
        time.sleep(3)
        evidence["counts_after_restart"] = {
            f"node{n}": retry(lambda p=p: count_points(p)) for n, p in PORTS.items()
        }
        evidence["placement_after_restart"] = placement()

        evidence["passed"] = bool(
            evidence["peers"] >= 3
            and all(value >= len(points) for value in evidence["counts_before"].values())
            and evidence["query_before"]["results"]
            and all(
                value >= len(points)
                for value in evidence["counts_after_peer_stop"].values()
            )
            and evidence["query_after_peer_stop"]["results"]
            and all(
                value >= len(points)
                for value in evidence["counts_after_restart"].values()
            )
        )
        evidence["duration_s"] = round(time.perf_counter() - started, 2)
    except Exception as exc:  # noqa: BLE001
        evidence["error"] = f"{type(exc).__name__}: {exc}"
        evidence["passed"] = False
        evidence["duration_s"] = round(time.perf_counter() - started, 2)
    finally:
        if not args.keep:
            print("tearing down the demo cluster", flush=True)
            compose("down", "-v")

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    json_path = RESULTS / f"qdrant_cluster_demo_{timestamp}.json"
    json_path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")

    collection = evidence.get("collection") or {}
    lines = [
        "# Qdrant three-node cluster demo",
        "",
        f"- Timestamp: {evidence['timestamp']}",
        f"- Cluster peers: {evidence.get('peers')}",
        f"- Collection: `{COLLECTION}` ({collection.get('vectors', 'n/a')} vectors, "
        f"{collection.get('dim', 'n/a')} dims, 2 shards, replication factor 2)",
        f"- Points per peer before failover: {evidence.get('counts_before', {})}",
        f"- Points per peer with peer 2 stopped: {evidence.get('counts_after_peer_stop', {})}",
        f"- Points per peer after restart: {evidence.get('counts_after_restart', {})}",
        f"- Query results before failover: {len((evidence.get('query_before') or {}).get('results', []))}",
        f"- Query results with peer 2 stopped: {len((evidence.get('query_after_peer_stop') or {}).get('results', []))}",
        f"- Result: {'PASS' if evidence.get('passed') else 'FAIL'}",
        f"- Duration: {evidence.get('duration_s')} s",
    ]
    if evidence.get("error"):
        lines.append(f"- Error: {evidence['error']}")
    lines += [
        "",
        "Shard placement before failover:",
        "",
        "```json",
        json.dumps(evidence.get("placement_before"), indent=2),
        "```",
        "",
        "Shard placement after restart:",
        "",
        "```json",
        json.dumps(evidence.get("placement_after_restart"), indent=2),
        "```",
    ]
    md_path = RESULTS / f"qdrant_cluster_demo_{timestamp}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(evidence, indent=2))
    print(f"wrote {json_path} and {md_path}")
    if not evidence.get("passed"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
