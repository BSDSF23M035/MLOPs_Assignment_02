#!/usr/bin/env python3
"""End-to-end smoke test for the running RAG stack.

Checks health, index contents, grounded Q&A, the response cache, abstention
metadata and Prometheus metrics. Exits non-zero on a hard failure.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from ragops_client import ApiError, request_json, request_text, wait_for_health, write_json

ROOT = Path(__file__).resolve().parents[1]
CHECKS: list[dict] = []


def check(name: str, condition: bool, detail: object = None) -> None:
    CHECKS.append({"name": name, "ok": bool(condition), "detail": detail})
    mark = "PASS" if condition else "FAIL"
    print(f"[{mark}] {name}" + (f" - {detail}" if detail is not None and not condition else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8080")
    parser.add_argument("--expected-documents", type=int, default=5)
    parser.add_argument("--skip-ingestion-check", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "eval" / "results")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    wait_for_health(args.base_url, timeout=args.timeout)
    check("gateway /health is ok", True)

    _, root = request_json(args.base_url, "GET", "/")
    check("root advertises the API", "RAGOps" in json.dumps(root), root)

    if not args.skip_ingestion_check:
        _, documents = request_json(args.base_url, "GET", "/v1/documents")
        check(
            f"{args.expected_documents} documents are indexed",
            len(documents) == args.expected_documents,
            f"found {len(documents)}",
        )
        total_chunks = sum(int(document.get("chunks", 0)) for document in documents)
        check("index contains chunks", total_chunks > 50, f"{total_chunks} chunks")

    question = "What is the maximum period of cover for domestic air travel insurance?"
    started = time.perf_counter()
    _, answer = request_json(
        args.base_url,
        "POST",
        "/v1/query",
        {"question": question, "top_k": 5, "use_cache": True},
        timeout=180,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    check("query returns an answer", bool(answer.get("answer")), answer.get("answer", "")[:200])
    check("query returns sources", len(answer.get("sources", [])) > 0, len(answer.get("sources", [])))
    check("query returns a request id", bool(answer.get("request_id")))
    check("pipeline timings are present", answer.get("timings", {}).get("total_ms", 0) > 0)
    print(f"  answer in {elapsed_ms:.0f} ms: {answer.get('answer', '')[:160]}...")

    _, cached = request_json(
        args.base_url,
        "POST",
        "/v1/query",
        {"question": question, "top_k": 5, "use_cache": True},
        timeout=180,
    )
    check("second identical query is served from cache", bool(cached.get("cached")), cached.get("cached"))

    _, unanswerable = request_json(
        args.base_url,
        "POST",
        "/v1/query",
        {"question": "What is the premium for a 2019 Toyota Corolla?", "top_k": 5, "use_cache": False},
        timeout=180,
    )
    abstained = bool(unanswerable.get("abstained")) or "cannot answer" in unanswerable.get("answer", "").lower()
    check("unanswerable question abstains", abstained, unanswerable.get("answer", "")[:200])

    metrics = request_text(args.base_url, "GET", "/metrics", timeout=30)
    check(
        "gateway exports RAG metrics",
        "rag_requests_total" in metrics and "rag_request_duration_seconds" in metrics,
    )

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    passed = sum(1 for item in CHECKS if item["ok"])
    summary = {"timestamp": timestamp, "base_url": args.base_url, "passed": passed, "total": len(CHECKS), "checks": CHECKS}
    output = args.output / f"smoke_{timestamp}.json"
    write_json(output, summary)
    print(f"\n{passed}/{len(CHECKS)} checks passed; report at {output}")
    if passed != len(CHECKS):
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except ApiError as exc:
        raise SystemExit(str(exc)) from exc
