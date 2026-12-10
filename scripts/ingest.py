#!/usr/bin/env python3
"""Trigger ingestion through the gateway and wait for the job to finish."""
from __future__ import annotations

import argparse
import json
import time

from ragops_client import ApiError, request_json, wait_for_health


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8080")
    parser.add_argument("--collection", default=None)
    parser.add_argument("--chunk-size", type=int, default=0, help="tokens per chunk (0 = service default)")
    parser.add_argument("--overlap", type=float, default=-1.0, help="chunk overlap percent (-1 = service default)")
    parser.add_argument("--force", action="store_true", help="re-index documents even if unchanged")
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--wait", action="store_true", default=True)
    args = parser.parse_args()

    print(f"waiting for {args.base_url} to become healthy")
    wait_for_health(args.base_url)
    payload = {
        "force": args.force,
        "chunk_size": args.chunk_size,
        "chunk_overlap_percent": args.overlap,
    }
    if args.collection:
        payload["collection"] = args.collection
    _, job = request_json(args.base_url, "POST", "/v1/ingest", payload, timeout=60)
    job_id = job["job_id"]
    print(f"job {job_id} queued for {len(job.get('documents', []))} document(s)")

    deadline = time.time() + args.timeout
    last = None
    while time.time() < deadline:
        _, status = request_json(args.base_url, "GET", f"/v1/jobs/{job_id}", timeout=30)
        summary = (
            f"{status.get('status'):9s} processed={status.get('processed')}/"
            f"{status.get('total')} chunks={status.get('chunks')} "
            f"failed={status.get('failed')}"
        )
        if summary != last:
            print(summary, flush=True)
            last = summary
        if status.get("status") in {"completed", "failed", "partial"}:
            print(json.dumps(status, indent=2))
            _, documents = request_json(args.base_url, "GET", "/v1/documents", timeout=30)
            print(f"{len(documents)} document(s) registered:")
            for document in documents:
                print(
                    f"  - {document['title']} ({document['chunks']} chunks, "
                    f"{document['pages']} pages, id={document['doc_id']})"
                )
            if status.get("status") == "failed":
                raise SystemExit(1)
            return
        time.sleep(3)
    raise SystemExit(f"job {job_id} did not finish within {args.timeout:.0f}s")


if __name__ == "__main__":
    try:
        main()
    except ApiError as exc:
        raise SystemExit(str(exc)) from exc
