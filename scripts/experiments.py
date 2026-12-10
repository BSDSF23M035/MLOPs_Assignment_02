#!/usr/bin/env python3
"""Run the RAG parameter experiments required by the assignment.

Each configuration is ingested into its own Qdrant collection (except top-k
variants, which reuse the 512/10 collection) and evaluated with the
deterministic local evaluator. Results are written to ``eval/results`` and
aggregated into ``eval/results/experiments.csv`` / ``experiments.md``.

Usage:
    .venv\\Scripts\\python scripts/experiments.py
    .venv\\Scripts\\python scripts/experiments.py --configs chunk256 chunk512 chunk1024
    .venv\\Scripts\\python scripts/experiments.py --reingest
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"
PYTHON = sys.executable

CONFIGS = [
    {"name": "chunk256", "collection": "exp_chunk256_ov10", "chunk_size": 256, "overlap": 10, "top_k": 5},
    {"name": "chunk512", "collection": "exp_chunk512_ov10", "chunk_size": 512, "overlap": 10, "top_k": 5},
    {"name": "chunk1024", "collection": "exp_chunk1024_ov10", "chunk_size": 1024, "overlap": 10, "top_k": 5},
    {"name": "overlap0", "collection": "exp_chunk512_ov0", "chunk_size": 512, "overlap": 0, "top_k": 5},
    {"name": "overlap20", "collection": "exp_chunk512_ov20", "chunk_size": 512, "overlap": 20, "top_k": 5},
    {"name": "topk3", "collection": "exp_chunk512_ov10", "chunk_size": 512, "overlap": 10, "top_k": 3},
    {"name": "topk10", "collection": "exp_chunk512_ov10", "chunk_size": 512, "overlap": 10, "top_k": 10},
]


def collection_count(collection: str) -> int:
    try:
        with urllib.request.urlopen(f"http://localhost:6333/collections/{collection}", timeout=5) as response:
            payload = json.load(response)
        return int(payload["result"]["points_count"])
    except Exception:  # noqa: BLE001
        return 0


def run(command: list[str], env: dict | None = None) -> None:
    print("$", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True, env=env)


def ingest(config: dict, reingest: bool) -> int:
    collection = config["collection"]
    count = collection_count(collection)
    if count and not reingest:
        print(f"{collection}: already has {count} points, skipping ingestion")
        return count
    run(
        [
            PYTHON,
            "scripts/ingest.py",
            "--collection",
            collection,
            "--chunk-size",
            str(config["chunk_size"]),
            "--overlap",
            str(config["overlap"]),
            "--force",
            "--timeout",
            "1800",
        ]
    )
    return collection_count(collection)


def newest_summary(name: str) -> dict:
    pattern = f"eval_exp-{name}_*.json"
    files = sorted(RESULTS.glob(pattern), key=lambda path: path.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"no evaluation result matching {pattern}")
    payload = json.loads(files[-1].read_text(encoding="utf-8"))
    return payload["summary"]


def evaluate(config: dict) -> dict:
    env = os.environ.copy()
    env.update(
        {
            "GATEWAY_URL": "http://localhost:8080",
            "EMBEDDING_URL": "http://localhost:8082/embedding",
            "EVAL_DATASET": str(ROOT / "eval" / "eval_dataset.json"),
            "RESULTS_DIR": str(RESULTS),
        }
    )
    run(
        [
            PYTHON,
            "services/evaluation/evaluate.py",
            "--engine",
            "local",
            "--collection",
            config["collection"],
            "--top-k",
            str(config["top_k"]),
            "--sleep",
            "0",
            "--output-prefix",
            f"exp-{config['name']}",
        ],
        env=env,
    )
    return newest_summary(config["name"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="*", default=None, help="subset of config names")
    parser.add_argument("--reingest", action="store_true", help="re-ingest even if the collection exists")
    args = parser.parse_args()

    configs = CONFIGS
    if args.configs:
        wanted = set(args.configs)
        configs = [config for config in CONFIGS if config["name"] in wanted]
        missing = wanted - {config["name"] for config in configs}
        if missing:
            raise SystemExit(f"unknown configs: {sorted(missing)}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    ingests: dict[str, int] = {}
    rows = []
    for config in configs:
        collection = config["collection"]
        if collection not in ingests:
            ingests[collection] = ingest(config, args.reingest)
        summary = evaluate(config)
        metrics = summary.get("metrics", {})
        latency = summary.get("latency", {})
        rows.append(
            {
                **config,
                "chunks": ingests[collection],
                "faithfulness": metrics.get("faithfulness", 0.0),
                "answer_relevancy": metrics.get("answer_relevancy", 0.0),
                "context_precision": metrics.get("context_precision", 0.0),
                "context_recall": metrics.get("context_recall", 0.0),
                "answer_correctness": metrics.get("answer_correctness", 0.0),
                "abstention_accuracy": summary.get("abstention_accuracy", 0.0),
                "latency_mean_s": latency.get("mean_s", 0.0),
                "latency_p95_s": latency.get("p95_s", 0.0),
                "errors": summary.get("errors", 0),
            }
        )
        print(json.dumps(rows[-1], indent=2), flush=True)

    csv_path = RESULTS / "experiments.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Parameter Experiments",
        "",
        "Engine: local deterministic evaluator (mock LLM). Latency is the full",
        "gateway pipeline; with mock generation it reflects embedding + retrieval.",
        "",
        "| Config | Chunk | Overlap | Top-k | Chunks | Faithfulness | Relevancy | Precision | Recall | Correctness | Abstain | p95 (s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| {name} | {chunk_size} | {overlap}% | {top_k} | {chunks} | {faithfulness:.4f} | "
            "{answer_relevancy:.4f} | {context_precision:.4f} | {context_recall:.4f} | "
            "{answer_correctness:.4f} | {abstention_accuracy:.3f} | {latency_p95_s:.3f} |".format(**row)
        )
    lines += [
        "",
        "Generated by `scripts/experiments.py`; raw runs are `eval/results/eval_exp-*.json`.",
    ]
    (RESULTS / "experiments.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {csv_path} and {RESULTS / 'experiments.md'}")


if __name__ == "__main__":
    main()
