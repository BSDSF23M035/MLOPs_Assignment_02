#!/usr/bin/env python3
"""Render comparative load-test charts from ``loadtest_matrix.csv``.

The script is intentionally small and deterministic: it reads the CSV produced
by ``scripts/loadtest_matrix.py`` and writes PNGs next to it. No network or
Docker access is required, so the charts can be regenerated from committed
measurements.

Usage:
    python scripts/plot_loadtest.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be selected first)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "loadtest" / "results"
CSV_PATH = RESULTS / "loadtest_matrix.csv"
USERS = [1, 10, 25, 50, 100]


def load_rows() -> list[dict]:
    with CSV_PATH.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def series(rows: list[dict], replicas: int, field: str, scale: float = 1.0) -> list[float]:
    subset = sorted(
        (row for row in rows if int(row["replicas"]) == replicas),
        key=lambda row: int(row["users"]),
    )
    by_users = {int(row["users"]): float(row[field]) * scale for row in subset}
    return [by_users.get(users, float("nan")) for users in USERS]


def draw(
    rows: list[dict],
    field: str,
    label: str,
    title: str,
    filename: str,
    scale: float = 1.0,
) -> None:
    replicas_values = sorted({int(row["replicas"]) for row in rows})
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    positions = list(range(len(USERS)))
    for replicas in replicas_values:
        values = series(rows, replicas, field, scale)
        ax.plot(positions, values, marker="o", linewidth=2, label=f"{replicas} replica(s)")
    ax.set_xticks(positions)
    ax.set_xticklabels([str(users) for users in USERS])
    ax.set_xlabel("Concurrent users")
    ax.set_ylabel(label)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(title="Embedding replicas")
    fig.tight_layout()
    path = RESULTS / filename
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    rows = load_rows()
    if not rows:
        raise SystemExit(f"{CSV_PATH} is empty")
    draw(
        rows,
        "rps",
        "Throughput (requests/s)",
        "Throughput vs concurrent users",
        "loadtest_matrix_throughput.png",
    )
    draw(
        rows,
        "p95_ms",
        "P95 latency (s)",
        "P95 end-to-end latency vs concurrent users",
        "loadtest_matrix_p95.png",
        scale=0.001,
    )
    draw(
        rows,
        "error_rate",
        "Error rate (%)",
        "Error rate vs concurrent users (503 backpressure included)",
        "loadtest_matrix_errors.png",
        scale=100.0,
    )
    draw(
        rows,
        "cpu_embedding_pct",
        "Embedding CPU (%)",
        "Embedding service CPU vs concurrent users (sum over replicas)",
        "loadtest_matrix_cpu.png",
    )


if __name__ == "__main__":
    main()
