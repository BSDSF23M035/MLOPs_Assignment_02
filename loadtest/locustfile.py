"""Locust workload for the RAG gateway.

Run headless through the Compose profile:

    docker compose --profile loadtest up -d locust

or interactively (UI on http://localhost:8089):

    docker compose run --rm -p 8089:8089 --entrypoint locust locust \
        -f /mnt/locust/locustfile.py --host http://gateway:8000
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

from locust import HttpUser, between, task

QUESTIONS = json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))
USE_CACHE = os.getenv("USE_CACHE", "false").lower() in {"1", "true", "yes"}
TOP_K = int(os.getenv("TOP_K", "5"))


class RAGUser(HttpUser):
    wait_time = between(1, 4)

    def on_start(self) -> None:
        self.client.get("/healthz", name="/healthz")

    @task(18)
    def query(self) -> None:
        question = random.choice(QUESTIONS)
        with self.client.post(
            "/v1/query",
            json={"question": question, "top_k": TOP_K, "use_cache": USE_CACHE},
            name="/v1/query",
            catch_response=True,
            timeout=180,
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}: {response.text[:160]}")
                return
            payload = response.json()
            if not payload.get("answer"):
                response.failure("empty answer")
            elif not payload.get("sources"):
                response.failure("no sources returned")

    @task(1)
    def documents(self) -> None:
        self.client.get("/v1/documents", name="/v1/documents", timeout=30)

    @task(1)
    def health(self) -> None:
        self.client.get("/health", name="/health", timeout=30)

    @task(1)
    def metrics(self) -> None:
        self.client.get("/metrics", name="/metrics", timeout=30)
