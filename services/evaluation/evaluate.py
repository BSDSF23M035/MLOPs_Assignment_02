"""Automated RAG evaluation.

Two engines are supported:
  * ``ragas`` - the reference implementation required by the assignment
  * ``local`` - a deterministic embedding-based fallback for offline checks

The evaluation dataset contains answerable, unanswerable and irrelevant
questions. Ragas quality metrics are computed on answerable questions;
abstention accuracy is reported separately for all categories.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

GATEWAY_URL = os.getenv("GATEWAY_URL", "http://gateway:8000").rstrip("/")
EMBEDDING_URL = os.getenv("EMBEDDING_URL", "http://lb:8081/embedding").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
DATASET_PATH = Path(os.getenv("EVAL_DATASET", "/app/eval/eval_dataset.json"))
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "/app/eval/results"))

ABSTAIN_MARKERS = (
    "cannot answer",
    "not contain enough information",
    "insufficient information",
    "not available in the provided",
)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(math.ceil(pct / 100.0 * len(ordered))) - 1))
    return ordered[index]


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def content_words(text: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[a-z0-9]+", text.lower())
        if len(word) > 2 and word not in {"the", "and", "for", "with", "that", "this", "from", "are", "was", "were"}
    }


def token_f1(prediction: str, reference: str) -> float:
    predicted = content_words(prediction)
    expected = content_words(reference)
    if not predicted or not expected:
        return 0.0
    overlap = len(predicted & expected)
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall)


class EmbeddingClient:
    def __init__(self, base_url: str = EMBEDDING_URL, timeout: float = 180.0) -> None:
        self.base_url = base_url
        self.client = httpx.Client(timeout=timeout)

    def embed(self, texts: list[str], text_type: str = "document") -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 64):
            batch = texts[start : start + 64]
            response = self.client.post(
                f"{self.base_url}/embed",
                json={"texts": batch, "text_type": text_type},
            )
            response.raise_for_status()
            vectors.extend(response.json()["embeddings"])
        return vectors

    def close(self) -> None:
        self.client.close()


class RemoteEmbeddings:
    """LangChain-compatible embeddings backed by our embedding service."""

    def __init__(self, base_url: str = EMBEDDING_URL) -> None:
        self.remote = EmbeddingClient(base_url)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.remote.embed(list(texts), "document")

    def embed_query(self, text: str) -> list[float]:
        return self.remote.embed([text], "query")[0]


def call_gateway(question: str, top_k: int, collection: str | None = None, timeout: float = 180.0) -> dict:
    payload: dict = {"question": question, "top_k": top_k, "use_cache": False}
    if collection:
        payload["collection"] = collection
    with httpx.Client(timeout=timeout) as client:
        response = client.post(f"{GATEWAY_URL}/v1/query", json=payload)
        response.raise_for_status()
        return response.json()


def is_abstained(response: dict) -> bool:
    if response.get("abstained"):
        return True
    answer = (response.get("answer") or "").lower()
    return any(marker in answer for marker in ABSTAIN_MARKERS)


def source_hit(response: dict, question: dict) -> bool:
    expected_docs = set(question.get("source_documents") or [])
    expected_pages = set(question.get("source_pages") or [])
    if not expected_docs:
        return False
    for source in response.get("sources", []):
        if source.get("title") and expected_docs:
            # Titles in responses are friendly names; the document id is a hash.
            # Match on page when available and accept the document family by title.
            title = source.get("title", "").lower()
            family = next(iter(expected_docs), "").lower().replace("-", " ").replace(".pdf", "")
            family_words = [word for word in family.split() if len(word) > 3]
            title_match = any(word in title for word in family_words) if family_words else True
            if title_match and (not expected_pages or source.get("page") in expected_pages):
                return True
    return False


def local_metrics(question: dict, response: dict, embedder: EmbeddingClient) -> dict[str, float]:
    answer = response.get("answer", "") or ""
    reference = question.get("reference_answer", "") or ""
    contexts = [source.get("text", "") for source in response.get("sources", []) if source.get("text")]
    if not contexts:
        # Gateway does not return context text; fall back to source titles.
        contexts = [f"{source.get('title', '')} page {source.get('page', '')}" for source in response.get("sources", [])]

    answer_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if len(s.strip()) > 15][:6]
    texts_to_embed = [answer, reference, question["question"]] + answer_sentences + contexts
    vectors = embedder.embed(texts_to_embed, "document")
    answer_vec = vectors[0]
    reference_vec = vectors[1]
    question_vec = vectors[2]
    sentence_vectors = vectors[3 : 3 + len(answer_sentences)]
    context_vectors = vectors[3 + len(answer_sentences) :]

    faithfulness = 0.0
    if sentence_vectors and context_vectors:
        faithfulness = statistics.mean(
            max(cosine(sentence, context) for context in context_vectors) for sentence in sentence_vectors
        )
        faithfulness = max(0.0, min(1.0, faithfulness))

    relevancy = max(0.0, min(1.0, cosine(question_vec, answer_vec)))
    correctness = 0.5 * max(0.0, min(1.0, cosine(answer_vec, reference_vec))) + 0.5 * token_f1(answer, reference)

    hit = source_hit(response, question)
    relevant = 0
    for source, vector in zip(response.get("sources", []), context_vectors, strict=False):
        if hit and source.get("page") in set(question.get("source_pages") or []):
            relevant += 1
        elif reference_vec and cosine(vector, reference_vec) >= 0.55:
            relevant += 1
    precision = relevant / max(1, len(context_vectors)) if context_vectors else 0.0

    recall = 1.0 if hit else 0.0
    if not hit and context_vectors and reference_vec:
        recall = max(0.0, min(1.0, max(cosine(reference_vec, vector) for vector in context_vectors)))

    return {
        "faithfulness": round(faithfulness, 4),
        "answer_relevancy": round(relevancy, 4),
        "context_precision": round(precision, 4),
        "context_recall": round(recall, 4),
        "answer_correctness": round(correctness, 4),
    }


def run_ragas(questions: list[dict], responses: dict[str, dict], top_k: int) -> tuple[dict[str, float], dict[str, dict], str]:
    """Run Ragas and return (summary, per_sample, engine_name)."""
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
    from langchain_openai import ChatOpenAI
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        AnswerCorrectness,
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    samples = []
    sample_ids = []
    for question in questions:
        if not question.get("answerable", True):
            continue
        response = responses.get(question["id"])
        if not response or response.get("error"):
            continue
        sources = response.get("sources", [])
        contexts = [
            f"{source.get('title', '')} page {source.get('page', '')}: {source.get('text', '')}"
            for source in sources
            if source.get("text")
        ] or ["no context retrieved"]
        samples.append(
            SingleTurnSample(
                user_input=question["question"],
                retrieved_contexts=contexts or ["no context retrieved"],
                response=response.get("answer", ""),
                reference=question.get("reference_answer", ""),
            )
        )
        sample_ids.append(question["id"])

    if not samples:
        return {}, {}, "ragas-skipped"

    llm = ChatOpenAI(
        model=LLM_MODEL,
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        temperature=0,
        timeout=90,
        max_retries=2,
    )
    embeddings = RemoteEmbeddings()
    dataset = EvaluationDataset(samples=samples)
    metrics = [
        Faithfulness(),
        AnswerRelevancy(),
        ContextPrecision(),
        ContextRecall(),
        AnswerCorrectness(),
    ]
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=LangchainLLMWrapper(llm),
        embeddings=LangchainEmbeddingsWrapper(embeddings),
        raise_exceptions=False,
        show_progress=True,
    )
    dataframe = result.to_pandas()
    metric_columns = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]
    summary = {}
    for column in metric_columns:
        if column in dataframe.columns:
            value = dataframe[column].dropna()
            summary[column] = round(float(value.mean()), 4) if len(value) else 0.0
    per_sample = {}
    for index, row in dataframe.iterrows():
        question_id = sample_ids[index] if index < len(sample_ids) else str(index)
        per_sample[question_id] = {
            column: (round(float(row[column]), 4) if column in row and not math.isnan(float(row[column])) else None)
            for column in metric_columns
            if column in row
        }
    return summary, per_sample, "ragas"


def summarize(
    questions: list[dict],
    responses: dict[str, dict],
    latencies: list[float],
    metrics: dict[str, dict],
    engine: str,
) -> dict:
    answerable = [q for q in questions if q.get("answerable", True)]
    unanswerable = [q for q in questions if not q.get("answerable", True)]
    abstention_correct = 0
    for question in questions:
        response = responses.get(question["id"], {})
        abstained = bool(response.get("abstained")) if response else False
        if question.get("answerable", True):
            abstention_correct += int(not abstained and not response.get("error"))
        else:
            abstention_correct += int(abstained or is_abstained(response))

    per_category: dict[str, dict] = {}
    for question in questions:
        category = question["category"]
        bucket = per_category.setdefault(category, {"count": 0, "abstention_correct": 0, "latencies": []})
        bucket["count"] += 1
        response = responses.get(question["id"], {})
        abstained = bool(response.get("abstained")) if response else False
        if question.get("answerable", True):
            bucket["abstention_correct"] += int(not abstained and not response.get("error"))
        else:
            bucket["abstention_correct"] += int(abstained or is_abstained(response))
        if response and not response.get("error"):
            bucket["latencies"].append(response.get("timings", {}).get("total_ms", 0) / 1000.0)

    category_summary = {
        category: {
            "count": bucket["count"],
            "abstention_accuracy": round(bucket["abstention_correct"] / bucket["count"], 4),
            "avg_latency_s": round(statistics.mean(bucket["latencies"]), 3) if bucket["latencies"] else 0.0,
        }
        for category, bucket in per_category.items()
    }

    metric_names = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]
    metric_summary = {}
    for name in metric_names:
        values = [metrics[qid].get(name) for qid in metrics if metrics[qid].get(name) is not None]
        metric_summary[name] = round(statistics.mean(values), 4) if values else 0.0

    return {
        "engine": engine,
        "questions": len(questions),
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),
        "abstention_accuracy": round(abstention_correct / max(1, len(questions)), 4),
        "latency": {
            "mean_s": round(statistics.mean(latencies), 3) if latencies else 0.0,
            "p50_s": round(percentile(latencies, 50), 3),
            "p95_s": round(percentile(latencies, 95), 3),
            "p99_s": round(percentile(latencies, 99), 3),
        },
        "metrics": metric_summary,
        "per_category": category_summary,
        "errors": sum(1 for response in responses.values() if response.get("error")),
    }


def write_report(summary: dict, results: list[dict], timestamp: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / f"eval_{timestamp}.json"
    md_path = RESULTS_DIR / f"eval_{timestamp}.md"
    json_path.write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")

    metrics = summary.get("metrics", {})
    latency = summary.get("latency", {})
    lines = [
        "# RAG Evaluation Report",
        "",
        f"- Timestamp: {timestamp}",
        f"- Engine: {summary.get('engine')}",
        f"- Questions: {summary.get('questions')} ({summary.get('answerable_questions')} answerable)",
        f"- Abstention accuracy: {summary.get('abstention_accuracy')}",
        f"- Errors: {summary.get('errors')}",
        "",
        "## Quality metrics (answerable questions)",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for name, value in metrics.items():
        lines.append(f"| {name.replace('_', ' ').title()} | {value:.4f} |")
    lines += [
        "",
        "## Latency",
        "",
        "| Mean | P50 | P95 | P99 |",
        "|---:|---:|---:|---:|",
        f"| {latency.get('mean_s')}s | {latency.get('p50_s')}s | {latency.get('p95_s')}s | {latency.get('p99_s')}s |",
        "",
        "## Per category",
        "",
        "| Category | Questions | Abstention accuracy | Avg latency |",
        "|---|---:|---:|---:|",
    ]
    for category, values in summary.get("per_category", {}).items():
        lines.append(
            f"| {category} | {values['count']} | {values['abstention_accuracy']} | {values['avg_latency_s']}s |"
        )
    lines += [
        "",
        "## Notes",
        "",
        "- Ragas metrics are computed only on answerable questions; abstention accuracy is reported separately.",
        "- Latency is the gateway end-to-end time (`timings.total_ms`).",
        "- Cache is disabled during evaluation so latency reflects the full pipeline.",
    ]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the insurance RAG system")
    parser.add_argument("--limit", type=int, default=0, help="limit number of questions (0 = all)")
    parser.add_argument("--categories", nargs="*", default=None, help="filter categories")
    parser.add_argument("--engine", choices=["auto", "ragas", "local"], default="auto")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--collection", default=None, help="Qdrant collection to evaluate (default: service setting)")
    parser.add_argument("--sleep", type=float, default=0.5, help="pause between questions (rate limits)")
    parser.add_argument("--output-prefix", default="")
    args = parser.parse_args()

    payload = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    questions = payload["questions"]
    if args.categories:
        questions = [q for q in questions if q["category"] in set(args.categories)]
    if args.limit:
        questions = questions[: args.limit]

    print(f"Evaluating {len(questions)} questions against {GATEWAY_URL}")
    responses: dict[str, dict] = {}
    latencies: list[float] = []
    results: list[dict] = []

    for index, question in enumerate(questions, start=1):
        try:
            response = call_gateway(question["question"], args.top_k, args.collection)
            response["error"] = None
            latencies.append(response.get("timings", {}).get("total_ms", 0.0) / 1000.0)
        except Exception as exc:  # noqa: BLE001
            response = {
                "error": f"{type(exc).__name__}: {exc}",
                "answer": "",
                "abstained": False,
                "sources": [],
                "timings": {},
            }
            print(f"[{index}/{len(questions)}] {question['id']} ERROR {response['error']}")
        responses[question["id"]] = response
        results.append(
            {
                "id": question["id"],
                "category": question["category"],
                "question": question["question"],
                "reference_answer": question.get("reference_answer"),
                "answerable": question.get("answerable", True),
                "response": response,
                "abstained": bool(response.get("abstained")),
            }
        )
        if not response.get("error"):
            print(
                f"[{index}/{len(questions)}] {question['id']} "
                f"{'ABSTAIN' if response.get('abstained') else 'ANSWER'} "
                f"{response.get('timings', {}).get('total_ms', 0):.0f}ms"
            )
        if args.sleep:
            time.sleep(args.sleep)

    metrics: dict[str, dict] = {}
    engine_used = "local"
    if args.engine in {"auto", "ragas"}:
        if not LLM_API_KEY and args.engine == "ragas":
            raise SystemExit("Ragas requires LLM_API_KEY")
        try:
            ragas_summary, ragas_samples, engine_used = run_ragas(questions, responses, args.top_k)
            if ragas_summary:
                metrics = {
                    qid: values for qid, values in ragas_samples.items()
                }
                # Fill missing values with local metrics so every sample is reported.
                embedder = EmbeddingClient()
                try:
                    for question in questions:
                        if question["id"] not in metrics and question.get("answerable", True):
                            if question["id"] in responses and not responses[question["id"]].get("error"):
                                metrics[question["id"]] = local_metrics(
                                    question, responses[question["id"]], embedder
                                )
                finally:
                    embedder.close()
            else:
                engine_used = "local"
        except Exception as exc:  # noqa: BLE001
            print(f"Ragas evaluation failed ({type(exc).__name__}: {exc}); falling back to local metrics")
            engine_used = "local"

    if engine_used == "local" or not metrics:
        engine_used = "local"
        embedder = EmbeddingClient()
        try:
            for question in questions:
                response = responses.get(question["id"], {})
                if question.get("answerable", True) and response and not response.get("error"):
                    metrics[question["id"]] = local_metrics(question, response, embedder)
        finally:
            embedder.close()

    summary = summarize(questions, responses, latencies, metrics, engine_used)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    if args.output_prefix:
        timestamp = f"{args.output_prefix}_{timestamp}"
    report_path = write_report(summary, results, timestamp)
    print(json.dumps(summary, indent=2))
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    main()
