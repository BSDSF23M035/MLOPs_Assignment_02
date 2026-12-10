"""Generation service: grounded answer synthesis with citations and abstention."""
from __future__ import annotations

import asyncio
import re
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException

from services.common.config import (
    SERVICE_VERSION,
    env_float,
    env_int,
    env_opt_str,
    env_str,
)
from services.common.health import health_payload, metrics_response
from services.common.logging import setup_logging
from services.common.metrics import ABSTENTIONS, LLM_COST, STAGE_LATENCY, TOKENS, init_service_info
from services.common.middleware import ObservabilityMiddleware
from services.common.schemas import Citation, GenerateRequest, GenerateResponse

SERVICE = "generation"
logger = setup_logging(SERVICE, env_str("LOG_LEVEL", "INFO"))

LLM_MODE = env_str("LLM_MODE", "mock").lower()
LLM_API_KEY = env_opt_str("LLM_API_KEY")
LLM_BASE_URL = env_str("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
LLM_MODEL = env_str("LLM_MODEL", "llama-3.3-70b-versatile")
LLM_TIMEOUT = env_int("LLM_TIMEOUT_SECONDS", 60)
LLM_MAX_RETRIES = env_int("LLM_MAX_RETRIES", 3)
ABSTAIN_THRESHOLD = env_float("ABSTAIN_THRESHOLD", 0.30)
MOCK_MIN_COVERAGE = env_float("MOCK_MIN_COVERAGE", 0.55)
MAX_CONTEXTS = env_int("MAX_CONTEXTS", 10)
INPUT_COST_PER_1M = env_float("LLM_INPUT_COST_PER_1M", 0.59)
OUTPUT_COST_PER_1M = env_float("LLM_OUTPUT_COST_PER_1M", 0.79)

ABSTAIN_TEXT = "I cannot answer this from the available policy documents."
ABSTAIN_MARKERS = (
    "cannot answer this from the available policy",
    "not contain enough information",
    "not enough information",
    "not available in the provided",
    "insufficient information",
    "does not provide enough information",
)
CITATION_RE = re.compile(r"\[(\d{1,2})\]")

SYSTEM_PROMPT = """You are an insurance policy assistant for UBL Insurers policy wordings.
Rules:
1. Answer using ONLY the supplied context.
2. Cite the context number(s) supporting each claim, for example [1] or [2][3].
3. If the context does not contain enough information, reply exactly:
   "I cannot answer this from the available policy documents."
4. Never use outside knowledge or invent policy terms, limits or claim procedures.
5. Be concise and precise. Mention the policy name and page when useful.
"""

state: dict = {"client": None}


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_service_info(SERVICE, SERVICE_VERSION)
    state["client"] = httpx.AsyncClient(timeout=httpx.Timeout(LLM_TIMEOUT, connect=10.0))
    logger.info(
        "generation service ready",
        extra={"model": LLM_MODEL, "event": f"llm_mode={LLM_MODE}"},
    )
    yield
    await state["client"].aclose()
    state["client"] = None


app = FastAPI(
    title="RAGOps Generation Service",
    version=SERVICE_VERSION,
    description="Grounded LLM generation with citations, retries and abstention.",
    lifespan=lifespan,
)
app.add_middleware(ObservabilityMiddleware, service=SERVICE)


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.get("/health")
async def health():
    configured = LLM_MODE == "mock" or bool(LLM_API_KEY)
    return health_payload(
        SERVICE,
        {
            "mode": LLM_MODE,
            "model": LLM_MODEL,
            "api_key_configured": bool(LLM_API_KEY),
        },
        ok=configured,
    )


@app.get("/metrics")
async def metrics():
    return metrics_response()


def build_context_block(request: GenerateRequest) -> str:
    lines: list[str] = []
    for index, context in enumerate(request.contexts[:MAX_CONTEXTS], start=1):
        label = context.title or "Policy document"
        if context.page is not None:
            label += f", page {context.page}"
        if context.section:
            label += f", section: {context.section}"
        lines.append(f"[{index}] ({label})\n{context.text.strip()}")
    return "\n\n".join(lines)


def extract_citations(answer: str, request: GenerateRequest) -> list[Citation]:
    seen: set[int] = set()
    citations: list[Citation] = []
    for match in CITATION_RE.finditer(answer):
        index = int(match.group(1))
        if index in seen or not 1 <= index <= len(request.contexts):
            continue
        seen.add(index)
        context = request.contexts[index - 1]
        citations.append(
            Citation(
                index=index,
                doc_id=context.doc_id,
                title=context.title,
                page=context.page,
                section=context.section,
                score=context.score,
            )
        )
    return citations


def _abstain(reason: str, model: str, started: float) -> GenerateResponse:
    ABSTENTIONS.labels(reason=reason).inc()
    return GenerateResponse(
        answer=ABSTAIN_TEXT,
        abstained=True,
        citations=[],
        model=model,
        usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        latency_ms=round((time.perf_counter() - started) * 1000, 2),
    )


MOCK_STOPWORDS = {
    "a", "about", "an", "and", "any", "are", "as", "at", "be", "been", "by",
    "can", "could", "did", "do", "does", "for", "from", "has", "have", "how",
    "if", "in", "into", "is", "it", "its", "may", "must", "of", "on", "or",
    "should", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "to", "under", "was", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "within", "would", "you", "your",
}


def _mock_keywords(text: str) -> set[str]:
    """Content-word keys with a crude stem so flood/flooding and insured/insurance match."""
    return {
        word[:5]
        for word in re.findall(r"[a-z0-9]{3,}", text.lower())
        if word not in MOCK_STOPWORDS
    }


def _mock_best_context(request: GenerateRequest) -> tuple[float, int]:
    """Pick the context with the best lexical overlap with the question.

    Mock mode has no LLM judge, so a deterministic overlap check provides a
    reasonable abstention signal for out-of-domain questions. Real LLM mode
    uses the grounded prompt instead.
    """
    question = _mock_keywords(request.question)
    if not question:
        return 1.0, 0
    lowered = request.question.lower()
    best_coverage = 0.0
    best_index = 0
    for position, context in enumerate(request.contexts):
        context_words = _mock_keywords(f"{context.title} {context.section or ''} {context.text}")
        coverage = len(question & context_words) / len(question)
        # Prefer the policy the question names, mirroring the retrieval boost.
        title = context.title.lower()
        for policy in ("motor", "home", "personal accident", "domestic", "international"):
            if policy in lowered and policy in title:
                coverage += 0.25
        if "travel" in lowered and "travel" in title:
            coverage += 0.15
        if coverage > best_coverage:
            best_coverage = coverage
            best_index = position
    return best_coverage, best_index


# Domain-adjacent questions such as "what is my premium?" or "what is the claim
# turnaround time?" share many words with the policies yet the wordings contain
# no answer. With no LLM judge in mock mode, these conservative fact checks look
# for the specific evidence the question asks for. Real Groq mode relies on the
# grounded prompt instead.
_MOCK_FACT_CHECKS = (
    (
        # A premium refund question is answerable from the cancellation clause;
        # only questions asking for a price/quote need a monetary amount.
        re.compile(r"\bpremium\b(?!.*\brefund\b)|\bquote\b", re.IGNORECASE),
        re.compile(
            r"\bpremium\b[^.]{0,120}?(?:rs\.?|pkr|usd|us\$|[$€£])\s?\d",
            re.IGNORECASE,
        ),
    ),
    (
        re.compile(r"\b(?:email|e-mail)\b.*\bfocal person\b|\bfocal person\b.*\b(?:email|e-mail)\b", re.IGNORECASE),
        re.compile(
            r"\bfocal person\b[^.]{0,220}?[\w.+-]+@[\w-]+\.[a-z]{2,}",
            re.IGNORECASE,
        ),
    ),
    (
        re.compile(
            r"\b(?:claim|settlement)\s+(?:turnaround|processing|settlement)\s+time\b"
            r"|\bturnaround time\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:\bwithin\b|\bin\b)\s+\d+\s*(?:working\s*)?(?:days|hours|weeks)"
            r"[^.]{0,100}?(?:claim|settle)",
            re.IGNORECASE,
        ),
    ),
    (
        re.compile(r"\bjewell?ery\b|\bvaluables?\b", re.IGNORECASE),
        re.compile(
            r"(?:jewell?ery|valuables?)[^.]{0,140}?(?:rs\.?|pkr|usd|us\$|[$€£])\s?\d"
            r"|(?:rs\.?|pkr|usd|us\$|[$€£])\s?\d[^.]{0,140}?(?:jewell?ery|valuables?)",
            re.IGNORECASE,
        ),
    ),
)


def _mock_missing_specific_fact(question: str, contexts: list) -> bool:
    text = "\n".join(f"{context.title} {context.section or ''} {context.text}" for context in contexts)
    for question_pattern, evidence_pattern in _MOCK_FACT_CHECKS:
        if question_pattern.search(question) and not evidence_pattern.search(text):
            return True
    return False


def _mock_answer(context, index: int) -> str:
    text = " ".join(context.text.split())
    sentences = re.split(r"(?<=[.!?])\s+", text)[:3]
    excerpt = " ".join(sentences).strip()
    label = context.title + (f", page {context.page}" if context.page else "")
    return (
        f"[MOCK LLM] According to [{label}], {excerpt[:700]} [{index + 1}]\n\n"
        "This response was produced by the deterministic mock generator; "
        "set LLM_MODE=groq and configure an API key for real synthesis."
    )


async def call_llm(messages: list[dict], model: str) -> dict:
    if LLM_MODE == "mock":
        return {}
    if not LLM_API_KEY:
        raise HTTPException(status_code=503, detail="LLM API key is not configured")

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 600,
    }
    headers = {"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"}
    client: httpx.AsyncClient = state["client"]
    last_error: Exception | None = None

    for attempt in range(LLM_MAX_RETRIES + 1):
        try:
            response = await client.post(
                f"{LLM_BASE_URL}/chat/completions", json=payload, headers=headers
            )
            if response.status_code in {429, 500, 502, 503, 504} and attempt < LLM_MAX_RETRIES:
                wait = min(2.0 * (2**attempt), 20.0)
                logger.warning(
                    "LLM retryable response",
                    extra={
                        "event": "llm_retry",
                        "attempt": attempt + 1,
                        "status_code": response.status_code,
                        "stage": "generation",
                    },
                )
                await asyncio.sleep(wait)
                continue
            if response.status_code == 401:
                raise HTTPException(status_code=503, detail="LLM authentication failed")
            response.raise_for_status()
            return response.json()
        except HTTPException:
            raise
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_error = exc
            if attempt < LLM_MAX_RETRIES:
                await asyncio.sleep(min(2.0 * (2**attempt), 20.0))
                continue
            raise HTTPException(status_code=503, detail=f"LLM request failed: {type(exc).__name__}") from exc
        except httpx.HTTPStatusError as exc:
            last_error = exc
            logger.error(
                "LLM HTTP error",
                extra={
                    "event": "llm_error",
                    "status_code": exc.response.status_code,
                    "stage": "generation",
                },
            )
            raise HTTPException(status_code=503, detail="LLM provider error") from exc

    raise HTTPException(status_code=503, detail=f"LLM unavailable: {last_error}")


@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest):
    started = time.perf_counter()
    model = request.model or LLM_MODEL

    if not request.contexts:
        return _abstain("no_context", model, started)

    best_score = max((context.score for context in request.contexts), default=0.0)
    if best_score < ABSTAIN_THRESHOLD:
        return _abstain("low_relevance", model, started)

    context_block = build_context_block(request)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context:\n{context_block}\n\nQuestion: {request.question}\n\nAnswer:",
        },
    ]

    if LLM_MODE == "mock":
        coverage, position = _mock_best_context(request)
        if coverage < MOCK_MIN_COVERAGE:
            return _abstain("mock_low_overlap", model, started)
        if _mock_missing_specific_fact(request.question, request.contexts):
            return _abstain("mock_missing_specific_fact", model, started)
        answer = _mock_answer(request.contexts[position], position)
        usage = {
            "input_tokens": max(1, len(context_block) // 4),
            "output_tokens": max(1, len(answer) // 4),
            "total_tokens": max(2, (len(context_block) + len(answer)) // 4),
        }
        latency_ms = (time.perf_counter() - started) * 1000
        STAGE_LATENCY.labels(stage="generation").observe(latency_ms / 1000)
        citations = extract_citations(answer, request)
        return GenerateResponse(
            answer=answer,
            abstained=False,
            citations=citations,
            model="mock-extractive",
            usage=usage,
            latency_ms=round(latency_ms, 2),
            prompt_tokens=usage["input_tokens"],
            completion_tokens=usage["output_tokens"],
        )

    response = await call_llm(messages, model)
    try:
        answer = response["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError) as exc:
        logger.error("malformed LLM response", extra={"error_type": type(exc).__name__})
        raise HTTPException(status_code=502, detail="malformed LLM response") from exc

    usage_raw = response.get("usage", {}) or {}
    prompt_tokens = int(usage_raw.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage_raw.get("completion_tokens", 0) or 0)
    total_tokens = int(usage_raw.get("total_tokens", prompt_tokens + completion_tokens) or 0)
    cost = (prompt_tokens / 1_000_000) * INPUT_COST_PER_1M + (
        completion_tokens / 1_000_000
    ) * OUTPUT_COST_PER_1M

    TOKENS.labels(service=SERVICE, direction="input").inc(prompt_tokens)
    TOKENS.labels(service=SERVICE, direction="output").inc(completion_tokens)
    if cost:
        LLM_COST.labels(model=model).inc(cost)

    lowered = answer.lower()
    abstained = any(marker in lowered for marker in ABSTAIN_MARKERS)
    citations = [] if abstained else extract_citations(answer, request)
    if abstained:
        ABSTENTIONS.labels(reason="llm_abstained").inc()

    latency_ms = (time.perf_counter() - started) * 1000
    STAGE_LATENCY.labels(stage="generation").observe(latency_ms / 1000)
    logger.info(
        "generation completed",
        extra={
            "stage": "generation",
            "latency_ms": round(latency_ms, 2),
            "tokens_input": prompt_tokens,
            "tokens_output": completion_tokens,
            "cost_usd": round(cost, 8),
            "model": model,
            "cached": False,
            "retrieved_doc_ids": sorted({context.doc_id for context in request.contexts}),
        },
    )
    return GenerateResponse(
        answer=answer,
        abstained=abstained,
        citations=citations,
        model=model,
        usage={
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "total_tokens": total_tokens,
        },
        latency_ms=round(latency_ms, 2),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
