"""Text cleaning, page parsing and token-aware chunking utilities."""
from __future__ import annotations

import hashlib
import re
import unicodedata
import uuid
from collections.abc import Iterable
from pathlib import Path

import tiktoken

_POINT_NAMESPACE = uuid.UUID("6f6d2f43-6f6e-4d8b-9d6d-9e2f7f1c2a10")
_PAGE_RE = re.compile(r"^\s*---\s*page\s+(\d+)(?:\s*\([^)]*\))?\s*---\s*$", re.IGNORECASE)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_WS_RE = re.compile(r"[ \t\u00a0\u2000-\u200a\u202f\u205f\u3000]+")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_encoder = None


def encoder():
    global _encoder
    if _encoder is None:
        _encoder = tiktoken.get_encoding("cl100k_base")
    return _encoder


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(encoder().encode(text, disallowed_special=()))


def clean_text(text: str) -> str:
    """Normalize OCR/PDF text without changing its meaning."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "")
    text = _CONTROL_RE.sub(" ", text)
    # Join hyphenated words broken across lines.
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS_RE.sub(" ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentence-like units.

    Policy wordings contain bullet lists without final punctuation, so line
    breaks are treated as unit boundaries as well.
    """
    units: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        for part in _SENTENCE_RE.split(line):
            part = part.strip(" \t-–—•")
            if len(part) >= 2:
                units.append(part)
    return units


def _split_long_unit(unit: str, chunk_size: int) -> list[str]:
    words = unit.split()
    windows: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for word in words:
        word_tokens = count_tokens(word + " ")
        if current and current_tokens + word_tokens > chunk_size:
            windows.append(" ".join(current))
            current = []
            current_tokens = 0
        current.append(word)
        current_tokens += word_tokens
    if current:
        windows.append(" ".join(current))
    return windows or [unit]


def chunk_text(
    text: str,
    chunk_size: int = 512,
    overlap: int | None = None,
    overlap_percent: float | None = None,
) -> list[dict]:
    """Split text into token-bounded, sentence-aligned chunks with overlap."""
    if chunk_size <= 0:
        chunk_size = 512
    if overlap is None:
        pct = 10.0 if overlap_percent is None else max(0.0, overlap_percent)
        overlap = int(round(chunk_size * pct / 100.0))
    overlap = max(0, min(overlap, chunk_size // 2))

    text = clean_text(text)
    if not text:
        return []

    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        units.extend(split_sentences(paragraph))

    expanded: list[str] = []
    for unit in units:
        if count_tokens(unit) > chunk_size:
            expanded.extend(_split_long_unit(unit, chunk_size))
        else:
            expanded.append(unit)

    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for unit in expanded:
        unit_tokens = count_tokens(unit)
        if current and current_tokens + unit_tokens > chunk_size:
            chunks.append(" ".join(current).strip())
            tail: list[str] = []
            tail_tokens = 0
            for previous in reversed(current):
                previous_tokens = count_tokens(previous)
                if tail_tokens + previous_tokens > overlap:
                    break
                tail.insert(0, previous)
                tail_tokens += previous_tokens
            if tail_tokens + unit_tokens > chunk_size:
                tail, tail_tokens = [], 0
            current, current_tokens = tail, tail_tokens
        current.append(unit)
        current_tokens += unit_tokens

    if current:
        chunks.append(" ".join(current).strip())

    result: list[dict] = []
    seen: set[str] = set()
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk or chunk in seen:
            continue
        seen.add(chunk)
        result.append({"text": chunk, "token_count": count_tokens(chunk)})
    return result


def parse_page_sidecar(text: str) -> list[tuple[int, str]]:
    """Parse a ``--- page N ---`` sidecar file into (page, text) pairs."""
    pages: list[tuple[int, str]] = []
    current_page: int | None = None
    buffer: list[str] = []
    for line in text.splitlines():
        match = _PAGE_RE.match(line)
        if match:
            if current_page is not None:
                pages.append((current_page, "\n".join(buffer).strip()))
            current_page = int(match.group(1))
            buffer = []
        else:
            buffer.append(line)
    if current_page is not None:
        pages.append((current_page, "\n".join(buffer).strip()))
    if not pages and text.strip():
        return [(1, text.strip())]
    return [(page, clean_text(body)) for page, body in pages]


def detect_section(page_text: str) -> str | None:
    for line in page_text.splitlines():
        line = line.strip()
        if 3 <= len(line) <= 100 and re.search(r"[A-Za-z]", line):
            return line.strip(" :.-")
    return None


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def point_id(doc_id: str, chunk_index: int, chunk_hash: str) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, f"{doc_id}:{chunk_index}:{chunk_hash}"))


def doc_id_from_hash(file_hash: str) -> str:
    return file_hash[:16]


def unique_preserve_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result
