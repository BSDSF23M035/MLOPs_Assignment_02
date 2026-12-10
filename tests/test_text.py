from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.common.text import (  # noqa: E402
    chunk_text,
    clean_text,
    content_hash,
    detect_section,
    doc_id_from_hash,
    parse_page_sidecar,
    point_id,
)


def test_page_sidecar_is_parsed_into_pages() -> None:
    text = "--- page 1 ---\nFirst page.\n\n--- page 2 ---\nSecond page."
    pages = parse_page_sidecar(text)
    assert pages == [(1, "First page."), (2, "Second page.")]


def test_sidecar_without_markers_falls_back_to_single_page() -> None:
    assert parse_page_sidecar("just some text") == [(1, "just some text")]


def test_clean_text_repairs_hyphenated_line_breaks() -> None:
    assert "policyholder" in clean_text("policy-\nholder")
    assert "\x00" not in clean_text("a\x00b")


def test_chunk_text_respects_token_budget_and_overlap() -> None:
    sentences = [
        "The motor policy covers accidental external means, fire, theft and flood.",
        "The home policy covers earthquake subject to a deductible of fifteen thousand rupees.",
        "International travel cover is available for up to sixty two or ninety two days.",
    ] * 20
    text = " ".join(sentences)
    chunks = chunk_text(text, chunk_size=128, overlap_percent=10)
    assert len(chunks) > 1
    assert all(0 < chunk["token_count"] <= 160 for chunk in chunks)
    assert all(chunk["text"] for chunk in chunks)


def test_chunk_text_is_deterministic() -> None:
    text = "A " * 400
    assert chunk_text(text, chunk_size=64) == chunk_text(text, chunk_size=64)


def test_hashes_and_ids_are_stable() -> None:
    assert len(doc_id_from_hash("a" * 64)) == 16
    assert content_hash("policy") == content_hash("policy")
    assert point_id("doc", 1, "hash") == point_id("doc", 1, "hash")
    assert point_id("doc", 1, "hash") != point_id("doc", 2, "hash")


def test_detect_section_returns_first_heading() -> None:
    assert detect_section("\nSECTION I - LOSS OR DAMAGE\nbody") == "SECTION I - LOSS OR DAMAGE"
