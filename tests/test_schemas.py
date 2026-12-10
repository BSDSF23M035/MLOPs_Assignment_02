from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.common.schemas import (  # noqa: E402
    IngestRequest,
    JobStatus,
    QueryRequest,
    SourceRef,
)


def test_query_request_defaults_and_bounds() -> None:
    request = QueryRequest(question="Does motor cover flood?")
    assert request.top_k == 0
    assert request.use_cache is True
    with pytest.raises(ValidationError):
        QueryRequest(question="x", top_k=21)
    with pytest.raises(ValidationError):
        QueryRequest(question="x")


def test_source_ref_exposes_optional_context_text() -> None:
    source = SourceRef(index=1, doc_id="abc", title="Motor", page=2, text="clause")
    assert source.text == "clause"
    assert source.cited is False


def test_ingest_defaults_and_ranges() -> None:
    request = IngestRequest()
    assert request.paths is None
    assert request.chunk_overlap_percent == -1.0
    with pytest.raises(ValidationError):
        IngestRequest(chunk_size=4096)


def test_job_status_has_safe_defaults() -> None:
    job = JobStatus(job_id="j1", status="queued", collection="insurance_policies")
    assert job.processed == 0
    assert job.documents == []
    assert job.errors == []
