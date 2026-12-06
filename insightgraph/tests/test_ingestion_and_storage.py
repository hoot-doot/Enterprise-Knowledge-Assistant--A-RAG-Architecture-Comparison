"""Tests for dataset loading, preprocessing, chunking, vector indexing, and duplicate handling."""

from __future__ import annotations

import json
from pathlib import Path

from app.config import get_settings
from app.ingestion.chunking import chunk_document
from app.ingestion.loader import RedwoodDatasetLoader
from app.ingestion.preprocessing import (
    extract_timestamps,
    extract_title_and_content,
    normalize_text,
    normalize_timestamp,
)
from app.ingestion.sampling import build_deterministic_sample
from app.models import DocumentRecord
from app.storage.vector_store import VectorStore


def test_dataset_loading_and_sampling(tmp_path: Path) -> None:
    settings = get_settings()
    loader = RedwoodDatasetLoader(settings.dataset_dir)
    loader.validate_dataset_exists()

    questions = loader.load_questions()
    assert len(questions) == 500

    # Reproducible deterministic sampling
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    m_a = build_deterministic_sample(loader, out_a, sample_questions=20, extra_coverage_docs=5, seed=42)
    m_b = build_deterministic_sample(loader, out_b, sample_questions=20, extra_coverage_docs=5, seed=42)

    assert m_a["selected_question_ids"] == m_b["selected_question_ids"]
    assert m_a["selected_doc_ids"] == m_b["selected_doc_ids"]
    assert m_a["selected_question_count"] == 20
    assert (out_a / "documents.jsonl").exists()
    assert (out_a / "questions.jsonl").exists()
    assert (out_a / "sampling_manifest.json").exists()


def test_preprocessing_and_timestamps() -> None:
    assert normalize_text("  hello   world \r\n\r\n\r\n next ") == "hello world\n\nnext"
    assert normalize_timestamp("1718326400") == "2024-06-14T00:53:20Z"

    raw = {
        "title_field_name": "subject",
        "subject": "  API   Limit Update  ",
        "content_field_names": ["summary", "notes"],
        "summary": "Max size is 10 MiB.",
        "notes": ["Point A", "Point B"],
        "created_at": "2026-02-01",
    }
    title, content = extract_title_and_content(raw)
    assert title == "API Limit Update"
    assert "Max size is 10 MiB." in content
    assert "Point A" in content
    c_at, u_at = extract_timestamps(raw)
    assert c_at == "2026-02-01"
    assert u_at is None


def test_chunking_and_duplicate_ingestion(tmp_path: Path) -> None:
    long_text = " ".join([f"token{i}" for i in range(1000)])
    doc = DocumentRecord(
        doc_id="dsid_test_doc_001",
        source_system="confluence",
        relative_path="confluence/test.json",
        title="Test Chunking Doc",
        content=long_text,
        doc_type="wiki_page",
        created_at="2026-01-01",
    )
    chunks = chunk_document(doc, chunk_size=300, chunk_overlap=50)
    assert len(chunks) >= 3
    assert all(c.doc_id == "dsid_test_doc_001" for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)

    # Vector indexing + duplicate ingestion idempotency
    vs = VectorStore(persist_dir=tmp_path / "chroma", embedding_model_name="all-MiniLM-L6-v2")
    first = vs.index_chunks(chunks, force_rebuild=True)
    assert first["indexed"] == len(chunks)
    assert first["total"] == len(chunks)

    second = vs.index_chunks(chunks, force_rebuild=False)
    assert second["indexed"] == 0
    assert second["skipped"] == len(chunks)
    assert second["total"] == len(chunks)

    hits = vs.query("token500 token501", top_k=2)
    assert len(hits) >= 1
    assert hits[0]["doc_id"] == "dsid_test_doc_001"
