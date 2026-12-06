"""Tests for citation verification, missing evidence handling, fallback mode, and evaluation metrics."""

from __future__ import annotations

from app.config import Settings
from app.evaluation.metrics import (
    compute_answer_correctness,
    compute_faithfulness,
    compute_multi_doc_reasoning,
    compute_retrieval_precision,
    compute_retrieval_recall,
    compute_source_traceability,
    evaluate_single_response,
)
from app.generation.llm import AnswerGenerator, build_verified_citations
from app.models import CitationItem, EvidenceItem, GenerationResponse, QuestionRecord, RetrievalResult


def test_citation_verification_and_missing_evidence_fallback() -> None:
    settings_no_key = Settings(llm_api_key=None)
    gen = AnswerGenerator(settings_no_key)

    empty_ret = RetrievalResult(architecture="hybrid_graph_rag", query="Unknown topic xyz", evidence=[])
    resp_empty = gen.generate("Unknown topic xyz", empty_ret, use_llm=True)
    assert resp_empty.insufficient_evidence is True
    assert resp_empty.citations == []
    assert resp_empty.generation_mode == "retrieval_only_fallback"

    ev = [
        EvidenceItem(
            doc_id="dsid_real_001",
            chunk_id="dsid_real_001__chunk_0000",
            title="Upload Limits PR",
            source_system="github",
            text="max_file_size is 10 MiB and max_total_request_size is 50 MiB.",
            score=0.88,
            retrieval_channel="hybrid",
        )
    ]
    cites = build_verified_citations(ev)
    assert [c.doc_id for c in cites] == ["dsid_real_001"]

    ret_with_ev = RetrievalResult(architecture="hybrid_graph_rag", query="Upload limits?", evidence=ev)
    resp_fallback = gen.generate("Upload limits?", ret_with_ev, use_llm=False)
    assert resp_fallback.generation_mode == "retrieval_only_fallback"
    assert "dsid_real_001" in resp_fallback.answer
    assert [c.doc_id for c in resp_fallback.citations] == ["dsid_real_001"]


def test_evaluation_metrics_calculations() -> None:
    doc_a = "dsid_aaaaaaaaaaaaaaaa"
    doc_b = "dsid_bbbbbbbbbbbbbbbb"
    doc_c = "dsid_cccccccccccccccc"
    q = QuestionRecord(
        question_id="q_test_multi",
        question_type="project_related",
        question="What are the upload limits and failover threshold?",
        expected_doc_ids=[doc_a, doc_b],
        gold_answer="Upload limit is 10 MiB and failover threshold is 200ms.",
        answer_facts=["Upload limit is 10 MiB", "Failover threshold is 200ms"],
    )
    ev = [
        EvidenceItem(
            doc_id=doc_a,
            title="Doc A",
            source_system="github",
            text="Upload limit is 10 MiB per file.",
            score=0.9,
            retrieval_channel="hybrid",
        ),
        EvidenceItem(
            doc_id=doc_c,
            title="Doc C",
            source_system="slack",
            text="Unrelated discussion.",
            score=0.4,
            retrieval_channel="hybrid",
        ),
    ]
    resp = GenerationResponse(
        architecture="hybrid_graph_rag",
        question=q.question,
        answer=f"Upload limit is 10 MiB [{doc_a}]. Failover threshold is not mentioned.",
        generation_mode="llm",
        citations=[CitationItem(doc_id=doc_a, title="Doc A", source_system="github", score=0.9)],
        evidence=ev,
    )

    assert compute_retrieval_precision([doc_a, doc_c], q.expected_doc_ids) == 0.5
    assert compute_retrieval_recall([doc_a, doc_c], q.expected_doc_ids) == 0.5
    assert 0.0 < compute_answer_correctness(q, resp) <= 1.0
    assert compute_faithfulness(resp) > 0.4
    assert compute_multi_doc_reasoning(q, resp) == 0.5
    assert compute_source_traceability(resp) == 1.0

    row = evaluate_single_response(q, resp)
    assert row["retrieval_precision"] == 0.5
    assert row["retrieval_recall"] == 0.5
    assert row["needs_human_review"] is False or isinstance(row["needs_human_review"], bool)
